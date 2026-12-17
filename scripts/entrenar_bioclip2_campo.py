"""Especialista de campo sobre BioCLIP2 (la arquitectura ganadora, 768-d).

A diferencia de las rondas 5/6 (que re-entrenaron TODO el modelo mezclando dominios),
este script afina la torre visual de BioCLIP2 SOLO con fotos de campo+museo
(ext2_/ext3_/ext4_, ~29k) y deja la cabecera con margen angular (ArcFace) para
no colapsar el espacio metrico del backbone. Guarda un prefijo propio (campo_).
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
SALIDA = RAIZ / "modelos"
SEMILLA = 7
EPOCAS = int(os.environ.get("EPOCAS", "8"))
BATCH = 16
LR_BACKBONE = float(os.environ.get("LR_BACKBONE", "3e-6"))
LR_CABEZA = float(os.environ.get("LR_CABEZA", "1e-4"))
MARGEN = 0.2
ESCALA = 30.0

random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)


def preparar(imagen: Image.Image) -> np.ndarray:
    an, al = imagen.size
    e = 224 / min(an, al)
    imagen = imagen.resize((round(an * e), round(al * e)), Image.BICUBIC)
    an2, al2 = imagen.size
    imagen = imagen.crop(((an2 - 224) // 2, (al2 - 224) // 2, (an2 + 224) // 2, (al2 + 224) // 2))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - MEDIA) / STD


MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def cargar_datos():
    from collections import defaultdict
    clases = sorted(d.name for d in TILES.iterdir()
                    if d.is_dir() and not d.name.startswith("desconocido_")
                    and any(f.name.startswith(("ext2_", "ext3_", "ext4_")) for f in d.iterdir()))
    rutas = []
    for clase in clases:
        rutas += [f for f in sorted((TILES / clase).iterdir())
                  if f.suffix.lower() in (".png", ".jpg", ".jpeg")
                  and f.name.startswith(("ext2_", "ext3_", "ext4_"))]
    clases_idx = {c: i for i, c in enumerate(clases)}
    etiquetas = [clases_idx[r.parent.name] for r in rutas]
    return rutas, etiquetas, clases


def main():
    import open_clip
    torch.set_num_threads(8)
    print("cargando BioCLIP2...", flush=True)
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo = modelo.float()
    modelo.train()
    rutas, etiquetas, clases = cargar_datos()
    print(f"fotos de campo+museo: {len(rutas)} | clases: {len(clases)}", flush=True)
    y = torch.tensor(etiquetas)
    cabeza = torch.nn.Linear(768, len(clases), bias=False)
    optim = torch.optim.AdamW([
        {"params": modelo.visual.parameters(), "lr": LR_BACKBONE},
        {"params": cabeza.parameters(), "lr": LR_CABEZA}], weight_decay=1e-4)
    random.shuffle(rutas)
    t0 = time.time()
    mejor = {"top1": -1.0, "epoca": 0}
    # split: 10% de las fotos para test interno (ordenado, sin azar de archivo)
    n_test = len(rutas) // 10
    test_rutas, train_rutas = rutas[:n_test], rutas[n_test:]
    print(f"train: {len(train_rutas)} | test interno: {len(test_rutas)}", flush=True)

    def embed_lote(lote):
        arr = []
        for f in lote:
            try:
                with Image.open(f) as im:
                    arr.append(preparar(im))
            except Exception:
                arr.append(np.zeros((224, 224, 3), dtype=np.float32))
        px = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float()
        v = modelo.encode_image(px)
        return F.normalize(v.float(), dim=-1)

    ckpt_prev = SALIDA / "bioclip2_campo.pt"
    paso_global = 0
    if ckpt_prev.exists():
        prev = torch.load(str(ckpt_prev), map_location="cpu", weights_only=False)
        if "paso_global" in prev:
            paso_global = prev["paso_global"]
            print(f"reanudando desde paso {paso_global} (epoca {prev.get('epoca', 1)})", flush=True)
    def guardar_estado(epoca, paso, acc=None):
        payload = {"visual": modelo.visual.state_dict(), "cabeza": cabeza.state_dict(),
                   "clases": clases, "epoca": epoca, "paso_global": paso}
        if acc is not None:
            payload["test_acc"] = acc
        torch.save(payload, str(SALIDA / "bioclip2_campo.pt"))
    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        perm = torch.randperm(len(train_rutas))
        perdidas = []
        for i in range(0, len(perm), BATCH):
            lote = [train_rutas[j] for j in perm[i:i + BATCH].tolist()]
            yb = y[perm[i:i + BATCH]]
            z = embed_lote(lote)
            w = F.normalize(cabeza.weight, dim=-1)
            cos = z @ w.t()
            ang = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
            objetivo = torch.zeros_like(cos, dtype=torch.bool)
            objetivo.scatter_(1, yb.view(-1, 1), True)
            logits = ESCALA * torch.where(objetivo, torch.cos(ang + MARGEN), cos)
            perd = F.cross_entropy(logits, yb)
            optim.zero_grad()
            perd.backward()
            optim.step()
            paso_global += 1
            perdidas.append(float(perd.detach()))
            if paso_global % 400 == 0:
                guardar_estado(epoca, paso_global)
        # test interno: head accuracy (sin margen) sobre test_rutas
        modelo.eval()
        aciertos = 0
        with torch.inference_mode():
            for i in range(0, len(test_rutas), BATCH):
                lote = test_rutas[i:i + BATCH]
                yb = torch.tensor([clases.index(r.parent.name) for r in lote])
                z = embed_lote(lote)
                cos = z @ F.normalize(cabeza.weight, dim=-1).t()
                aciertos += int((cos.argmax(1) == yb).sum())
        acc = aciertos / len(test_rutas)
        print(f"epoca {epoca}/{EPOCAS} | perdida {np.mean(perdidas):.3f} | test_acc {acc:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.save({"visual": modelo.visual.state_dict(), "cabeza": cabeza.state_dict(),
                    "clases": clases, "epoca": epoca, "test_acc": acc},
                   str(SALIDA / "bioclip2_campo.pt"))
        if acc > mejor["top1"]:
            mejor.update({"top1": acc, "epoca": epoca})
    print(f"MEJOR epoca {mejor['epoca']}: test_acc {mejor['top1']:.3f} -> modelos/bioclip2_campo.pt", flush=True)


if __name__ == "__main__":
    main()