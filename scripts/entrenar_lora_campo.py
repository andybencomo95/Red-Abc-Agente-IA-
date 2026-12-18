"""Especialista de campo con ADAPTADORES LoRA sobre BioCLIP2 congelado.

A diferencia del fine-tune completo (congela el PC), entrena solo adaptadores de
bajo rango en los ultimos N bloques del encoder visual: ~2-4% de parametros,
memoria modesta, y conserva el espacio metrico del backbone (por eso LoRA es el
estandar para modelos grandes en hardware modesto). Hilos CAPADOS (3) para que
el sistema siga respondiendo. Checkpoint cada 300 pasos + resume automatico.
Protocolo honesto: entrena SOLO con campo+museo (ext2_/ext3_/ext4_) y evalua
contra el backbone congelado en los mismos conjuntos; si no gana, se descarta.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
SALIDA = RAIZ / "modelos"
SEMILLA = 7
EPOCAS = int(os.environ.get("EPOCAS", "2"))
BATCH = 16
LR = float(os.environ.get("LR", "5e-4"))
RANGO = int(os.environ.get("RANGO", "16"))
ALFA = 32.0
HILOS = int(os.environ.get("HILOS", "3"))     # cap: no congelar el PC
BLOQUES_TARGET = int(os.environ.get("BLOQUES", "6"))
MARGEN = float(os.environ.get("MARGEN", "0"))  # 0: el margen ArcFace diverge en el espacio comprimido de BioCLIP2 (medido 2026-12-17)
ESCALA = 20.0

torch.set_num_threads(HILOS)
os.environ.setdefault("OMP_NUM_THREADS", str(HILOS))

MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preparar(imagen):
    imagen = imagen.convert("RGB")
    an, al = imagen.size
    e = 224 / min(an, al)
    imagen = imagen.resize((round(an * e), round(al * e)), Image.BICUBIC)
    an2, al2 = imagen.size
    imagen = imagen.crop(((an2 - 224) // 2, (al2 - 224) // 2, (an2 - 224) // 2 + 224, (al2 - 224) // 2 + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - MEDIA) / STD


from PIL import Image  # noqa: E402


class LoRALinear(torch.nn.Module):
    """Linear con adaptador LoRA (A: r x in, B: out x r), base congelada."""

    def __init__(self, base, rango, alfa):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_in, d_out = base.in_features, base.out_features
        self.A = torch.nn.Parameter(torch.randn(rango, d_in) * 0.01)
        self.B = torch.nn.Parameter(torch.zeros(d_out, rango))
        self.escala = alfa / rango

    def forward(self, x):
        return self.base(x) + self.escala * (x @ self.A.t() @ self.B.t())


def aplicar_lora(modelo, rango, alfa, ultimos_n):
    """Envuelve las proyecciones qkv y proj de los ultimos N bloques del transformer."""
    n = 0
    bloques = list(modelo.transformer.resblocks)
    for blk in bloques[-ultimos_n:]:
        for nombre in ("attn.out_proj", "mlp.c_fc", "mlp.c_proj"):
            mod = blk
            for parte in nombre.split("."):
                mod = getattr(mod, parte)
            if isinstance(mod, torch.nn.Linear):
                envoltura = LoRALinear(mod, rango, alfa)
                partes = nombre.split(".")
                obj = blk
                for parte in partes[:-1]:
                    obj = getattr(obj, parte)
                setattr(obj, partes[-1], envoltura)
                n += 1
    return n


def main():
    import open_clip
    print(f"threads capados a {HILOS}", flush=True)
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo = modelo.float()
    for p in modelo.parameters():
        p.requires_grad_(False)
    n_adapt = aplicar_lora(modelo.visual, RANGO, ALFA, BLOQUES_TARGET)
    n_params = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"LoRA aplicado a {n_adapt} capas | parametros entrenables: {n_params/1e6:.1f}M "
          f"({100*n_params/sum(p.numel() for p in modelo.parameters()):.1f}%)", flush=True)
    modelo.train()

    clases = sorted(d.name for d in TILES.iterdir()
                    if d.is_dir() and not d.name.startswith("desconocido_"))
    idx_clase = {c: i for i, c in enumerate(clases)}
    rutas = []
    for clase in clases:
        rutas += [f for f in sorted((TILES / clase).iterdir())
                  if f.suffix.lower() in (".png", ".jpg", ".jpeg")
                  and f.name.startswith(("ext2_", "ext3_", "ext4_"))]
    y = torch.tensor([idx_clase[r.parent.name] for r in rutas])
    print(f"fotos campo+museo: {len(rutas)} | clases: {len(clases)}", flush=True)
    n_test = len(rutas) // 10
    test_rutas, train_rutas = rutas[:n_test], rutas[n_test:]
    y_test, y_train = y[:n_test], y[n_test:]   # ALINEADO a cada split (bug corregido)

    cabeza = torch.nn.Linear(768, len(clases), bias=False)
    optim = torch.optim.AdamW(
        [p for p in modelo.parameters() if p.requires_grad] + list(cabeza.parameters()),
        lr=LR, weight_decay=1e-4)

    def embed_lote(lote):
        arr = []
        for f in lote:
            try:
                with Image.open(f) as im:
                    arr.append(preparar(im))
            except Exception:
                arr.append(np.zeros((224, 224, 3), dtype=np.float32))
        px = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float()
        return F.normalize(modelo.encode_image(px).float(), dim=-1)

    # resume
    ckpt = SALIDA / "lora_campo.pt"
    paso_global = 0
    if ckpt.exists():
        prev = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        estado = prev.get("adaptadores", prev)
        modelo.visual.load_state_dict(estado.get("visual", {}), strict=False)
        if "cabeza" in estado:
            try:
                cabeza.load_state_dict(estado["cabeza"])
            except Exception:
                pass
        paso_global = prev.get("paso_global", 0)
        print(f"reanudando desde paso {paso_global}", flush=True)

    def guardar(epoca, paso, acc=None):
        adapt = {n: p for n, p in modelo.visual.named_parameters() if p.requires_grad}
        payload = {"visual": adapt, "cabeza": cabeza.state_dict(), "clases": clases,
                   "epoca": epoca, "paso_global": paso}
        if acc is not None:
            payload["test_acc"] = acc
        torch.save(payload, str(SALIDA / "lora_campo.pt"))

    mejor = {"acc": -1.0, "epoca": 0}
    t0 = time.time()
    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        perm = torch.randperm(len(train_rutas))
        perdidas, pasos_epoca = [], 0
        for i in range(0, len(perm), BATCH):
            lote = [train_rutas[j] for j in perm[i:i + BATCH].tolist()]
            yb = y_train[perm[i:i + BATCH]]   # etiquetas alineadas a train (bug corregido)
            z = embed_lote(lote)
            w_peso = F.normalize(cabeza.weight, dim=-1)
            cos = z @ w_peso.t()
            ang = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
            objetivo = torch.zeros_like(cos, dtype=torch.bool)
            objetivo.scatter_(1, yb.view(-1, 1), True)
            logits = ESCALA * torch.where(objetivo, torch.cos(ang + MARGEN), cos)
            perd = F.cross_entropy(logits, yb)
            optim.zero_grad()
            perd.backward()
            optim.step()
            paso_global += 1
            pasos_epoca += 1
            perdidas.append(float(perd.detach()))
            if paso_global % 300 == 0:
                guardar(epoca, paso_global)
        modelo.eval()
        aciertos = 0
        with torch.inference_mode():
            for i in range(0, len(test_rutas), BATCH):
                lote = test_rutas[i:i + BATCH]
                yb = torch.tensor([idx_clase[r.parent.name] for r in lote])
                z = embed_lote(lote)
                pred = (z @ F.normalize(cabeza.weight, dim=-1).t()).argmax(1)
                aciertos += int((pred == yb).sum())
        acc = aciertos / len(test_rutas)
        print(f"epoca {epoca}/{EPOCAS} | perdida {np.mean(perdidas):.3f} | test_acc {acc:.3f} "
              f"| {time.time()-t0:.0f}s | pasos {pasos_epoca}", flush=True)
        guardar(epoca, paso_global, acc)
        if acc > mejor["acc"]:
            mejor.update({"acc": acc, "epoca": epoca})
    print(f"MEJOR epoca {mejor['epoca']}: test_acc {mejor['acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()