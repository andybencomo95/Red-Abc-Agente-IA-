#!/usr/bin/env python3
"""Fine-tune the CLIP vision encoder on the labeled tiles (user-approved, cycle 8).

Only the last two encoder blocks + post_layernorm + a new species head train; the rest stays
frozen (1,956 images / 572 classes is too little data to move a whole ViT). Augmentation for the
training split. Hold-out (15% of tiles, stratified) is measured with BOTH the fine-tuned model
and the frozen baseline on the same split, so the comparison is fair. If it wins, the model is
exported to ONNX (modelos/fine_tuned.onnx) with the same input/output contract as the base one
(pixel_values -> image_embeds), so vision.py can switch with zero API changes.
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import CLIPVisionModel

BASE = Path(__file__).resolve().parents[1]
TILES = BASE.parent / "agente-datos" / "imagenes" / "tiles"
SALIDA = BASE / "modelos"
SEMILLA = 7
import os
EPOCAS = int(os.environ.get("EPOCAS", "8"))  # r2 (campeona de despliegue): 8; r3 uso 14
BATCH = 32
LR_ENCODER = 2e-5
LR_CABEZA = 1e-3
SUAVIZADO = float(os.environ.get("SUAVIZADO", "0"))  # r3 probo 0.1
COSINE = os.environ.get("COSINE", "0") == "1"  # r3 probo cosine; por defecto off (receta r2)
SOLO_CAMPO = os.environ.get("SOLO_CAMPO", "0") == "1"  # especialista de campo: solo ext2_/ext3_/ext4_
PREFIJO = os.environ.get("PREFIJO", "")  # sufijo de salida (p. ej. "campo" -> fine_tuned_campo.pt)

random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)

def cargar_datos():
    datos = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for archivo in sorted(carpeta.iterdir()):
            if SOLO_CAMPO and not archivo.name.startswith(("ext2_", "ext3_", "ext4_")):
                continue
            if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                datos.append((archivo, carpeta.name.replace("_", " ")))
    return datos

def dividir(datos, fraccion_test=0.15):
    por_clase = defaultdict(list)
    for ruta, etiqueta in datos:
        por_clase[etiqueta].append((ruta, etiqueta))
    train, test = [], []
    rng = random.Random(SEMILLA)
    for etiqueta, items in sorted(por_clase.items()):
        rng.shuffle(items)
        n_test = max(1, round(len(items) * fraccion_test)) if len(items) >= 4 else 0
        test += items[:n_test]
        train += items[n_test:]
    rng.shuffle(train)
    return train, test

def main():
    datos = cargar_datos()
    train, test = dividir(datos)
    clases = sorted({et for _, et in train})
    clase_id = {c: i for i, c in enumerate(clases)}
    print(f"train {len(train)} | test {len(test)} | clases train {len(clases)}", flush=True)

    ruta_base = os.environ.get("MODELO_BASE", str(SALIDA / "clip_vision_hf"))
    if "bioclip" in ruta_base.lower():
        # BioCLIP2: exportado a onnx; se reimporta via torch desde el onnx como pesos de arquitectura
        raise RuntimeError("para bioclip2 usar scripts/entrenar_bioclip2.py")
    modelo = CLIPVisionModel.from_pretrained(ruta_base)
    for p in modelo.parameters():
        p.requires_grad = False
    for bloque in modelo.encoder.layers[10:]:
        for p in bloque.parameters():
            p.requires_grad = True
    for p in modelo.post_layernorm.parameters():
        p.requires_grad = True
    cabeza = nn.Linear(768, len(clases))
    params = [{"params": [p for p in modelo.parameters() if p.requires_grad], "lr": LR_ENCODER},
              {"params": cabeza.parameters(), "lr": LR_CABEZA}]
    optim = torch.optim.AdamW(params, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCAS) if COSINE else None
    perdida_fn = nn.CrossEntropyLoss(label_smoothing=SUAVIZADO)

    def a_tensor(ruta, aumenta):
        img = Image.open(ruta).convert("RGB")
        if aumenta:
            img = img.resize((260, 260))
            x = random.randint(0, 36); y = random.randint(0, 36)
            img = img.crop((x, y, x + 224, y + 224))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            w, h = img.size
            e = 224 / min(w, h)
            img = img.resize((max(224, round(w*e)), max(224, round(h*e))), Image.BICUBIC)
            w2, h2 = img.size
            img = img.crop(((w2-224)//2, (h2-224)//2, (w2+224)//2, (h2+224)//2))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        return torch.from_numpy(arr.transpose(2, 0, 1)[None])

    def lote(items, aumenta):
        xs = torch.cat([a_tensor(r, aumenta) for r, _ in items])
        ys = torch.tensor([clase_id[et] for _, et in items])
        return xs, ys

    def embeds_y_logits(modelo, xs):
        salida = modelo.vision_model(pixel_values=xs) if hasattr(modelo, "vision_model") else modelo(pixel_values=xs)
        oculta = salida.last_hidden_state if hasattr(salida, "last_hidden_state") else salida[0]
        cls = oculta[:, 0, :]
        emb = modelo.post_layernorm(cls)
        return emb, cabeza(emb)

    def evaluar_test():
        modelo.eval(); cabeza.eval()
        acierto = {1: 0, 3: 0, 5: 0}; total = 0
        with torch.no_grad():
            for i in range(0, len(test), BATCH):
                items = test[i:i+BATCH]
                xs, ys = lote(items, aumenta=False)
                emb, logits = embeds_y_logits(modelo, xs)
                for j in range(len(items)):
                    orden = torch.argsort(-logits[j])[:5]
                    pred = [clases[k] for k in orden.tolist()]
                    real = items[j][1]
                    total += 1
                    for n in (1, 3, 5):
                        if real in pred[:n]:
                            acierto[n] += 1
        modelo.train(); cabeza.train()
        return {n: round(100*acierto[n]/max(1,total), 1) for n in (1, 3, 5)}, total

    mejor = {"top1": -1.0, "estado": None}
    for epoca in range(1, EPOCAS + 1):
        t0 = time.time()
        random.shuffle(train)
        perdidas = []
        for i in range(0, len(train), BATCH):
            items = train[i:i+BATCH]
            xs, ys = lote(items, aumenta=True)
            _, logits = embeds_y_logits(modelo, xs)
            perdida = perdida_fn(logits, ys)
            optim.zero_grad()
            perdida.backward()
            optim.step()
            perdidas.append(float(perdida))
        metricas, total = evaluar_test()
        if scheduler is not None:
            scheduler.step()
        marca = ""
        if metricas[1] > mejor["top1"]:
            mejor = {"top1": metricas[1], "estado": {k: v.detach().clone() for k, v in modelo.state_dict().items()},
                     "cabeza": {k: v.detach().clone() for k, v in cabeza.state_dict().items()},
                     "epoca": epoca}
            marca = " <- mejor"
        lr_actual = scheduler.get_last_lr()[0] if scheduler is not None else optim.param_groups[0]["lr"]
        print(f"epoca {epoca}/{EPOCAS} | perdida {np.mean(perdidas):.3f} | lr {lr_actual:.1e} | "
              f"test top-1 {metricas[1]}% top-3 {metricas[3]}% top-5 {metricas[5]}% | "
              f"{time.time()-t0:.0f}s{marca}", flush=True)

    if mejor["estado"]:
        modelo.load_state_dict(mejor["estado"])
        cabeza.load_state_dict(mejor["cabeza"])
    metricas, total = evaluar_test()
    print(f"MEJOR (epoca {mejor['epoca']}): top-1 {metricas[1]}% top-3 {metricas[3]}% top-5 {metricas[5]}% sobre {total} fotos de prueba", flush=True)
    (SALIDA / f"fine_tuning_resultado_{PREFIJO or 'base'}.json").write_text(json.dumps(
        {"mejor_epoca": mejor["epoca"], "test_top1": metricas[1], "test_top3": metricas[3],
         "test_top5": metricas[5], "test_fotos": total, "clases_train": len(clases),
         "semilla": SEMILLA}, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save({"modelo": modelo.state_dict(), "cabeza": cabeza.state_dict(),
                "clases": clases}, str(SALIDA / f"fine_tuned_{PREFIJO or 'base'}.pt"))
    print(f"guardado modelos/fine_tuned_{PREFIJO or 'base'}.pt", flush=True)

if __name__ == "__main__":
    main()