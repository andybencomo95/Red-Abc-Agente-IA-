"""Ronda 10, paso 2: estimar TTA lado-consulta (centro + espejo) con BioCLIP2
sobre una muestra estratificada de 2.000 consultas de los tres benchmarks.
Si gana >=1.5 pt en top-1, se considera despliegue (costo: latencia x2).
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
matriz = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))

MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

orden = []
for carpeta in sorted(TILES.iterdir()):
    if carpeta.is_dir():
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(a)
assert len(orden) == len(etiquetas)
clases = sorted(set(etiquetas))
idx = {c: i for i, c in enumerate(clases)}
y = np.array([idx[e] for e in etiquetas])
pngs = defaultdict(int)
for a, e in zip(orden, etiquetas):
    if a.suffix.lower() == ".png":
        pngs[e] += 1

random.seed(7)
guia = [i for i, a in enumerate(orden) if a.name.lower().endswith(".png") and pngs[etiquetas[i]] >= 2]
campo = [i for i, a in enumerate(orden) if a.name.lower().startswith("ext2_")]
web = [i for i, a in enumerate(orden) if a.name.lower().startswith("ext4_")]
muestra = random.sample(guia, 800) + random.sample(campo, 600) + random.sample(web, 600)
print(f"muestra: {len(muestra)} consultas (800 guia + 600 campo + 600 web)", flush=True)

import torch
import open_clip
from PIL import Image
Image_open = Image.open
torch.set_num_threads(8)
modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
modelo.eval()


def preparar(imagen, flip=False, zoom=1.0):
    an, al = imagen.size
    lado = int(224 * zoom)
    e = lado / min(an, al)
    imagen = imagen.resize((round(an * e), round(al * e)), Image.BICUBIC)
    an, al = imagen.size
    izq, arriba = (an - lado) // 2, (al - lado) // 2
    imagen = imagen.crop((izq, arriba, izq + lado, arriba + lado))
    if flip:
        imagen = imagen.transpose(Image.FLIP_LEFT_RIGHT)
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return ((x - MEDIA) / STD).transpose(2, 0, 1)


def embeber_vistas(imagen):
    bloque = [preparar(imagen), preparar(imagen, flip=True)]
    px = torch.from_numpy(np.stack(bloque)).float()
    with torch.inference_mode():
        v = modelo.encode_image(px)
    v = torch.nn.functional.normalize(v.float(), dim=-1).numpy()
    return v.mean(0), v[0]   # (TTA promediado, vista simple centro)


t0 = time.time()
a1_simple = a1_tta = a3_simple = a3_tta = 0
with torch.inference_mode():
    pass
for i, iq in enumerate(muestra):
    try:
        with Image_open(orden[iq]) as im:
            v_tta, v_simple = embeber_vistas(im.convert("RGB"))
    except Exception:
        continue
    v_tta = v_tta / np.linalg.norm(v_tta)
    v_simple = v_simple / np.linalg.norm(v_simple)
    et = y[iq]
    sb = v_simple @ matriz.T; sb[iq] = -1
    tb = v_tta @ matriz.T; tb[iq] = -1
    t3s = np.argsort(-sb)[:3]; t3t = np.argsort(-tb)[:3]
    a1_simple += y[t3s[0]] == et
    a3_simple += et in y[t3s]
    a1_tta += y[t3t[0]] == et
    a3_tta += et in y[t3t]
    if (i + 1) % 200 == 0:
        n = i + 1
        print(f"[{n}/{len(muestra)}] simple top1={100*a1_simple/n:.1f}% | tta top1={100*a1_tta/n:.1f}% "
              f"({(i+1)/(time.time()-t0):.2f} img/s)", flush=True)
n = len(muestra)
lineas = [f"TTA muestra {n}: simple top1={100*a1_simple/n:.1f}% top3={100*a3_simple/n:.1f}% | "
          f"tta top1={100*a1_tta/n:.1f}% top3={100*a3_tta/n:.1f}%"]
print(lineas[0], flush=True)
(RAIZ / "modelos" / "eval_tta.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")
