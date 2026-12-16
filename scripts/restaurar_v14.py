"""Restaura el indice v14 (32.930 refs, estado de produccion verificado):
1. Retira los archivos ext5_ de tiles/ (su fuente permanece en externas_web2 y
   son re-descargables via manifiesto_web2.csv).
2. Reconstruye el indice canonico con tres caches: bio (png/ext_/ext2_), v3
   (ext3_), gbif-r9 (ext4_) — exactamente el estado r9 limpio.
3. Sanity check: benchmark guia fija debe dar 49,3/66,9 y 32.930 referencias.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"

retiradas = 0
for f in TILES.rglob("ext5_*.jpg"):
    f.unlink()
    retiradas += 1
print(f"ext5_ retiradas de tiles/: {retiradas}", flush=True)

bio = np.load(RAIZ / "modelos" / "tiles_embeds_bioclip2.npy")
v3 = np.load(RAIZ / "modelos" / "tiles_embeds_v3raw.npy")
g9 = np.load(RAIZ / "modelos" / "tiles_embeds_gbifraw.npy")
rutas3 = json.loads((RAIZ / "modelos" / "v3_rutas.json").read_text(encoding="utf-8"))
pos3 = {(r.split("/")[0], Path(r).name): i for i, r in enumerate(rutas3)}
pos4 = {}
with open(RAIZ.parent / "agente-datos" / "imagenes" / "externas_web" / "manifiesto_web.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["fuente"] == "gbif":
            pos4[(r["clase"].replace(" ", "_"), f"ext4_{r['archivo']}")] = len(pos4)

orden = []
for carpeta in sorted(TILES.iterdir()):
    if carpeta.is_dir():
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(a)
vecs, labels = [], []
pb = pv = pg = 0
for a in orden:
    clase = a.parent.name.replace("_", " ")
    if a.name.startswith("ext4_"):
        i = pos4.get((a.parent.name, a.name))
        assert i is not None, f"ext4 sin cache r9: {a}"
        vecs.append(g9[i]); pg += 1
    elif a.name.startswith("ext3_"):
        i = pos3.get((a.parent.name, a.name.removeprefix("ext3_")))
        assert i is not None, f"ext3 sin cache v3: {a}"
        vecs.append(v3[i]); pv += 1
    else:
        vecs.append(bio[pb]); pb += 1
    labels.append(clase)
assert pb == len(bio), f"bio: {pb} vs {len(bio)}"
matriz = np.vstack(vecs)
np.save(EMBEDS, matriz)
ETIQUETAS.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
print(f"indice v14 restaurado: {len(labels)} refs / {len(set(labels))} taxones (png+ext_+ext2_={pb}, ext3_={pv}, ext4_={pg})", flush=True)

# sanity: benchmark guia fija
pngs = defaultdict(int)
for a, e in zip(orden, labels):
    if a.suffix.lower() == ".png":
        pngs[e] += 1
consultas = [i for i, a in enumerate(orden) if a.suffix.lower() == ".png" and pngs[labels[i]] >= 2]
Q = matriz[consultas]
a1 = a3 = 0
for inicio in range(0, len(consultas), 512):
    fin = min(inicio + 512, len(consultas))
    sims = Q[inicio:fin] @ matriz.T
    for r, iq in enumerate(range(inicio, fin)):
        sims[r, consultas[iq]] = -1
    top3 = np.argsort(-sims, axis=1)[:, :3]
    for r, iq in enumerate(range(inicio, fin)):
        et = labels[consultas[iq]]
        tops = [labels[j] for j in top3[r]]
        a1 += tops[0] == et
        a3 += et in tops[:3]
n = len(consultas)
print(f"sanity guia fija: top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% ({n} consultas; esperado 49,3/66,9)", flush=True)
