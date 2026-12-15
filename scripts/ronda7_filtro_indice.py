"""Ronda 7: filtro de autoconsistencia de ext_v2 + fusion a tiles/ + indice + benchmark fijo.

Pipeline completo de la ronda 7 (corre en un solo paso, reanudable en la parte
de filtrado si se corta antes de la fusion):
1. Embebe las fotos v2 con el modelo de produccion (r2).
2. Filtro de autoconsistencia por clase (regla validada en ronda 6): descarta
   sim < mediana-0.15 o < 0.55 absoluto. Sin tope extra: la ingesta ya limito
   a <=8 referencias por clase.
3. Copia las aprobadas a tiles/<clase>/ como ext2_*.jpg.
4. Reconstruye el indice de produccion (embeddings r2 sobre todas las fotos).
5. Mide el benchmark fijo: 11.376 consultas (pngs de clases con >=2 pngs,
   excluida la consulta misma, hermanas presentes). Compara contra 35.2%/51.4%.
"""
import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
V2 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v2"
FILTRO_CSV = V2 / "filtro_v2.csv"
REPORTE = RAIZ / "modelos" / "eval_ronda7.log"
PISO = 0.55
MARGEN = 0.15

from agente.vision import embed, IndiceFotos, EMBEDS, ETIQUETAS, METRICA


def paso_filtrar():
    grupos = defaultdict(list)
    for clase in sorted(V2.iterdir()):
        if clase.is_dir():
            for f in sorted(clase.glob("*.jpg")):
                grupos[clase.name].append(f)
    print(f"clases con fotos v2: {len(grupos)} | fotos: {sum(len(v) for v in grupos.values())}", flush=True)
    filas, copiadas = [], 0
    t0 = time.time()
    for i, (clase, fotos) in enumerate(sorted(grupos.items())):
        vecs = np.vstack([embed(f) for f in fotos])           # (n,768)
        centro = vecs.mean(axis=0, keepdims=True)
        centro /= np.linalg.norm(centro)
        sims = (vecs @ centro.T).ravel()
        mediana = float(np.median(sims))
        destino_dir = TILES / clase
        for f, s in zip(fotos, sims):
            aprobar = s >= max(mediana - MARGEN, PISO)
            filas.append({"clase": clase, "archivo": f.name, "sim_centro": round(float(s), 4),
                          "mediana": round(mediana, 4), "decision": "guardada" if aprobar else "descartada"})
            if aprobar:
                shutil.copy2(f, destino_dir / f"ext2_{f.name}")
                copiadas += 1
        if (i + 1) % 200 == 0:
            print(f"[filtro {i+1}/{len(grupos)}] guardadas={copiadas} ({time.time()-t0:.0f}s)", flush=True)
    with open(FILTRO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clase", "archivo", "sim_centro", "mediana", "decision"])
        w.writeheader()
        w.writerows(filas)
    descartadas = len(filas) - copiadas
    print(f"filtro listo: {copiadas} guardadas / {descartadas} descartadas -> tiles/ como ext2_*", flush=True)


def paso_indice_benchmark():
    t0 = time.time()
    IndiceFotos().construir()
    print(f"indice reconstruido: {EMBEDS.stat().st_size//1_000_000} MB ({time.time()-t0:.0f}s)", flush=True)
    matriz = np.load(EMBEDS)
    etiquetas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
    # consultas del benchmark fijo: pngs de clases con >=2 pngs
    consultas = []
    clases = defaultdict(int)
    for e in etiquetas:
        clases[e] += 1
    # necesitamos saber si la fila es png: recorremos tiles en el mismo orden del indice
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for archivo in sorted(carpeta.iterdir()):
            if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(archivo)
    assert len(orden) == len(etiquetas), f"desalineo {len(orden)} vs {len(etiquetas)}"
    for i, archivo in enumerate(orden):
        if archivo.suffix.lower() == ".png" and clases[etiquetas[i]] >= 2:
            consultas.append(i)
    print(f"consultas benchmark: {len(consultas)} (esperado 11376)", flush=True)
    Q = matriz[consultas]
    a1 = a3 = a5 = 0
    for inicio in range(0, len(consultas), 512):
        bloque = Q[inicio:inicio+512]
        sims = bloque @ matriz.T                        # (b, N)
        for r, idx_q in enumerate(range(inicio, min(inicio+512, len(consultas)))):
            sims[r, consultas[idx_q]] = -1              # la consulta no se mira a si misma
        top3 = np.argsort(-sims, axis=1)[:, :5]
        for r, idx_q in enumerate(range(inicio, min(inicio+512, len(consultas)))):
            et = etiquetas[consultas[idx_q]]
            tops = [etiquetas[j] for j in top3[r]]
            if tops[0] == et:
                a1 += 1
            if et in tops[:3]:
                a3 += 1
            if et in tops:
                a5 += 1
        if (inicio // 512) % 8 == 0:
            print(f"[bench {inicio+len(bloque)}/{len(consultas)}] top1={100*a1/max(1,inicio+len(bloque)):.1f}%", flush=True)
    n = len(consultas)
    lineas = [
        f"RONDA 7 (r2 + ext2 filtradas): consultas={n} top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% top5={100*a5/n:.1f}%",
        "referencia r2 indice original: top1=35.2% top3=51.4%",
    ]
    print("\n".join(lineas), flush=True)
    REPORTE.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    # metrica.json declarada (leave-one-out sobre todo el indice, semantica previa)
    reporte = json.loads(METRICA.read_text(encoding="utf-8")) if METRICA.exists() else {}
    reporte["benchmark_fijo_ronda7"] = {"consultas": n, "top1": round(100*a1/n, 3),
                                        "top3": round(100*a3/n, 3), "top5": round(100*a5/n, 3)}
    reporte["taxones"] = len(set(etiquetas))
    METRICA.write_text(json.dumps(reporte, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if "--solo-indice" not in sys.argv:
        paso_filtrar()
    paso_indice_benchmark()
