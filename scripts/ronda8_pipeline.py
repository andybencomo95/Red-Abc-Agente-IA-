"""Ronda 8: filtro v3 + fusion ext3_ + indice BioCLIP2 + benchmarks, sin re-embeddear.

1. Filtro de autoconsistencia (regla r7 recalibrada para BioCLIP2): descarta
   sim < max(mediana_clase - 0.15, 0.80). Piso medido: p1=0.806, mediana=0.957.
2. Fusion: las aprobadas van a tiles/<clase>/ext3_<nombre>.jpg.
3. Indice de produccion: concat de (a) BioCLIP2 de las 22.125 refs existentes
   (cache tiles_embeds_bioclip2.npy, mismo orden que tiles_labels.json) y
   (b) embeds v3 aprobados (cache tiles_embeds_v3raw.npy + v3_rutas.json).
   Assertions de alineacion en cada paso; cero pasadas por imagenes.
4. Benchmarks exactos: guia fija (11.376, sin cambios), campo ext2, ext3.
5. metrica.json con la tasa declarada leave-one-out del nuevo indice.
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
V3 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v3"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
BIO_CACHE = RAIZ / "modelos" / "tiles_embeds_bioclip2.npy"
V3_CACHE = RAIZ / "modelos" / "tiles_embeds_v3raw.npy"
V3_RUTAS = RAIZ / "modelos" / "v3_rutas.json"
FILTRO_CSV = V3 / "filtro_v3.csv"
PISO = 0.80
MARGEN = 0.15


def paso_filtro_fusion():
    matriz = np.load(V3_CACHE)
    rutas = json.loads(V3_RUTAS.read_text(encoding="utf-8"))
    por = defaultdict(list)
    for i, r in enumerate(rutas):
        por[r.split("/")[0]].append(i)
    filas, copiadas = [], 0
    for clase, ixs in sorted(por.items()):
        v = matriz[ixs]
        if len(ixs) >= 3:
            centro = v.mean(0, keepdims=True)
            centro /= np.linalg.norm(centro)
        else:
            centro = v[:1]
        sims = (v @ centro.T).ravel()
        mediana = float(np.median(sims))
        for k, (ix, s) in enumerate(zip(ixs, sims)):
            nombre = Path(rutas[ix]).name
            aprobar = s >= max(mediana - MARGEN, PISO)
            filas.append({"clase": clase, "archivo": nombre, "sim_centro": round(float(s), 4),
                          "mediana": round(mediana, 4), "decision": "guardada" if aprobar else "descartada"})
            if aprobar:
                shutil.copy2(V3 / rutas[ix], TILES / clase / f"ext3_{nombre}")
                copiadas += 1
    with open(FILTRO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clase", "archivo", "sim_centro", "mediana", "decision"])
        w.writeheader()
        w.writerows(filas)
    print(f"filtro v3: {copiadas} guardadas / {len(filas)-copiadas} descartadas -> ext3_*", flush=True)
    return copiadas


def paso_indice_benchmark():
    bio = np.load(BIO_CACHE)
    viejas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
    assert len(bio) == len(viejas), f"cache bio desalineado: {len(bio)} vs {len(viejas)}"
    matriz_v3 = np.load(V3_CACHE)
    rutas_v3 = json.loads(V3_RUTAS.read_text(encoding="utf-8"))
    clases_v3 = [r.split("/")[0].replace("_", " ") for r in rutas_v3]
    # mismas decisiones que el filtro (recomputo barato desde el cache)
    por = defaultdict(list)
    for i, r in enumerate(rutas_v3):
        por[r.split("/")[0]].append(i)
    indices_ok = []
    for clase, ixs in por.items():
        v = matriz_v3[ixs]
        if len(ixs) >= 3:
            centro = v.mean(0, keepdims=True)
            centro /= np.linalg.norm(centro)
        else:
            centro = v[:1]
        sims = (v @ centro.T).ravel()
        mediana = float(np.median(sims))
        for ix, s in zip(ixs, sims):
            if s >= max(mediana - MARGEN, PISO):
                indices_ok.append(ix)
    nuevas = [clases_v3[i] for i in indices_ok]
    matriz = np.vstack([bio, matriz_v3[indices_ok]])
    etiquetas = viejas + nuevas
    assert len(etiquetas) == len(matriz)
    np.save(EMBEDS, matriz)
    ETIQUETAS.write_text(json.dumps(etiquetas, ensure_ascii=False), encoding="utf-8")
    print(f"indice: {len(etiquetas)} referencias | {len(set(etiquetas))} taxones", flush=True)

    # orden de archivos de tiles/ tras la fusion (mismo orden que el indice)
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(a)
    assert len(orden) == len(etiquetas), f"desalineo {len(orden)} vs {len(etiquetas)}"
    pngs = defaultdict(int)
    for a, e in zip(orden, etiquetas):
        if a.suffix.lower() == ".png":
            pngs[e] += 1

    def benchmark(condicion, nombre):
        consultas = [i for i, a in enumerate(orden) if condicion(etiquetas[i], a.name)]
        if not consultas:
            return {"consultas": 0, "top1": None, "top3": None}
        Q = matriz[consultas]
        a1 = a3 = a5 = 0
        for inicio in range(0, len(consultas), 512):
            fin = min(inicio + 512, len(consultas))
            sims = Q[inicio:fin] @ matriz.T
            for r, iq in enumerate(range(inicio, fin)):
                sims[r, consultas[iq]] = -1
            top5 = np.argsort(-sims, axis=1)[:, :5]
            for r, iq in enumerate(range(inicio, fin)):
                et = etiquetas[consultas[iq]]
                tops = [etiquetas[j] for j in top5[r]]
                a1 += tops[0] == et
                a3 += et in tops[:3]
                a5 += et in tops
        n = len(consultas)
        r = {"consultas": n, "top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
             "top5": round(100 * a5 / n, 1)}
        print(f"  {nombre}: top1={r['top1']}% top3={r['top3']}% top5={r['top5']}%", flush=True)
        return r

    r1 = benchmark(lambda e, n: n.lower().endswith(".png") and pngs[e] >= 2, "BENCHMARK GUIA (fija)")
    r2 = benchmark(lambda e, n: n.lower().startswith("ext2_"), "CAMPO ext2")
    r3 = benchmark(lambda e, n: n.lower().startswith("ext3_"), "CAMPO ext3 (nuevas)")
    # tasa declarada leave-one-out sobre todo el indice
    n = len(etiquetas)
    a1 = a5 = 0
    for inicio in range(0, n, 512):
        fin = min(inicio + 512, n)
        s = matriz[inicio:fin] @ matriz.T
        s[np.arange(fin - inicio), np.arange(inicio, fin)] = -1
        top5 = np.argsort(-s, axis=1)[:, :5]
        for r, i in enumerate(range(inicio, fin)):
            tops = [etiquetas[j] for j in top5[r]]
            a1 += tops[0] == etiquetas[i]
            a5 += etiquetas[i] in tops
    print(f"tasa declarada (leave-one-out {n}): top1={100*a1/n:.1f}% top5={100*a5/n:.1f}%", flush=True)
    rep = json.loads((RAIZ / "modelos" / "metrica.json").read_text(encoding="utf-8")) if (RAIZ / "modelos" / "metrica.json").exists() else {}
    rep.update({"tiles": n, "taxones": len(set(etiquetas)),
                "top1": f"{a1}/{n} ({round(100*a1/n,1)}%)", "top5": f"{a5}/{n} ({round(100*a5/n,1)}%)",
                "tasa_top1": round(a1 / n, 3),
                "benchmark_fijo_bioclip2_r8": r1, "foto_campo_bioclip2_r8": r2, "foto_campo_ext3_r8": r3})
    (RAIZ / "modelos" / "metrica.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"RONDA 8 (BioCLIP2 + ext3 filtradas): indice {n} refs / {len(set(etiquetas))} taxones",
              f"guia fija: {r1}", f"campo ext2: {r2}", f"campo ext3: {r3}",
              f"tasa declarada: {100*a1/n:.1f}%"]
    (RAIZ / "modelos" / "eval_ronda8.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    if "--solo-indice" not in sys.argv:
        paso_filtro_fusion()
    paso_indice_benchmark()
    print(f"listo ({time.time()-t0:.0f}s)", flush=True)
