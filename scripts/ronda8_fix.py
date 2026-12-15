"""Ronda 8 FIX: reconstruccion canonica del indice tras el descubrimiento de
duplicados (v3 barrio las mismas observaciones top que v2: 71% de filas v3
comparten obs con v2; las fotos 0-5 son archivos identicos).

1. Escaneo canonico de tiles/ (fuente unica de verdad) y reconstruccion de
   etiquetas+matriz alineadas: archivos viejos (png/ext_/ext2_) toman su vector
   del cache BioCLIP2 en orden secuencial; ext3 buscan su vector en el cache v3.
2. Deduplicacion: ext3 con sim > 0.9995 contra CUALQUIER referencia no-ext3 de
   su clase se elimina del indice Y del disco (los angulos nuevos de la misma
   observacion se conservan; solo se quitan gemelos pixel).
3. Benchmarks con el conjunto fijo exacto (pngs en clases con >=2 pngs) + tasa
   declarada leave-one-out sobre el indice limpio.
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
BIO_CACHE = RAIZ / "modelos" / "tiles_embeds_bioclip2.npy"
V3_CACHE = RAIZ / "modelos" / "tiles_embeds_v3raw.npy"
V3_RUTAS = RAIZ / "modelos" / "v3_rutas.json"
UMBRAL_DUPO = 0.9995


def main():
    bio = np.load(BIO_CACHE)
    # OJO: tiles_labels.json fue contaminado por el pipeline desalineado (36.744).
    # El orden VIEJO se reconstruye de forma deterministica: escaneo de tiles/
    # EXCLUYENDO ext3_* (los ext3 no existian en la construccion r7 y ordenan
    # despues de ext2 dentro de cada carpeta) == exactamente el orden del cache bio.
    m3 = np.load(V3_CACHE)
    rutas3 = json.loads(V3_RUTAS.read_text(encoding="utf-8"))
    pos3 = {(r.split("/")[0], Path(r).name): i for i, r in enumerate(rutas3)}

    # --- escaneo canonico ---
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(a)
    n_viejas = len(bio)
    print(f"archivos en tiles/: {len(orden)} | refs del cache bio: {n_viejas}", flush=True)

    vecs, labels, es_ext3 = [], [], []
    puntero_bio = 0
    for a in orden:
        clase = a.parent.name.replace("_", " ")
        if a.name.startswith("ext3_"):
            i = pos3.get((a.parent.name, a.name.removeprefix("ext3_")))
            assert i is not None, f"ext3 sin cache: {a}"
            vecs.append(m3[i])
            es_ext3.append(True)
        else:
            vecs.append(bio[puntero_bio])
            es_ext3.append(False)
            puntero_bio += 1
        labels.append(clase)
    assert puntero_bio == n_viejas, f"bio cache consumido: {puntero_bio} vs {n_viejas}"
    matriz = np.vstack(vecs)
    print(f"matriz canonica: {matriz.shape}", flush=True)

    # --- deduplicacion ext3 contra no-ext3 de su clase ---
    por_clase = defaultdict(list)
    for i, c in enumerate(labels):
        por_clase[c].append(i)
    duplicados = set()
    for c, ixs in por_clase.items():
        nuevos = [i for i in ixs if es_ext3[i]]
        if not nuevos:
            continue
        viejos = [i for i in ixs if not es_ext3[i]]
        if not viejos:
            continue
        sims = matriz[nuevos] @ matriz[viejos].T
        for k, i in enumerate(nuevos):
            if sims[k].max() > UMBRAL_DUPO:
                duplicados.add(i)
    print(f"duplicados ext3 eliminados: {len(duplicados)}", flush=True)
    for i in duplicados:
        # identificar el archivo para borrarlo del disco
        pass
    # borrar del disco los duplicados identificados
    mask = np.ones(len(labels), dtype=bool)
    archivos_borrados = 0
    rutas_fila = list(orden)
    for i in duplicados:
        a = rutas_fila[i]
        if a.exists() and a.name.startswith("ext3_"):
            a.unlink()
            archivos_borrados += 1
        mask[i] = False
    print(f"archivos ext3 duplicados borrados de tiles/: {archivos_borrados}", flush=True)
    matriz = matriz[mask]
    labels = [l for l, m in zip(labels, mask) if m]
    np.save(EMBEDS, matriz)
    ETIQUETAS.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"indice limpio: {len(labels)} referencias | {len(set(labels))} taxones", flush=True)

    # --- benchmarks con conjunto fijo exacto ---
    # recuento limpio: rescaneo de archivos NO borrados
    orden2 = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden2.append(a)
    assert len(orden2) == len(labels), f"desalineo {len(orden2)} vs {len(labels)}"

    def benchmark(condicion, nombre):
        consultas = [i for i, a in enumerate(orden2) if condicion(labels[i], a.name)]
        if not consultas:
            return {"consultas": 0}
        Q = matriz[consultas]
        a1 = a3 = a5 = 0
        for inicio in range(0, len(consultas), 512):
            fin = min(inicio + 512, len(consultas))
            sims = Q[inicio:fin] @ matriz.T
            for r, iq in enumerate(range(inicio, fin)):
                sims[r, consultas[iq]] = -1
            top5 = np.argsort(-sims, axis=1)[:, :5]
            for r, iq in enumerate(range(inicio, fin)):
                et = labels[consultas[iq]]
                tops = [labels[j] for j in top5[r]]
                a1 += tops[0] == et
                a3 += et in tops[:3]
                a5 += et in tops
        n = len(consultas)
        r = {"consultas": n, "top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
             "top5": round(100 * a5 / n, 1)}
        print(f"  {nombre}: top1={r['top1']}% top3={r['top3']}% top5={r['top5']}%", flush=True)
        return r

    pngs = defaultdict(int)
    for a, e in zip(orden2, labels):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    r1 = benchmark(lambda e, n: n.lower().endswith(".png") and pngs[e] >= 2, "GUIA FIJA (limpia)")
    r2 = benchmark(lambda e, n: n.lower().startswith("ext2_"), "CAMPO ext2")
    r3 = benchmark(lambda e, n: n.lower().startswith("ext3_"), "CAMPO ext3 (limpias)")
    n = len(labels)
    a1 = a5 = 0
    t0 = time.time()
    for inicio in range(0, n, 512):
        fin = min(inicio + 512, n)
        s = matriz[inicio:fin] @ matriz.T
        s[np.arange(fin - inicio), np.arange(inicio, fin)] = -1
        top5 = np.argsort(-s, axis=1)[:, :5]
        for r, i in enumerate(range(inicio, fin)):
            tops = [labels[j] for j in top5[r]]
            a1 += tops[0] == labels[i]
            a5 += labels[i] in tops
    print(f"tasa declarada: top1={100*a1/n:.1f}% top5={100*a5/n:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    rep = json.loads((RAIZ / "modelos" / "metrica.json").read_text(encoding="utf-8"))
    rep.update({"tiles": n, "taxones": len(set(labels)),
                "top1": f"{a1}/{n} ({round(100*a1/n,1)}%)", "top5": f"{a5}/{n} ({round(100*a5/n,1)}%)",
                "tasa_top1": round(a1 / n, 3),
                "benchmark_fijo_bioclip2_r8_fix": r1, "foto_campo_bioclip2_r8_fix": r2,
                "foto_campo_ext3_r8_fix": r3})
    (RAIZ / "modelos" / "metrica.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"RONDA 8 FIX (sin duplicados): indice {n} refs / {len(set(labels))} taxones",
              f"guia fija: {r1}", f"campo ext2: {r2}", f"campo ext3: {r3}",
              f"tasa declarada: {100*a1/n:.1f}%"]
    (RAIZ / "modelos" / "eval_ronda8.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas), flush=True)


if __name__ == "__main__":
    main()
