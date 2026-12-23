#!/usr/bin/env python3
"""T14: where does photo top-1 fail? (read-only error analysis of the LOO benchmark)

For every LOO query: the true species, the production top-1, whether the truth is in the
top-5 (a ranking opportunity) or absent (a retrieval miss), and genus/family agreement of
the top-1. Aggregates per benchmark, the biggest true->predicted confusion pairs, and the
genus level of the confusions, and saves per-query records for a later reranker experiment.

Output: modelos/analisis_errores_top1.json and modelos/analisis_errores_top1.csv
Usage: python3 scripts/analizar_errores_top1.py
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from agente.nucleo import K_RECUPERACION_FOTO, especies_por_voto  # noqa: E402
import eval_flujo_completo as E  # noqa: E402

SALIDA_JSON = RAIZ / "modelos" / "analisis_errores_top1.json"
SALIDA_CSV = RAIZ / "modelos" / "analisis_errores_top1.csv"
LOTE = 256


def main():
    matriz = np.load(E.EMBEDS).astype(np.float32)
    etiquetas = json.loads(E.ETIQUETAS.read_text(encoding="utf-8"))
    orden = E.archivos_indice()
    assert len(orden) == len(etiquetas) == len(matriz), "indice desalineado"

    canon_por_label = {l: E._nombre_especie(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    can_label = {i: l for l, i in can_id.items()}
    y = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    K = min(len(etiquetas), max(256, int(np.bincount(y).max()) + 5))

    registros = []
    for bench, consultas in E.benchmarks(orden, etiquetas).items():
        for ini in range(0, len(consultas), LOTE):
            lote = consultas[ini:ini + LOTE]
            S = matriz[lote] @ matriz.T
            for r, iq in enumerate(lote):
                S[r, iq] = -10.0
            topk = np.argpartition(-S, K, axis=1)[:, :K]
            vals = np.take_along_axis(S, topk, axis=1)
            top = np.take_along_axis(topk, np.argsort(-vals, axis=1), axis=1)
            for r, iq in enumerate(lote):
                tc = int(y[iq])
                vecinos = [(etiquetas[j], float(S[r, j])) for j in top[r][:K_RECUPERACION_FOTO]]
                up = [can_id[nm] for nm in especies_por_voto(vecinos) if nm in can_id]
                if not up:
                    continue
                verdad = can_label[tc]
                pred = can_label[up[0]]
                registros.append({
                    "bench": bench,
                    "iq": int(iq),
                    "verdad": verdad,
                    "pred": pred,
                    "rango_verdad": (up.index(tc) + 1) if tc in up else None,
                    "en_top5": tc in up[:5],
                    "mismo_genero": pred.split()[0] == verdad.split()[0],
                    "misma_familia": None,
                })

    # family per species from the checklist
    familia = {}
    with (RAIZ.parent / "agente-datos" / "data" / "checklist_2021.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("seccion") in ("especies", "subespecies"):
                toks = (r.get("taxon_autor_anio") or "").split()
                if len(toks) >= 2:
                    familia.setdefault(" ".join(toks[:2]).lower(), r.get("family") or "")
    for reg in registros:
        reg["misma_familia"] = (familia.get(reg["pred"].lower()) ==
                                familia.get(reg["verdad"].lower()))

    def resumen(sub):
        n = len(sub)
        fallos = [x for x in sub if x["pred"] != x["verdad"]]
        en5 = [x for x in fallos if x["en_top5"]]
        no5 = [x for x in fallos if not x["en_top5"]]
        return {
            "n": n,
            "top1_pct": E.pct(n - len(fallos), n),
            "fallos": len(fallos),
            "fallos_con_verdad_en_top5": len(en5),
            "fallos_con_verdad_en_top5_pct": E.pct(len(en5), max(1, len(fallos))),
            "fallos_sin_verdad_en_top5": len(no5),
            "fallos_mismo_genero_pct": E.pct(sum(x["mismo_genero"] for x in fallos), max(1, len(fallos))),
            "fallos_misma_familia_pct": E.pct(sum(x["misma_familia"] for x in fallos), max(1, len(fallos))),
            "rango_verdad_mediana": float(np.median([x["rango_verdad"] for x in en5])) if en5 else None,
        }

    por_bench = {b: resumen([x for x in registros if x["bench"] == b])
                 for b in sorted({x["bench"] for x in registros})}
    pooled = resumen(registros)
    confusiones = Counter((x["verdad"], x["pred"]) for x in registros
                          if x["pred"] != x["verdad"]).most_common(30)
    generos = Counter((x["verdad"].split()[0], x["pred"].split()[0]) for x in registros
                      if x["pred"] != x["verdad"] and x["mismo_genero"] is False).most_common(15)
    out = {"pooled": pooled, "por_benchmark": por_bench,
           "top_confusiones_especie": confusiones, "top_confusiones_genero": generos}
    SALIDA_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with SALIDA_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(registros[0].keys()))
        w.writeheader()
        w.writerows(registros)
    print(json.dumps({"pooled": pooled}, ensure_ascii=False, indent=1))
    for b, d in por_bench.items():
        print(b, d["top1_pct"], "fallos_en5", d["fallos_con_verdad_en_top5_pct"],
              "mismo_genero", d["fallos_mismo_genero_pct"])
    print("top confusiones:", confusiones[:10])
    print("top confusiones genero:", generos[:8])
    print(f"-> {SALIDA_JSON}")


if __name__ == "__main__":
    main()
