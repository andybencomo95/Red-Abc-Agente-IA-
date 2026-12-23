#!/usr/bin/env python3
"""Duplicate-leak audit of the LOO photo benchmark (read-only, honest measurement).

Question: do exact image copies in the reference index inflate the published LOO
top-1/3/5? The published protocol excludes only the query's own row (by index), so an
exact copy of the query at another path would be a similarity-1.0 neighbour. This audit
compares:

  A) `indice`    the published protocol (exclude the query row only).
  B) `contenido` honest leave-one-image-out: exclude EVERY row whose md5 equals the query's.

It recomputes the canonical species vote of production (k=50 weighted vote, max 5) over
the six benchmarks and prints both. It also asserts protocol A reproduces the published
pooled numbers, so the loop is not a different evaluator.

Observed on v17 (2026-12-23): 2,394 md5 groups / 5,009 rows; A vs B pooled
top-1 72.1 -> 72.3, top-3 88.3 -> 88.1, top-5 92.5 -> 92.4 (per benchmark +-2.4 max,
mixed sign): no material leakage. No index mutation is applied.

Usage:
    python3 scripts/auditar_fuga_duplicados.py [--md5 /tmp/opencode/md5_v17.json]
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from agente.nucleo import K_RECUPERACION_FOTO, especies_por_voto  # noqa: E402
import eval_flujo_completo as E  # noqa: E402

PUBLICADO = {"top1": 72.1, "top3": 88.3, "top5": 92.5}
LOTE = 256


def md5_indice(orden, cache):
    if cache and Path(cache).exists():
        mapa = json.loads(Path(cache).read_text())
        if all(str(p) in mapa for p in orden):
            return [mapa[str(p)] for p in orden]
    print("calculando md5 del indice...", flush=True)
    mapa = {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in orden}
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(mapa))
    return [mapa[str(p)] for p in orden]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md5", default="/tmp/opencode/md5_v17.json",
                    help="cache de md5 por ruta (se calcula si falta)")
    args = ap.parse_args()

    matriz = np.load(E.EMBEDS).astype(np.float32)
    etiquetas = json.loads(E.ETIQUETAS.read_text(encoding="utf-8"))
    orden = E.archivos_indice()
    assert len(orden) == len(etiquetas) == len(matriz), "indice desalineado"
    md5 = md5_indice(orden, args.md5)

    canon_por_label = {l: E._nombre_especie(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    y = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    K = min(len(etiquetas), max(256, int(np.bincount(y).max()) + 5))
    grupo = defaultdict(list)
    for i, h in enumerate(md5):
        grupo[h].append(i)

    def evaluar(protocolo):
        res = defaultdict(lambda: defaultdict(int))
        for bench, consultas in E.benchmarks(orden, etiquetas).items():
            for ini in range(0, len(consultas), LOTE):
                lote = consultas[ini:ini + LOTE]
                S = matriz[lote] @ matriz.T
                for r, iq in enumerate(lote):
                    S[r, iq] = -10.0
                    if protocolo == "contenido":
                        for j in grupo[md5[iq]]:
                            S[r, j] = -10.0
                topk = np.argpartition(-S, K, axis=1)[:, :K]
                vals = np.take_along_axis(S, topk, axis=1)
                top = np.take_along_axis(topk, np.argsort(-vals, axis=1), axis=1)
                for r, iq in enumerate(lote):
                    tc = int(y[iq])
                    vecinos = [(etiquetas[j], float(S[r, j])) for j in top[r][:K_RECUPERACION_FOTO]]
                    up = [can_id[nm] for nm in especies_por_voto(vecinos) if nm in can_id]
                    d = res[bench]
                    d["n"] += 1
                    d["top1"] += bool(up and up[0] == tc)
                    d["top3"] += bool(tc in up[:3])
                    d["top5"] += bool(tc in up[:5])
        return res

    pct = lambda a, b: round(100.0 * a / max(1, b), 1)
    salidas = {}
    for protocolo in ("indice", "contenido"):
        res = evaluar(protocolo)
        tot = defaultdict(int)
        print(f"== protocolo {protocolo} ==")
        for b, d in res.items():
            for k, v in d.items():
                tot[k] += v
            print(f"  {b}: n={d['n']} top1={pct(d['top1'], d['n'])} "
                  f"top3={pct(d['top3'], d['n'])} top5={pct(d['top5'], d['n'])}")
        salidas[protocolo] = {"n": tot["n"], "top1": pct(tot["top1"], tot["n"]),
                              "top3": pct(tot["top3"], tot["n"]),
                              "top5": pct(tot["top5"], tot["n"])}
        print(f"  POOLED: {salidas[protocolo]}")

    a = salidas["indice"]
    for k, esperado in PUBLICADO.items():
        if abs(a[k] - esperado) > 0.05:
            print(f"AVISO: protocolo indice {k}={a[k]} no reproduce lo publicado ({esperado})")
    b = salidas["contenido"]
    print(f"\ndelta (contenido - indice): top1 {round(b['top1'] - a['top1'], 1)} "
          f"top3 {round(b['top3'] - a['top3'], 1)} top5 {round(b['top5'] - a['top5'], 1)}")
    print(f"grupos duplicados: {sum(1 for g in grupo.values() if len(g) > 1)}; "
          f"filas en grupos: {sum(len(g) for g in grupo.values() if len(g) > 1)}")


if __name__ == "__main__":
    main()
