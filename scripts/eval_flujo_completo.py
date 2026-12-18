"""Full-flow candidate coverage evaluator (honest, leave-one-out).

Measures on the current production index the quantity that matters to the user:
does the candidate list the photo route can deliver contain the correct species?

Protocols reported per benchmark:
- raw: top-k nearest reference labels compared with the exact query label
  (historical README/metica protocol, kept for comparability);
- canon_distinct: unique checklist-canonical species ordered by first neighbor
  appearance (`_nombre_checklist`, the same canonicalization production applies
  before deduplicating candidates);
- agent_k3: what production returns today (k=3 raw neighbors -> canonical names
  deduplicated), including the average number of unique candidates delivered;
- k_sensitivity: unique candidates after retrieving k raw neighbors then taking
  the first 3 canonical species (k=3,5,10,20,50), plus top-5 unique coverage
  for k values.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.nucleo import _nombre_checklist  # noqa: E402

TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
SALIDA_JSON = RAIZ / "modelos" / "eval_flujo_completo.json"
SALIDA_LOG = RAIZ / "modelos" / "eval_flujo_completo.log"
B = 256
KS = (3, 5, 10, 20, 50)


def archivos_indice():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    return orden


def benchmarks(orden, etiquetas):
    pngs = defaultdict(int)
    for a, e in zip(orden, etiquetas):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    defs = {
        "guia": [i for i, a in enumerate(orden)
                 if a.suffix.lower() == ".png" and pngs[etiquetas[i]] >= 2],
        "campo_ext2": [i for i, a in enumerate(orden) if a.name.startswith("ext2_")],
        "ext3": [i for i, a in enumerate(orden) if a.name.startswith("ext3_")],
        "web_ext4": [i for i, a in enumerate(orden) if a.name.startswith("ext4_")],
        "museo_ext5": [i for i, a in enumerate(orden) if a.name.startswith("ext5_")],
        "vecinos_ext6": [i for i, a in enumerate(orden) if a.name.startswith("ext6_")],
    }
    return {k: v for k, v in defs.items() if v}


def pct(x, n):
    return round(100.0 * x / max(1, n), 1)


def evaluar(matriz, consultas, y_raw, y_can, K, nombre):
    """y_raw/y_can are int ids for every index row."""
    Q = matriz[consultas]
    n = len(consultas)
    raw = {"top1": 0, "top3": 0, "top5": 0}
    can = {"top1": 0, "top3": 0, "top5": 0}
    agent = {"top1": 0, "top3": 0, "unicos": 0}
    ksens = {k: {"top1": 0, "top3": 0, "top5": 0, "unicos": 0} for k in KS}
    for ini in range(0, n, B):
        fin = min(ini + B, n)
        S = Q[ini:fin] @ matriz.T
        idx = np.arange(fin - ini)
        S[idx, np.asarray(consultas[ini:fin])] = -10.0
        # raw protocol: exact label of the k nearest references
        topk = np.argpartition(-S, K, axis=1)[:, :K]
        vals = np.take_along_axis(S, topk, axis=1)
        ordr = np.argsort(-vals, axis=1)
        top = np.take_along_axis(topk, ordr, axis=1)
        for r in range(fin - ini):
            iq = consultas[ini + r]
            tr = y_raw[iq]
            tc = y_can[iq]
            neigh = top[r]
            labs = y_raw[neigh]
            raw["top1"] += bool(labs[0] == tr)
            raw["top3"] += bool(tr in labs[:3])
            raw["top5"] += bool(tr in labs[:5])
            # ordered unique canonical species among neighbors (up to 5)
            vistos, orden_can = set(), []
            for j in neigh:
                c = int(y_can[j])
                if c not in vistos:
                    vistos.add(c)
                    orden_can.append(c)
                    if len(orden_can) == 5:
                        break
            can["top1"] += bool(orden_can and orden_can[0] == tc)
            can["top3"] += bool(tc in orden_can[:3])
            can["top5"] += bool(tc in orden_can[:5])
            # current production: k=3 raw neighbors -> canonical dedup
            up3 = []
            for j in neigh[:3]:
                c = int(y_can[j])
                if c not in up3:
                    up3.append(c)
            agent["top1"] += bool(up3 and up3[0] == tc)
            agent["top3"] += bool(tc in up3)
            agent["unicos"] += len(up3)
            # k-sensitivity: retrieve k raw neighbors, take first 3 unique
            for k in KS:
                uk = []
                for j in neigh[:k]:
                    c = int(y_can[j])
                    if c not in uk:
                        uk.append(c)
                        if len(uk) == 5:
                            break
                ksens[k]["top1"] += bool(uk and uk[0] == tc)
                ksens[k]["top3"] += bool(tc in uk[:3])
                ksens[k]["top5"] += bool(tc in uk[:5])
                ksens[k]["unicos"] += min(3, len(uk))
    out = {
        "n": n,
        "raw": {k: pct(v, n) for k, v in raw.items()},
        "canon_distinct": {k: pct(v, n) for k, v in can.items()},
        "agent_k3": {
            "top1": pct(agent["top1"], n),
            "top3": pct(agent["top3"], n),
            "avg_unique_candidates": round(agent["unicos"] / max(1, n), 2),
        },
        "k_sensitivity": {
            str(k): {
                "top1": pct(v["top1"], n),
                "top3": pct(v["top3"], n),
                "top5": pct(v["top5"], n),
                "avg_unique_shown": round(v["unicos"] / max(1, n), 2),
            } for k, v in ksens.items()
        },
    }
    print(f"[{nombre}] n={n} raw={out['raw']} canon={out['canon_distinct']} "
          f"agent_k3={out['agent_k3']}", flush=True)
    print("  k_sens top3: " + " ".join(f"k{k}={out['k_sensitivity'][str(k)]['top3']}"
                                       for k in KS), flush=True)
    return out


def main():
    t0 = time.time()
    matriz = np.load(EMBEDS).astype(np.float32)
    etiquetas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
    orden = archivos_indice()
    assert len(orden) == len(etiquetas) == len(matriz), (
        f"desalineado: orden={len(orden)} labels={len(etiquetas)} embeds={len(matriz)}")
    etiquetas_scan = [a.parent.name.replace("_", " ") for a in orden]
    assert etiquetas_scan == etiquetas, "escaneo de tiles desalineado con tiles_labels.json"
    # canonical names use the same mapping production applies before dedup
    canon_por_label = {l: _nombre_checklist(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    raw_id = {l: i for i, l in enumerate(sorted(set(etiquetas)))}
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    y_raw = np.array([raw_id[l] for l in etiquetas], dtype=np.int32)
    y_can = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    max_class = int(np.bincount(y_can).max())
    K = min(len(etiquetas), max(256, max_class + 5))
    print(f"indice: {len(etiquetas)} refs / {len(raw_id)} labels / {len(can_id)} canon "
          f"(colapsados {len(raw_id)-len(can_id)}); max refs/clase={max_class}; K={K}", flush=True)
    res = {
        "index": {"refs": len(etiquetas), "labels": len(raw_id),
                  "canonical_species": len(can_id),
                  "collapsed_labels": len(raw_id) - len(can_id),
                  "K": K, "embedding_dim": int(matriz.shape[1])},
        "protocol": "leave-one-out; self similarity=-10; canonical dedup via _nombre_checklist",
        "benchmarks": {},
    }
    for nombre, consultas in benchmarks(orden, etiquetas).items():
        res["benchmarks"][nombre] = evaluar(matriz, consultas, y_raw, y_can, K, nombre)
    res["elapsed_s"] = round(time.time() - t0, 1)
    SALIDA_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"indice: {res['index']}"]
    for nombre, r in res["benchmarks"].items():
        lineas.append(
            f"{nombre}: n={r['n']} raw top1/3/5={r['raw']['top1']}/{r['raw']['top3']}/{r['raw']['top5']} | "
            f"canon top1/3/5={r['canon_distinct']['top1']}/{r['canon_distinct']['top3']}/{r['canon_distinct']['top5']} | "
            f"agent_k3 top1/3={r['agent_k3']['top1']}/{r['agent_k3']['top3']} "
            f"(unicos={r['agent_k3']['avg_unique_candidates']}) | "
            f"k_top3=" + " ".join(f"{k}:{r['k_sensitivity'][str(k)]['top3']}" for k in KS))
    linea = "\n".join(lineas) + f"\n({res['elapsed_s']}s)\n"
    SALIDA_LOG.write_text(linea, encoding="utf-8")
    print(linea, flush=True)


if __name__ == "__main__":
    main()
