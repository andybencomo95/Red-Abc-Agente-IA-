"""Full-flow candidate coverage evaluator (honest, leave-one-out).

Measures on the production index the quantity that matters to the user:
does the candidate list the photo route can deliver contain the correct species?

Protocols reported per benchmark:
- raw: top-k nearest reference labels compared with the exact query label
  (historical README/metica protocol, kept for comparability);
- canon_distinct: unique checklist-canonical species ordered by first neighbor
  appearance. Production maps with `_nombre_checklist` and then collapses any
  trinomial subspecies to its species binomial (first two tokens), so a
  subspecies label and its species label are one candidate;
- niveles: family/genus top-1 and top-3 coverage over the current production
  candidates (S6 checklist taxonomy);
- agent_actual: what production returns today (k=K_RECUPERACION_FOTO raw
  neighbours -> similarity-weighted canonical species vote exp((s-s0)/T) -> at most
  MAX_CANDIDATOS_FOTO species); top1/top3/top5 are positions of that ranking;
- agent_pre_t3a: the previous k=3 raw -> canonical-dedup behaviour, kept for
  before/after comparison;
- k_sensitivity: unique candidates after retrieving k raw neighbours, for
  k=3,5,10,20,50,200.
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.nucleo import (  # noqa: E402
    K_RECUPERACION_FOTO, MAX_CANDIDATOS_FOTO, TEMPERATURA_VOTO_FOTO,
    _nombre_checklist, especies_por_voto,
)

TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
SALIDA_JSON = RAIZ / "modelos" / "eval_flujo_completo.json"
SALIDA_LOG = RAIZ / "modelos" / "eval_flujo_completo.log"
B = 256
KS = (3, 5, 10, 20, 50, 200)

# S6 taxonomy (same source and mapping rule as scripts/metricas_niveles.py)
_familia_de = {}
_genero_de = {}
with open(RAIZ.parent / "agente-datos" / "data" / "checklist_2021.csv", encoding="utf-8") as _f:
    for _r in csv.DictReader(_f):
        if _r["seccion"] in ("especies", "subespecies"):
            _binomio = " ".join(_r["taxon_autor_anio"].split()[:2]).lower()
            _familia_de[_binomio] = _r.get("family", "")
            _genero_de[_binomio] = _binomio.split()[0]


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


def _nombre_especie(label):
    """Production photo-label canonicalization: checklist name, then species binomial."""
    return " ".join(_nombre_checklist(label).split()[:2])


def evaluar(matriz, consultas, y_raw, y_can, K, nombre, gen_can, fam_can,
            etiquetas, can_id):
    """y_raw/y_can are int ids for every index row; gen/fam are per canonical id."""
    Q = matriz[consultas]
    n = len(consultas)
    raw = {"top1": 0, "top3": 0, "top5": 0}
    can = {"top1": 0, "top3": 0, "top5": 0}
    prod = {"top1": 0, "top3": 0, "top5": 0, "unicos": 0}
    pre = {"top1": 0, "top3": 0, "unicos": 0}
    niv = {"fam1": 0, "fam3": 0, "gen1": 0, "gen3": 0, "val_f": 0, "val_g": 0}
    ksens = {k: {"top1": 0, "top3": 0, "top5": 0, "unicos": 0} for k in KS}
    for ini in range(0, n, B):
        fin = min(ini + B, n)
        S = Q[ini:fin] @ matriz.T
        idx = np.arange(fin - ini)
        S[idx, np.asarray(consultas[ini:fin])] = -10.0
        topk = np.argpartition(-S, K, axis=1)[:, :K]
        vals = np.take_along_axis(S, topk, axis=1)
        ordr = np.argsort(-vals, axis=1)
        top = np.take_along_axis(topk, ordr, axis=1)
        top_s = np.take_along_axis(vals, ordr, axis=1)
        for r in range(fin - ini):
            iq = consultas[ini + r]
            tr, tc = y_raw[iq], y_can[iq]
            neigh = top[r]
            labs = y_raw[neigh]
            raw["top1"] += bool(labs[0] == tr)
            raw["top3"] += bool(tr in labs[:3])
            raw["top5"] += bool(tr in labs[:5])
            # unique canonical species ordered by first raw-neighbour appearance
            uc, pos, vistos = [], [], set()
            for j, nb in enumerate(neigh):
                c = int(y_can[nb])
                if c not in vistos:
                    vistos.add(c)
                    uc.append(c)
                    pos.append(j)
                    if len(uc) == 5:
                        break
            can["top1"] += bool(uc and uc[0] == tc)
            can["top3"] += bool(tc in uc[:3])
            can["top5"] += bool(tc in uc[:5])

            def primeros(k):
                return uc[:sum(1 for p in pos if p < k)]

            # previous production: k=3 raw neighbours -> canonical dedup
            u3 = primeros(3)
            pre["top1"] += bool(u3 and u3[0] == tc)
            pre["top3"] += bool(tc in u3[:3])
            pre["unicos"] += min(3, len(u3))

            # current production (T5/T7): k=50 raw neighbours -> similarity-weighted
            # canonical species vote (same helper as production) -> cap MAX_CANDIDATOS_FOTO
            vecinos = [(etiquetas[j], float(top_s[r][k]))
                       for k, j in enumerate(neigh[:K_RECUPERACION_FOTO])]
            up = [can_id[n] for n in especies_por_voto(vecinos)]
            prod["top1"] += bool(up and up[0] == tc)
            prod["top3"] += bool(tc in up[:3])
            prod["top5"] += bool(tc in up[:5])
            prod["unicos"] += min(MAX_CANDIDATOS_FOTO, len(up))

            # family/genus coverage of the current production candidates
            gc, fc = gen_can[tc], fam_can[tc]
            if gc:
                niv["val_g"] += 1
                if up:
                    gp = gen_can[up[0]]
                    niv["gen1"] += bool(gp and gp == gc)
                niv["gen3"] += any(gen_can[c] and gen_can[c] == gc
                                   for c in up[:3])
            if fc:
                niv["val_f"] += 1
                if up:
                    fp = fam_can[up[0]]
                    niv["fam1"] += bool(fp and fp == fc)
                niv["fam3"] += any(fam_can[c] and fam_can[c] == fc
                                   for c in up[:3])

            for k in KS:
                uk = primeros(k)
                ksens[k]["top1"] += bool(uk and uk[0] == tc)
                ksens[k]["top3"] += bool(tc in uk[:3])
                ksens[k]["top5"] += bool(tc in uk[:5])
                ksens[k]["unicos"] += min(MAX_CANDIDATOS_FOTO, len(uk))
    out = {
        "n": n,
        "raw": {k: pct(v, n) for k, v in raw.items()},
        "canon_distinct": {k: pct(v, n) for k, v in can.items()},
        "niveles": {
            "familia_top1": pct(niv["fam1"], niv["val_f"]),
            "familia_top3": pct(niv["fam3"], niv["val_f"]),
            "genero_top1": pct(niv["gen1"], niv["val_g"]),
            "genero_top3": pct(niv["gen3"], niv["val_g"]),
            "n_familia_valida": niv["val_f"],
            "n_genero_valida": niv["val_g"],
        },
        "agent_actual": {
            "k_recuperacion": K_RECUPERACION_FOTO,
            "max_candidatos": MAX_CANDIDATOS_FOTO,
            "temperatura_voto": TEMPERATURA_VOTO_FOTO,
            "metodo": "voto ponderado por similitud",
            "top1": pct(prod["top1"], n),
            "top3": pct(prod["top3"], n),
            "top5": pct(prod["top5"], n),
            "avg_unique_candidates": round(prod["unicos"] / max(1, n), 2),
        },
        "agent_pre_t3a": {
            "k": 3,
            "top1": pct(pre["top1"], n),
            "top3": pct(pre["top3"], n),
            "avg_unique_candidates": round(pre["unicos"] / max(1, n), 2),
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
          f"actual={out['agent_actual']}", flush=True)
    print(f"  niveles={out['niveles']} k_sens_top3="
          + " ".join(f"k{k}={out['k_sensitivity'][str(k)]['top3']}" for k in KS), flush=True)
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
    # canonical species names use the same mapping production applies before dedup
    canon_por_label = {l: _nombre_especie(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    raw_id = {l: i for i, l in enumerate(sorted(set(etiquetas)))}
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    can_label = {i: l for l, i in can_id.items()}
    gen_can = []
    fam_can = []
    for i in range(len(can_id)):
        b = " ".join(can_label[i].lower().split()[:2])
        gen_can.append(_genero_de.get(b, ""))
        fam_can.append(_familia_de.get(b, ""))
    y_raw = np.array([raw_id[l] for l in etiquetas], dtype=np.int32)
    y_can = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    max_class = int(np.bincount(y_can).max())
    K = min(len(etiquetas), max(256, max_class + 5))
    print(f"indice: {len(etiquetas)} refs / {len(raw_id)} labels / {len(can_id)} canon "
          f"(colapsados {len(raw_id)-len(can_id)}); max refs/clase={max_class}; K={K}; "
          f"produccion k={K_RECUPERACION_FOTO} voto T={TEMPERATURA_VOTO_FOTO} "
          f"cap={MAX_CANDIDATOS_FOTO}", flush=True)
    res = {
        "index": {"refs": len(etiquetas), "labels": len(raw_id),
                  "canonical_species": len(can_id),
                  "collapsed_labels": len(raw_id) - len(can_id),
                  "K": K, "embedding_dim": int(matriz.shape[1])},
        "protocol": ("leave-one-out; self similarity=-10; _nombre_checklist then species "
                     "binomial (first two tokens); canon_distinct=first neighbour appearance; "
                     f"agent_actual k={K_RECUPERACION_FOTO} -> weighted species vote "
                     f"exp((s-s0)/{TEMPERATURA_VOTO_FOTO}) -> max {MAX_CANDIDATOS_FOTO}; "
                     "levels via checklist"),
        "benchmarks": {},
    }
    for nombre, consultas in benchmarks(orden, etiquetas).items():
        res["benchmarks"][nombre] = evaluar(matriz, consultas, y_raw, y_can, K,
                                            nombre, gen_can, fam_can, etiquetas, can_id)
    res["elapsed_s"] = round(time.time() - t0, 1)
    SALIDA_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"indice: {res['index']}"]
    for nombre, r in res["benchmarks"].items():
        a = r["agent_actual"]
        nv = r["niveles"]
        lineas.append(
            f"{nombre}: n={r['n']} raw top1/3/5={r['raw']['top1']}/{r['raw']['top3']}/{r['raw']['top5']} | "
            f"canon top1/3/5={r['canon_distinct']['top1']}/{r['canon_distinct']['top3']}/{r['canon_distinct']['top5']} | "
            f"actual top1/3={a['top1']}/{a['top3']} (k={a['k_recuperacion']} cap={a['max_candidatos']} "
            f"unicos={a['avg_unique_candidates']}) | "
            f"familia 1/3={nv['familia_top1']}/{nv['familia_top3']} "
            f"genero 1/3={nv['genero_top1']}/{nv['genero_top3']} | "
            f"k_top3=" + " ".join(f"{k}:{r['k_sensitivity'][str(k)]['top3']}" for k in KS))
    linea = "\n".join(lineas) + f"\n({res['elapsed_s']}s)\n"
    SALIDA_LOG.write_text(linea, encoding="utf-8")
    print(linea, flush=True)


if __name__ == "__main__":
    main()
