"""T8: simulated confirmation step over the LOO photo benchmarks (honest upper bound).

What this measures:
- Photo candidates from production (T5/T7): k=50 raw neighbours -> similarity-weighted
  canonical species vote -> ordered unique candidates (top-5 displayed).
- Confirmation simulation using ONLY evidence the corpus actually holds for the true
  species: a regional hint (region listed for that species in `caracteres_regionales.csv`,
  excluding the national "Colombia" row) and a host-plant hint (`hospederas.py`).
  For each hint the production combination rule of `responder_foto` is applied: intersect
  the photo-voted species with the hint's species set, keep photo order, and fall back to
  the photo top-1 when the intersection is empty. Two variants are reported:
    * prod_full: intersection over all k=50 voted species (what `responder_foto` does);
    * cons_top5: intersection restricted to the displayed top-5 candidates.
- Coverage: how many true classes/queries in each benchmark have that evidence at all.

Honesty:
- The simulated hint is DERIVED FROM CORPUS EVIDENCE FOR THE TRUE SPECIES, so it is an
  optimistic upper bound for a user who gives the correct hint; it is NOT a measured
  user-confirmation rate. There is no independent labelled user-confirmation set.
- Classes without regional/host evidence are reported as uncovered; no number here
  supports claiming 90-95% user-confirmed full-flow accuracy.

Output: `modelos/eval_confirmacion_flujo.json` and `modelos/eval_confirmacion_flujo.log`.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from agente.descriptores import candidatos_por_descripcion  # noqa: E402
from agente.hospederas import cargar_hospederas  # noqa: E402
from agente.nucleo import K_RECUPERACION_FOTO, especies_por_voto  # noqa: E402
from agente.regiones import Regional, norm  # noqa: E402
import eval_flujo_completo as E  # noqa: E402

SALIDA_JSON = RAIZ / "modelos" / "eval_confirmacion_flujo.json"
SALIDA_LOG = RAIZ / "modelos" / "eval_confirmacion_flujo.log"
B = 256


def _binomio(nombre):
    return " ".join(nombre.lower().split()[:2])


def main():
    t0 = time.time()
    matriz = np.load(E.EMBEDS).astype(np.float32)
    etiquetas = json.loads(E.ETIQUETAS.read_text(encoding="utf-8"))
    orden = E.archivos_indice()
    assert len(orden) == len(etiquetas) == len(matriz), (
        f"desalineado: orden={len(orden)} labels={len(etiquetas)} embeds={len(matriz)}")
    canon_por_label = {l: E._nombre_especie(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    can_label = {i: l for l, i in can_id.items()}
    y_can = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    K = min(len(etiquetas), max(256, int(np.bincount(y_can).max()) + 5))

    reg = Regional()
    reg_sets = {r: {_binomio(c) for c in reg.taxones_de_region(r)} for r in reg.por_region}
    hosp = cargar_hospederas()

    def regiones_evidencia(nombre):
        rows = reg.por_taxon.get(norm(nombre), [])
        return sorted({r["region"] for r in rows if r["region"] and r["region"] != "Colombia"})

    # cache plant hint -> set of binomials from the descriptor rules
    planta_cache = {}

    def desc_b_de(planta):
        if planta not in planta_cache:
            desc = candidatos_por_descripcion(planta)
            planta_cache[planta] = {_binomio(t) for (t, _r, _f) in desc}
        return planta_cache[planta]

    resultados = {}
    for bench, consultas in E.benchmarks(orden, etiquetas).items():
        n = len(consultas)
        c = defaultdict(int)
        for ini in range(0, n, B):
            fin = min(ini + B, n)
            Q = matriz[consultas[ini:fin]]
            S = Q @ matriz.T
            idx = np.arange(fin - ini)
            S[idx, np.asarray(consultas[ini:fin])] = -10.0
            topk = np.argpartition(-S, K, axis=1)[:, :K]
            vals = np.take_along_axis(S, topk, axis=1)
            ordr = np.argsort(-vals, axis=1)
            top = np.take_along_axis(topk, ordr, axis=1)
            top_s = np.take_along_axis(vals, ordr, axis=1)
            for r in range(fin - ini):
                iq = consultas[ini + r]
                tc = int(y_can[iq])
                true_name = can_label[tc]
                neigh = top[r]
                vecinos = [(etiquetas[j], float(top_s[r][k]))
                           for k, j in enumerate(neigh[:K_RECUPERACION_FOTO])]
                up = [can_id[nm] for nm in especies_por_voto(vecinos) if nm in can_id]
                binomios_up = [_binomio(can_label[x]) for x in up]
                c["n"] += 1
                c["photo_top1"] += bool(up and up[0] == tc)
                c["photo_top5"] += bool(tc in up[:5])
                # --- regional hint simulation (one trial per evidence region) ---
                regs = regiones_evidencia(true_name)
                if regs:
                    c["reg_queries"] += 1
                    c["reg_ceiling5"] += bool(tc in up[:5])
                    c["reg_photo_top1"] += bool(up and up[0] == tc)
                    q_trials = q_prod = q_cons = q_true = q_true5 = 0
                    for rg in regs:
                        rset = reg_sets.get(rg, set())
                        inter = [x for x, b in zip(up, binomios_up) if b in rset]
                        inter5 = [x for x in inter if x in up[:5]]
                        cand_full = (inter[0] if inter else (up[0] if up else -1)) == tc
                        cand_cons = (inter5[0] if inter5 else (up[0] if up else -1)) == tc
                        true_full = tc in inter
                        true_top5 = tc in inter5
                        c["reg_trials"] += 1
                        c["reg_retained"] += len(inter)
                        c["reg_prod_full"] += bool(cand_full)
                        c["reg_cons_top5"] += bool(cand_cons)
                        c["reg_retiene_true_full"] += bool(true_full)
                        c["reg_retiene_true_top5"] += bool(true_top5)
                        q_trials += 1
                        q_prod += int(cand_full)
                        q_cons += int(cand_cons)
                        q_true += int(true_full)
                        q_true5 += int(true_top5)
                    # Equal weight per covered query (each query averaged over its regions)
                    c["reg_query_macro_prod"] += q_prod / q_trials
                    c["reg_query_macro_cons5"] += q_cons / q_trials
                    c["reg_query_macro_true"] += q_true / q_trials
                    c["reg_query_macro_true5"] += q_true5 / q_trials
                # --- host-plant hint simulation ---
                h = hosp.get(norm(true_name))
                if h:
                    c["host_queries"] += 1
                    c["host_ceiling5"] += bool(tc in up[:5])
                    db = desc_b_de(h["planta"])
                    inter = [x for x, b in zip(up, binomios_up) if b in db]
                    c["host_retained"] += len(inter)
                    c["host_prod_full"] += bool((inter[0] if inter else (up[0] if up else -1)) == tc)
        resultados[bench] = dict(c)
        print(f"{bench}: n={c['n']} photo_top1={c['photo_top1']} photo_top5={c['photo_top5']} "
              f"reg_q={c['reg_queries']} reg_trials={c['reg_trials']} "
              f"reg_prod_full={c['reg_prod_full']} reg_cons_top5={c['reg_cons_top5']} "
              f"host_q={c['host_queries']}", flush=True)

    def resumen(bloques):
        total = defaultdict(int)
        for b in bloques:
            for k, v in resultados[b].items():
                total[k] += v
        n, nt, nq = total["n"], total["reg_trials"], total["reg_queries"]
        out = {
            "benchmarks": list(bloques),
            "n": n,
            "photo_top1_pct": E.pct(total["photo_top1"], n),
            "photo_top5_pct": E.pct(total["photo_top5"], n),
            "regional": {
                "queries_covered": nq,
                "coverage_pct_of_queries": E.pct(nq, n),
                "hint_trials": nt,
                "ceiling_top5_on_covered_pct": E.pct(total["reg_ceiling5"], nq),
                "photo_top1_on_covered_pct": E.pct(total["reg_photo_top1"], nq),
                "avg_retained_species_per_trial": round(total["reg_retained"] / max(1, nt), 2),
                "prod_full_top1_pct_of_trials": E.pct(total["reg_prod_full"], nt),
                "cons_top5_top1_pct_of_trials": E.pct(total["reg_cons_top5"], nt),
                "true_retained_full_pct_of_trials": E.pct(total["reg_retiene_true_full"], nt),
                "true_retained_top5_pct_of_trials": E.pct(total["reg_retiene_true_top5"], nt),
                "prod_full_top1_query_macro_pct": E.pct(total["reg_query_macro_prod"], nq),
                "cons_top5_top1_query_macro_pct": E.pct(total["reg_query_macro_cons5"], nq),
                "true_retained_full_query_macro_pct": E.pct(total["reg_query_macro_true"], nq),
            },
            "host_plant": {
                "queries_covered": total["host_queries"],
                "coverage_pct_of_queries": E.pct(total["host_queries"], n),
                "ceiling_top5_on_covered_pct": E.pct(total["host_ceiling5"], total["host_queries"]),
                "prod_full_top1_pct_of_covered": E.pct(total["host_prod_full"], total["host_queries"]),
                "avg_retained_species": round(total["host_retained"] / max(1, total["host_queries"]), 2),
            },
        }
        return out

    todas = list(resultados)
    campo = [b for b in todas if b != "guia"]
    pooled = resumen(todas)
    field_like = resumen(campo)

    reg_pool = pooled["regional"]
    resumen_txt = (
        f"Simulated confirmation with corpus-derived hints (upper bound, NOT user-confirmed): "
        f"photo top-1 {pooled['photo_top1_pct']}% / top-5 {pooled['photo_top5_pct']}% pooled "
        f"(field-like top-1 {field_like['photo_top1_pct']}% / top-5 {field_like['photo_top5_pct']}%); "
        f"regional evidence covers {reg_pool['coverage_pct_of_queries']}% of pooled queries "
        f"({pooled['regional']['hint_trials']} hint trials); on covered queries the ideal "
        f"ceiling is {reg_pool['ceiling_top5_on_covered_pct']}% vs photo top-1 "
        f"{reg_pool['photo_top1_on_covered_pct']}%, and the simulated regional confirmation "
        f"reaches {reg_pool['prod_full_top1_pct_of_trials']}% of trials (production rule) / "
        f"{reg_pool['cons_top5_top1_pct_of_trials']}% (top-5-only filter), or "
        f"{reg_pool['prod_full_top1_query_macro_pct']}% / "
        f"{reg_pool['cons_top5_top1_query_macro_pct']}% with equal weight per covered query "
        f"(mean over each query's regions); true species kept "
        f"in {reg_pool['true_retained_full_pct_of_trials']}% of trials. Host-plant evidence "
        f"covers {pooled['host_plant']['coverage_pct_of_queries']}% of pooled queries. "
        "No independent labelled confirmation set exists; 90-95% full-flow cannot be claimed "
        "as user-confirmed accuracy."
    )

    out = {
        "protocol": ("leave-one-out photo benchmarks; production k=50 weighted species vote; "
                     "confirmation simulated with corpus-derived regional (non-Colombia) and "
                     "host-plant hints for the true species; production combined rule "
                     "(photo-voted species intersect hint set, photo order, fallback photo "
                     "top-1) plus top-5-restricted variant; upper bound, not a measured "
                     "user-confirmation rate"),
        "benchmarks": resultados,
        "pooled": pooled,
        "pooled_field_like": field_like,
        "target_90_95": {
            "independent_user_confirmation_set": False,
            "can_claim_90_95_user_confirmed": False,
            "simulated_corpus_hint_upper_bound_only": True,
            "summary": resumen_txt,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    SALIDA_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [resumen_txt, "", "benchmarks:"]
    for b, c in resultados.items():
        lineas.append(f"  {b}: {json.dumps(dict(sorted(c.items())), ensure_ascii=False)}")
    lineas.append("")
    lineas.append("pooled: " + json.dumps(pooled, ensure_ascii=False))
    lineas.append("pooled_field_like: " + json.dumps(field_like, ensure_ascii=False))
    SALIDA_LOG.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(resumen_txt)
    print(f"elapsed {round(time.time() - t0, 1)}s -> {SALIDA_JSON}")


if __name__ == "__main__":
    main()
