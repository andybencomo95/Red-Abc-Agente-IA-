"""Honest full-flow (photo candidates + confirmation) measurement from existing evidence.

What this measures:
- Current production candidate ceiling in leave-one-out benchmarks (from
  `modelos/eval_flujo_completo.json`): top-1 = no confirmation, top-3 = ceiling if the true
  species is among the offered candidates and a correct confirmation picks it. This is a
  candidate-coverage ceiling, NOT a measured user-confirmation rate.
- Historical query bank `modelos/prueba_campo_resultados.jsonl` re-scored with the current
  species canonicalization from the stored top-3 lists (old retrieval k=3, so lower bound;
  query images are no longer on disk).
- How much taxonomic confirmation evidence (host plant, regional data) the corpus actually
  holds for those true classes: quantifies whether a confirmation-driven 90-95% claim can be
  evidenced.
- Banco F behavioral cases (from saved output): functional checks, not an accuracy sample.

Output: `modelos/eval_flujo_confirmacion.json` (and stdout).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.hospederas import cargar_hospederas  # noqa: E402
from agente.nucleo import _nombre_checklist  # noqa: E402
from agente.regiones import Regional, norm  # noqa: E402

JSONL = RAIZ / "modelos" / "prueba_campo_resultados.jsonl"
EVAL = RAIZ / "modelos" / "eval_flujo_completo.json"
BANCO_F = RAIZ / "modelos" / "banco_f_resultados.txt"
SALIDA = RAIZ / "modelos" / "eval_flujo_confirmacion.json"


def especie(label):
    return " ".join(_nombre_checklist(label).split()[:2])


def pct(a, n):
    return round(100.0 * a / n, 1) if n else 0.0


def evaluar_jsonl():
    filas = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines()
             if l.strip()]
    por_dom = defaultdict(lambda: {"n": 0, "stored_ok1": 0, "stored_ok3": 0,
                                   "canon_ok1": 0, "canon_ok3": 0, "uniq": 0})
    for r in filas:
        if "ok1" not in r or not r.get("top3"):
            continue
        dom = r.get("fuente") or "consultas_inat"
        d = por_dom[dom]
        d["n"] += 1
        d["stored_ok1"] += bool(r.get("ok1"))
        d["stored_ok3"] += bool(r.get("ok3"))
        true = especie(r["clase"]).lower()
        cand = []
        for x in r["top3"]:
            c = especie(x)
            if c not in cand:
                cand.append(c)
        d["canon_ok1"] += bool(cand) and cand[0].lower() == true
        d["canon_ok3"] += any(c.lower() == true for c in cand[:3])
        d["uniq"] += len(cand)
    out = {}
    for dom, d in sorted(por_dom.items()):
        n = d["n"]
        out[dom] = {
            "n": n,
            "stored_ok1": pct(d["stored_ok1"], n),
            "stored_ok3": pct(d["stored_ok3"], n),
            "canon_ok1": pct(d["canon_ok1"], n),
            "canon_ok3": pct(d["canon_ok3"], n),
            "avg_unique_candidates": round(d["uniq"] / n, 2),
        }
    # totals with and without Commons (Commons labels are known unreliable)
    for nombre, dominios in (("all", list(por_dom)),
                             ("sin_commons", [x for x in por_dom if x != "commons"])):
        n = sum(por_dom[x]["n"] for x in dominios)
        out[nombre] = {
            "n": n,
            "stored_ok1": pct(sum(por_dom[x]["stored_ok1"] for x in dominios), n),
            "stored_ok3": pct(sum(por_dom[x]["stored_ok3"] for x in dominios), n),
            "canon_ok1": pct(sum(por_dom[x]["canon_ok1"] for x in dominios), n),
            "canon_ok3": pct(sum(por_dom[x]["canon_ok3"] for x in dominios), n),
            "avg_unique_candidates": round(
                sum(por_dom[x]["uniq"] for x in dominios) / n, 2),
        }
    return out


def cobertura_confirmacion():
    filas = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines()
             if l.strip()]
    clases = {especie(r["clase"]) for r in filas if r.get("clase")}
    hosp = cargar_hospederas()
    reg = Regional()
    con_hosp = sum(1 for c in clases if norm(c) in hosp)
    con_reg = sum(1 for c in clases if reg.por_taxon.get(norm(c)))
    con_pers = sum(1 for c in clases if reg.personajes(c))
    return {
        "unique_true_classes": len(clases),
        "with_host_plant_record": con_hosp,
        "with_host_plant_pct": pct(con_hosp, len(clases)),
        "with_regional_row": con_reg,
        "with_regional_row_pct": pct(con_reg, len(clases)),
        "with_regional_characters": con_pers,
        "with_regional_characters_pct": pct(con_pers, len(clases)),
        "host_plant_species_in_corpus": len(hosp),
        "regional_taxa_in_corpus": len(reg.por_taxon),
    }


def evaluar_loo():
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    out = {"benchmarks": {}, "pooled": {}, "pooled_field_like": {}}
    for b, v in ev["benchmarks"].items():
        a = v["agent_actual"]
        out["benchmarks"][b] = {
            "n": v["n"],
            "agent_top1": a["top1"],
            "agent_top3": a["top3"],
            "agent_top5": a.get("top5", a["top3"]),
            "avg_unique_candidates": a["avg_unique_candidates"],
            "familia_top1": v["niveles"]["familia_top1"],
            "familia_top3": v["niveles"]["familia_top3"],
            "genero_top1": v["niveles"]["genero_top1"],
            "genero_top3": v["niveles"]["genero_top3"],
        }
    tot = sum(v["n"] for v in ev["benchmarks"].values())
    out["pooled"] = {
        "n": tot,
        "agent_top1": round(sum(v["n"] * v["agent_actual"]["top1"]
                                for v in ev["benchmarks"].values()) / tot, 1),
        "agent_top3": round(sum(v["n"] * v["agent_actual"]["top3"]
                                for v in ev["benchmarks"].values()) / tot, 1),
        "agent_top5": round(sum(v["n"] * v["agent_actual"].get("top5", v["agent_actual"]["top3"])
                                for v in ev["benchmarks"].values()) / tot, 1),
        "candidate_ceiling_top3": round(sum(v["n"] * v["agent_actual"]["top3"]
                                            for v in ev["benchmarks"].values()) / tot, 1),
        "candidate_ceiling_top5": round(sum(v["n"] * v["agent_actual"].get("top5", v["agent_actual"]["top3"])
                                            for v in ev["benchmarks"].values()) / tot, 1),
    }
    campo = [b for b in ev["benchmarks"] if b != "guia"]
    n2 = sum(ev["benchmarks"][b]["n"] for b in campo)
    out["pooled_field_like"] = {
        "benchmarks": campo,
        "n": n2,
        "agent_top1": round(sum(ev["benchmarks"][b]["n"] * ev["benchmarks"][b]["agent_actual"]["top1"]
                                for b in campo) / n2, 1),
        "agent_top3": round(sum(ev["benchmarks"][b]["n"] * ev["benchmarks"][b]["agent_actual"]["top3"]
                                for b in campo) / n2, 1),
        "agent_top5": round(sum(ev["benchmarks"][b]["n"] * ev["benchmarks"][b]["agent_actual"].get(
            "top5", ev["benchmarks"][b]["agent_actual"]["top3"])
            for b in campo) / n2, 1),
    }
    return out


def evaluar_banco_f():
    if not BANCO_F.exists():
        return {"available": False}
    txt = BANCO_F.read_text(encoding="utf-8")
    conteo = {}
    for etiqueta in ("PASA", "LIMITACION", "PARCIAL", "NO-EJECUTABLE"):
        conteo[etiqueta] = len(re.findall(rf"^\[{etiqueta}\]", txt, re.M))
    return {"available": True, **conteo, "total_cases": sum(conteo.values())}


def main():
    loo = evaluar_loo()
    jl = evaluar_jsonl()
    conf = cobertura_confirmacion()
    banco = evaluar_banco_f()
    bench = loo["benchmarks"]
    arriba = [b for b, v in bench.items() if v["agent_top3"] >= 90.0]
    abajo = [b for b, v in bench.items() if v["agent_top3"] < 90.0]
    arriba5 = [b for b, v in bench.items() if v["agent_top5"] >= 90.0]
    abajo5 = [b for b, v in bench.items() if v["agent_top5"] < 90.0]
    resumen = (
        f"Candidate ceiling with production top-5: reaches 90-95% in "
        f"{', '.join(arriba5) or 'none'} (top-5 "
        f"{min((bench[b]['agent_top5'] for b in arriba5), default=0)}-"
        f"{max((bench[b]['agent_top5'] for b in arriba5), default=0)}); "
        f"{', '.join(abajo5) or 'none'} below 90; pooled top-5 {loo['pooled']['agent_top5']} "
        f"(field-like pooled {loo['pooled_field_like']['agent_top5']}). "
        f"With the old top-3 cap: reaches 90-95% in {', '.join(arriba) or 'none'} "
        f"(top-3 {min((bench[b]['agent_top3'] for b in arriba), default=0)}-"
        f"{max((bench[b]['agent_top3'] for b in arriba), default=0)}); "
        f"{', '.join(abajo) or 'none'} below 90; pooled top-3 {loo['pooled']['agent_top3']} "
        f"(field-like pooled {loo['pooled_field_like']['agent_top3']}). "
        "No independent labelled confirmation set exists; confirmation evidence in corpus "
        f"is sparse (host plant {conf['with_host_plant_pct']}%, regional rows "
        f"{conf['with_regional_row_pct']}%, regional characters "
        f"{conf['with_regional_characters_pct']}% of true classes). "
        "90-95% full-flow cannot be claimed as user-confirmed accuracy."
    )
    out = {
        "protocol": ("candidate coverage from leave-one-out benchmarks (top-1 = no "
                     "confirmation; top-3 = ideal-confirmation ceiling, not a measured "
                     "confirmation rate); stored query bank re-scored with species "
                     "canonicalization; corpus confirmation-evidence coverage; banco F"),
        "full_flow_candidate_ceiling": loo,
        "historical_query_bank": {
            "source": "modelos/prueba_campo_resultados.jsonl",
            "note": ("stored top-3 came from old k=3 retrieval; images no longer on disk; "
                     "re-scored with current species canonicalization = historical lower bound"),
            "by_domain": jl,
        },
        "confirmation_evidence": conf,
        "banco_f": banco,
        "target_90_95": {
            "benchmarks_at_or_above_90_top3": arriba,
            "benchmarks_below_90_top3": abajo,
            "pooled_agent_top3": loo["pooled"]["agent_top3"],
            "pooled_field_like_top3": loo["pooled_field_like"]["agent_top3"],
            "benchmarks_at_or_above_90_top5": arriba5,
            "benchmarks_below_90_top5": abajo5,
            "pooled_agent_top5": loo["pooled"]["agent_top5"],
            "pooled_field_like_top5": loo["pooled_field_like"]["agent_top5"],
            "independent_user_confirmation_set": False,
            "can_claim_90_95_user_confirmed": False,
            "summary": resumen,
        },
    }
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("LOO agent candidates (top1/top3/top5):")
    for b, v in bench.items():
        print(f"  {b}: n={v['n']} top1={v['agent_top1']} top3={v['agent_top3']} "
              f"top5={v['agent_top5']} "
              f"fam={v['familia_top1']}/{v['familia_top3']} gen={v['genero_top1']}/{v['genero_top3']}")
    print("pooled:", loo["pooled"], "field-like:", loo["pooled_field_like"])
    print("historico jsonl:")
    for d, v in jl.items():
        print(f"  {d}: n={v['n']} stored={v['stored_ok1']}/{v['stored_ok3']} "
              f"canon={v['canon_ok1']}/{v['canon_ok3']} uniq={v['avg_unique_candidates']}")
    print("confirmacion:", conf)
    print("banco F:", banco)
    print("target:", out["target_90_95"]["summary"])


if __name__ == "__main__":
    main()
