"""Retrieval-side improvement sweep on the production v17 photo index (honest LOO).

Tests cheap embedding-space / ranking transforms over the frozen BioCLIP2 index with the
exact production canonical protocol: leave-one-out, self similarity = -10, `_nombre_checklist`
then species binomial (first two tokens), unique canonical species ordered by first neighbour
appearance (top-1/3/5), plus production k=20 -> at most 3 candidates.

Variants: mean-centering, top-PC removal (1, 3), regularized PCA whitening (eps 0.1/1.0 of
mean eigenvalue), PCA-256 reduction, CSLS hubness correction (k=5,10), alpha-query expansion
(k=3,5,10 and pure k=5), database-side augmentation (k=3,5; transductive caveat) and
similarity-weighted species voting over raw top-20/50. The sweep was run on v17 before
the T5 production deployment; its `actual` baseline stays k=20 first-appearance.

Outputs: modelos/eval_mejoras_recuperacion.json/.log. Read-only on the index; baseline must
match modelos/eval_flujo_completo.json within float32 tie tolerance.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from agente.nucleo import _nombre_checklist  # noqa: E402
from eval_flujo_completo import archivos_indice, benchmarks, pct  # noqa: E402

CAP_BASELINE_V17 = 3  # pre-T5 production baseline showed at most 3 candidates

EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
EVAL_BASE = RAIZ / "modelos" / "eval_flujo_completo.json"
SALIDA_JSON = RAIZ / "modelos" / "eval_mejoras_recuperacion.json"
SALIDA_LOG = RAIZ / "modelos" / "eval_mejoras_recuperacion.log"
K = 256
CHUNK = 512
K_PRODUCCION_V17 = 20  # pre-T5 production baseline (k=20, first-appearance dedup)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def _nombre_especie(label):
    return " ".join(_nombre_checklist(label).split()[:2])


def l2n(A):
    A = np.asarray(A, dtype=np.float32)
    nrm = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.maximum(nrm, 1e-12)


def rank_space(Q, M, self_rows, chunk=CHUNK, topk=K):
    """Top-k reference indices per query row (self similarity forced to -10)."""
    nq = len(Q)
    idx_out = np.empty((nq, topk), dtype=np.int32)
    sim_out = np.empty((nq, topk), dtype=np.float32)
    for ini in range(0, nq, chunk):
        fin = min(ini + chunk, nq)
        S = Q[ini:fin] @ M.T
        S[np.arange(fin - ini), self_rows[ini:fin]] = -10.0
        part = np.argpartition(-S, topk, axis=1)[:, :topk]
        vals = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-vals, axis=1)
        idx_out[ini:fin] = np.take_along_axis(part, order, axis=1)
        sim_out[ini:fin] = np.take_along_axis(vals, order, axis=1)
    return idx_out, sim_out


def ref_topk_means(X, ks, chunk=1024):
    """Mean similarity of each reference to its own top-k other references."""
    n = len(X)
    out = {k: np.empty(n, dtype=np.float32) for k in ks}
    kmax = max(ks)
    for ini in range(0, n, chunk):
        fin = min(ini + chunk, n)
        S = X[ini:fin] @ X.T
        S[np.arange(fin - ini), np.arange(ini, fin)] = -1.0
        part = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        vals = np.take_along_axis(S, part, axis=1)
        vals = -np.sort(-vals, axis=1)
        for k in ks:
            out[k][ini:fin] = vals[:, :k].mean(axis=1)
    return out


def rank_csls_multi(X, q_rows, rq_dict, rx_dict, ks, chunk=CHUNK, topk=K):
    nq = len(q_rows)
    outs = {k: np.empty((nq, topk), dtype=np.int32) for k in ks}
    for ini in range(0, nq, chunk):
        fin = min(ini + chunk, nq)
        S = X[q_rows[ini:fin]] @ X.T
        S[np.arange(fin - ini), q_rows[ini:fin]] = -10.0
        base = 2.0 * S
        for k in ks:
            S2 = base - rq_dict[k][ini:fin, None] - rx_dict[k][None, :]
            part = np.argpartition(-S2, topk, axis=1)[:, :topk]
            vals = np.take_along_axis(S2, part, axis=1)
            order = np.argsort(-vals, axis=1)
            outs[k][ini:fin] = np.take_along_axis(part, order, axis=1)
        del S, base
    return outs


def evaluate_top(top_idx, ranges, q_tc_py, y_can_py):
    out = {}
    for name, (ini, fin) in ranges.items():
        rows = top_idx[ini:fin].tolist()
        c1 = c3 = c5 = a1 = a3 = uniq = 0
        for r, row in enumerate(rows):
            tc = q_tc_py[ini + r]
            uc = []
            visto = set()
            for j in row:
                c = y_can_py[j]
                if c not in visto:
                    visto.add(c)
                    uc.append(c)
                    if len(uc) == 5:
                        break
            c1 += int(bool(uc) and uc[0] == tc)
            c3 += int(tc in uc[:3])
            c5 += int(tc in uc[:5])
            up = []
            visto2 = set()
            for j in row[:K_PRODUCCION_V17]:
                c = y_can_py[j]
                if c not in visto2:
                    visto2.add(c)
                    up.append(c)
            a1 += int(bool(up) and up[0] == tc)
            a3 += int(tc in up[:CAP_BASELINE_V17])
            uniq += min(CAP_BASELINE_V17, len(up))
        n = fin - ini
        out[name] = {"n": n, "top1": c1, "top3": c3, "top5": c5,
                     "actual_top1": a1, "actual_top3": a3, "uniq": uniq}
    return out


def evaluate_vote(top_idx, top_sim, ranges, q_tc_py, y_can_np, m, temp):
    out = {}
    for name, (ini, fin) in ranges.items():
        canon = y_can_np[top_idx[ini:fin, :m]].tolist()
        sims = top_sim[ini:fin, :m].tolist()
        c1 = c3 = c5 = 0
        for r in range(fin - ini):
            tc = q_tc_py[ini + r]
            cs = canon[r]
            ss = sims[r]
            s0 = ss[0]
            acc = {}
            for c, s in zip(cs, ss):
                w = math.exp((s - s0) / temp)
                acc[c] = acc.get(c, 0.0) + w
            order = sorted(acc.items(), key=lambda kv: -kv[1])
            top = [c for c, _ in order[:5]]
            if not top:
                continue
            c1 += int(top[0] == tc)
            c3 += int(tc in top[:3])
            c5 += int(tc in top[:5])
        n = fin - ini
        out[name] = {"n": n, "top1": c1, "top3": c3, "top5": c5}
    return out


def summarize(counts):
    per = {}
    tot = {"n": 0, "top1": 0, "top3": 0, "top5": 0, "actual_top3": 0}
    s5 = {"n": 0, "top1": 0, "top3": 0, "top5": 0}
    for name, a in counts.items():
        per[name] = {
            "n": a["n"],
            "top1": pct(a["top1"], a["n"]),
            "top3": pct(a["top3"], a["n"]),
            "top5": pct(a["top5"], a["n"]),
            "actual_top1": pct(a.get("actual_top1", a["top1"]), a["n"]),
            "actual_top3": pct(a.get("actual_top3", a["top3"]), a["n"]),
            "avg_unique": round(a.get("uniq", 0) / max(1, a["n"]), 2),
        }
        tot["n"] += a["n"]
        tot["top1"] += a["top1"]
        tot["top3"] += a["top3"]
        tot["top5"] += a["top5"]
        tot["actual_top3"] += a.get("actual_top3", a["top3"])
        if name != "vecinos_ext6":
            s5["n"] += a["n"]
            s5["top1"] += a["top1"]
            s5["top3"] += a["top3"]
            s5["top5"] += a["top5"]
    return {
        "per_bench": per,
        "pooled6": {
            "n": tot["n"],
            "top1": pct(tot["top1"], tot["n"]),
            "top3": pct(tot["top3"], tot["n"]),
            "top5": pct(tot["top5"], tot["n"]),
            "actual_top3": pct(tot["actual_top3"], tot["n"]),
        },
        "pooled_same5": {
            "n": s5["n"],
            "top1": pct(s5["top1"], s5["n"]),
            "top3": pct(s5["top3"], s5["n"]),
            "top5": pct(s5["top5"], s5["n"]),
        },
    }


def main():
    X = np.load(EMBEDS).astype(np.float32)
    etiquetas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
    orden = archivos_indice()
    assert len(orden) == len(etiquetas) == len(X), (
        f"desalineado: {len(orden)} {len(etiquetas)} {len(X)}")
    assert [a.parent.name.replace("_", " ") for a in orden] == etiquetas, "scan labels"
    assert np.isfinite(X).all(), "non-finite embeddings"
    log(f"indice {X.shape}, labels {len(set(etiquetas))}")

    canon_por_label = {l: _nombre_especie(l) for l in set(etiquetas)}
    canon_labels = [canon_por_label[l] for l in etiquetas]
    can_id = {l: i for i, l in enumerate(sorted(set(canon_labels)))}
    y_can = np.array([can_id[l] for l in canon_labels], dtype=np.int32)
    y_can_py = y_can.tolist()
    log(f"canon species {len(can_id)}")

    bm = benchmarks(orden, etiquetas)
    bench_names = list(bm.keys())
    q_parts, ranges = [], {}
    off = 0
    for name in bench_names:
        rows = np.asarray(bm[name], dtype=np.int32)
        q_parts.append(rows)
        ranges[name] = (off, off + len(rows))
        off += len(rows)
    q_rows = np.concatenate(q_parts)
    q_tc = y_can[q_rows]
    q_tc_py = q_tc.tolist()
    log(f"queries {len(q_rows)}: " + ", ".join(f"{k}={v[1]-v[0]}" for k, v in ranges.items()))

    res = {
        "fecha": "2026-12-20",
        "index": {"refs": int(X.shape[0]), "labels": len(set(etiquetas)),
                  "canonical_species": len(can_id), "embedding_dim": int(X.shape[1])},
        "protocol": (
            "leave-one-out on v17; self=-10; _nombre_checklist then species binomial; "
            "unique canon species by first neighbour appearance (top1/3/5), plus production "
            "k=20 -> max 3; pooled6 = 47,168 queries; pooled_same5 excludes vecinos_ext6"),
        "variants": {},
        "deltas_vs_raw": {},
    }
    log_path = []

    def record(name, summary, note=""):
        if note:
            summary["note"] = note
        res["variants"][name] = summary
        base = res["variants"].get("raw")
        if base is not None and name != "raw":
            d = {
                "pooled6_top1": round(summary["pooled6"]["top1"] - base["pooled6"]["top1"], 2),
                "pooled6_top3": round(summary["pooled6"]["top3"] - base["pooled6"]["top3"], 2),
                "pooled6_top5": round(summary["pooled6"]["top5"] - base["pooled6"]["top5"], 2),
                "same5_top3": round(summary["pooled_same5"]["top3"] - base["pooled_same5"]["top3"], 2),
                "min_bench_top3_delta": round(min(
                    summary["per_bench"][b]["top3"] - base["per_bench"][b]["top3"]
                    for b in bench_names), 2),
                "min_bench_top1_delta": round(min(
                    summary["per_bench"][b]["top1"] - base["per_bench"][b]["top1"]
                    for b in bench_names), 2),
            }
            res["deltas_vs_raw"][name] = d
        line = (f"{name}: pooled6 {summary['pooled6']['top1']}/{summary['pooled6']['top3']}/"
                f"{summary['pooled6']['top5']} same5_top3 {summary['pooled_same5']['top3']} "
                f"| " + " ".join(f"{b}:{summary['per_bench'][b]['top1']}/"
                                 f"{summary['per_bench'][b]['top3']}" for b in bench_names))
        if name in res["deltas_vs_raw"]:
            d = res["deltas_vs_raw"][name]
            line += (f" | d6_top3 {d['pooled6_top3']:+.1f} same5_top3 {d['same5_top3']:+.1f} "
                     f"min_bench_top3 {d['min_bench_top3_delta']:+.1f}")
        log(line)
        log_path.append(line)
        res["elapsed_s"] = round(time.time() - T0, 1)
        SALIDA_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # raw baseline
    top_raw_idx, top_raw_sim = rank_space(X[q_rows], X, q_rows)
    raw_counts = evaluate_top(top_raw_idx, ranges, q_tc_py, y_can_py)
    record("raw", summarize(raw_counts))

    # compare against committed evaluator
    try:
        base_eval = json.loads(EVAL_BASE.read_text(encoding="utf-8"))
        diffs = []
        for b in bench_names:
            if b not in base_eval["benchmarks"]:
                continue
            r0 = base_eval["benchmarks"][b]
            r1 = res["variants"]["raw"]["per_bench"][b]
            for key, k_eval in (("top1", "canon_distinct"), ("top3", "canon_distinct"),
                                ("top5", "canon_distinct")):
                diffs.append(abs(r1[key] - r0[k_eval][key]))
            # actual_top3 is the pre-T5 k=20 production baseline; agent_actual
            # intentionally changed to the T5 weighted vote, so it is not compared
        res["baseline_vs_committed_max_abs_diff"] = round(max(diffs), 2) if diffs else None
        log(f"baseline vs committed evaluator max_abs_diff={res['baseline_vs_committed_max_abs_diff']}")
        SALIDA_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    except (OSError, KeyError, ValueError) as e:
        log(f"baseline comparison unavailable: {e}")

    # soft-voting variants over raw top lists
    for m, temp, name in ((20, 0.01, "vote_m20_T0.01"), (20, 0.02, "vote_m20_T0.02"),
                          (50, 0.01, "vote_m50_T0.01")):
        counts = evaluate_vote(top_raw_idx, top_raw_sim, ranges, q_tc_py, y_can, m, temp)
        s = summarize(counts)
        for b in bench_names:
            s["per_bench"][b]["avg_unique"] = None
        record(name, s, note=f"weighted species vote, raw top-{m}, T={temp}")
        del counts

    # CSLS (raw space)
    ks_csls = (5, 10)
    log("computing ref top-k means for CSLS...")
    rx = ref_topk_means(X, ks_csls)
    rq = {k: top_raw_sim[:, :k].mean(axis=1) for k in ks_csls}
    csls_idx = rank_csls_multi(X, q_rows, rq, rx, ks_csls)
    for k in ks_csls:
        counts = evaluate_top(csls_idx[k], ranges, q_tc_py, y_can_py)
        record(f"csls_k{k}", summarize(counts), note=f"CSLS 2*s - r{k}(q) - r{k}(x) on raw")
        del csls_idx[k], counts
    log("CSLS done")

    # centering / PCA / whitening transforms
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    del mu
    Xc64 = Xc.astype(np.float64)
    C = (Xc64.T @ Xc64) / len(X)
    del Xc64
    w, V = np.linalg.eigh(C)
    order = np.argsort(-w)
    w = w[order]
    V = V[:, order]
    w_pos = np.maximum(w, 0.0)
    log(f"cov eig top5={np.round(w[:5], 4).tolist()} bottom={round(float(w[-1]), 6)}")

    def eval_transformed(Xt, name, note=""):
        Q = Xt[q_rows]
        top_idx, _ = rank_space(Q, Xt, q_rows)
        counts = evaluate_top(top_idx, ranges, q_tc_py, y_can_py)
        record(name, summarize(counts), note=note)
        del Q, top_idx, counts

    Xt = l2n(Xc)
    eval_transformed(Xt, "center", "normalize(x - mean(index)); transductive stats")
    del Xt

    for m in (1, 3):
        Vk = V[:, :m].astype(np.float32)
        Z = Xc - (Xc @ Vk) @ Vk.T
        Xt = l2n(Z)
        eval_transformed(Xt, f"center_top{m}", f"center then remove top-{m} PCs; transductive")
        del Vk, Z, Xt

    for c in (0.1, 1.0):
        eps = float(c * w_pos.mean())
        scale = 1.0 / np.sqrt(w_pos + eps)
        Tmat = (V * scale[None, :]).astype(np.float32)
        Z = Xc @ Tmat
        Xt = l2n(Z)
        eval_transformed(Xt, f"whiten_{c}", f"center + whitening eps={c}*mean(eig)={eps:.5g}; transductive")
        del Tmat, Z, Xt

    Vk = V[:, :256].astype(np.float32)
    Z = Xc @ Vk
    Xt = l2n(Z)
    eval_transformed(Xt, "pca256", "center + keep top-256 PCs; transductive")
    del Vk, Z, Xt, Xc, V, w, w_pos

    # query expansion from raw top lists
    def build_qe(k, alpha=3.0, include_query=True):
        nq = len(q_rows)
        out = np.empty((nq, X.shape[1]), dtype=np.float32)
        for ini in range(0, nq, 2048):
            fin = min(ini + 2048, nq)
            idx = top_raw_idx[ini:fin, :k]
            wq = np.clip(top_raw_sim[ini:fin, :k], 0.0, None) ** alpha
            acc = X[q_rows[ini:fin]].copy() if include_query else np.zeros(
                (fin - ini, X.shape[1]), dtype=np.float32)
            for j in range(k):
                acc += wq[:, j:j + 1] * X[idx[:, j]]
            out[ini:fin] = l2n(acc)
        return out

    for k in (3, 5, 10):
        Q = build_qe(k, include_query=True)
        top_idx, _ = rank_space(Q, X, q_rows)
        counts = evaluate_top(top_idx, ranges, q_tc_py, y_can_py)
        record(f"qe_k{k}", summarize(counts), note=f"alpha-QE k={k} alpha=3 including query")
        del Q, top_idx, counts

    Q = build_qe(5, include_query=False)
    top_idx, _ = rank_space(Q, X, q_rows)
    counts = evaluate_top(top_idx, ranges, q_tc_py, y_can_py)
    record("qe_pure_k5", summarize(counts), note="alpha-QE k=5 alpha=3 neighbours only")
    del Q, top_idx, counts

    # database-side augmentation (transductive caveat: DB built with query row present)
    def build_dba(ks=(3, 5), alpha=3.0, chunk=1024):
        n = len(X)
        kmax = max(ks)
        outs = {k: np.empty_like(X) for k in ks}
        for ini in range(0, n, chunk):
            fin = min(ini + chunk, n)
            S = X[ini:fin] @ X.T
            S[np.arange(fin - ini), np.arange(ini, fin)] = -1.0
            part = np.argpartition(-S, kmax, axis=1)[:, :kmax]
            vals = np.take_along_axis(S, part, axis=1)
            order = np.argsort(-vals, axis=1)
            idx = np.take_along_axis(part, order, axis=1)
            sims = np.take_along_axis(vals, order, axis=1)
            wgt = np.clip(sims, 0.0, None) ** alpha
            base = X[ini:fin]
            for k in ks:
                acc = base.copy()
                for j in range(k):
                    acc += wgt[:, j:j + 1] * X[idx[:, j]]
                outs[k][ini:fin] = l2n(acc)
        return outs

    log("building DBA matrices...")
    dba = build_dba((3, 5))
    for k in (3, 5):
        top_idx, _ = rank_space(X[q_rows], dba[k], q_rows)
        counts = evaluate_top(top_idx, ranges, q_tc_py, y_can_py)
        record(f"dba_k{k}", summarize(counts),
               note=f"DBA k={k} alpha=3 incl self weight 1; transductive (optimistic) caveat")
        del top_idx, counts, dba[k]

    SALIDA_LOG.write_text("\n".join(log_path) + f"\n({res['elapsed_s']}s)\n", encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
