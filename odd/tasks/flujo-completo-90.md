# Feature: full-flow 90-95% butterfly identification (ronda 13+)

Objective: raise the honestly measured **full-flow** accuracy (candidate list + key/pista
confirmation) toward 90-95% using only this CPU-only PC (i5-1135G7, 15 GiB RAM, no GPU,
115 GB free), without freezing the machine.

## Why / context

- The user selected "flujo completo (candidatos + confirmacion)" as the target definition.
- Production v16 (deployed 2026-12-18): BioCLIP2 frozen ONNX + k-NN 42,280 refs / 4,093
  label taxa; declared top-1 60.2%. README states the reachable 90-95% is the full flow,
  not top-1 species.
- Prior levers are closed by measurement (centroid, RRF r2+BioCLIP2, TTA, DINOv2, geo-prior,
  ArcFace +0.8, LoRA, ViT-L fine-tune freezes the PC). Remaining work is data diversity,
  candidate-retrieval correctness, label hygiene, and measuring the combined flow.

## Baseline v16 (measured)

Raw top-k neighbor protocol (README / metrica.json):

| Benchmark | n | top-1 | top-3 | top-5 |
| --- | --- | --- | --- | --- |
| Guia fija | 11,332 | 49.2 | 66.9 | 73.9 |
| Campo ext2 | 8,961 | 56.9 | 80.3 | 87.1 |
| Web ext4 | 5,032 | 70.0 | 86.4 | 91.1 |
| Museo ext5 | 9,446 | 74.0 | 87.7 | 91.5 |

Distinct canonical-class candidate protocol (production semantics: `_nombre_checklist`
+ dedup unique candidates, LOO on v16, `_nombre_checklist` collapses 4,093 -> 3,925 labels):

| Benchmark | n | top-1 | top-3 | top-5 |
| --- | --- | --- | --- | --- |
| Guia fija | 11,332 | 49.6 | 70.7 | 78.5 |
| Campo ext2 | 8,961 | 63.4 | 88.2 | 92.8 |
| Ext3 | 5,773 | 65.2 | 88.6 | 93.7 |
| Web ext4 | 5,032 | 71.3 | 91.2 | 95.0 |
| Museo ext5 | 9,446 | 74.8 | 91.4 | 95.2 |

Production `agent_actual` after T3a (k=20 -> cap 3 unique canonical species) equals
`canon_distinct` top-1/top-3 on all five benchmarks (same values above), with avg unique
candidates 2.99/2.95/2.93/2.91/2.95. Family/genus coverage of those candidates: familia
top1/top3 95.5/99.5 (guia), 97.3/99.7 (campo), 97.3/99.7 (ext3), 97.9/99.8 (web),
98.1/99.7 (museo); genero top1/top3 81.6/91.8, 92.4/96.9, 92.5/97.6, 92.3/97.9, 91.4/97.3.

Known defects/pending state:
- Ronda 13 ingestion stopped at class 3,600/4,093: 7,051 photos / 1,307 classes of
  neighbor-country iNat observations in `agente-datos/imagenes/externas_vecinos/`.
  `scripts/ronda13_pipeline.py` VEC bug fixed and ONNX embedding running in background
  (cache `modelos/tiles_embeds_vecraw.npy` saved every 200; resume-safe by route).
- Index exact-image duplicate audit (v16, 42,280 refs): 2,019 duplicate md5 groups (4,219
  rows); 1,981 groups span >1 raw label (4,135 rows); 1,543 groups span >1 canonical label
  under `_nombre_checklist` (3,219 rows); 438 groups (916 rows) differ only in raw label
  and collapse to the same `_nombre_checklist` name. Many canonical conflicts are
  trinomial/subspecies guide names (e.g. `Abaeis albula albula` vs `Eurema albula`) that
  `_nombre_checklist` leaves unmapped because `fotoguia_indice.csv` marks them `sin_match`.
- Production photo route requested k=3 raw neighbors -> candidates could be <3 unique (T1).
  Fixed in T3a (k=20 -> up to 3 unique canonical).

## Constraints

- CPU-only: heavy compute in background with at most 3 threads + `nice`, never the
  ViT-L fine-tune. No GPU assumptions.
- S6 single source: candidate labels/nomenclature must stay grounded in `agente-datos/`
  (checklist, equivalences, corpus). Report measured numbers only; no inflated claims.
- Honest flow: never asserts species by photo; raises declared rate are re-measured.
- Leave-one-out protocol on benchmarks; keep `orden == labels == embeds` assertions.
- Do not deploy an index regression: backup v16 and restore if round 13 does not win.

## Authorization / scope

Authorized: implement/measure the tasks below in `Projecto-AGENTE-IA-REDABC` on branch
`feature/flujo-completo-90`, heavy embedding in background with capped threads, update
metrica/docs/tests only with observed evidence. Not authorized: push/merge/PR, changing
the 3,642 species figure (S11), external taxonomy outside the corpus, disabling RDD.

## Acceptance criteria

- Reproducible full-flow evaluator reporting raw and canonical-distinct candidate coverage
  (top-1/3/5), current agent behavior, and k-sensitivity on all benchmarks.
- Ronda 13 completed and measured; deployed only if honest benchmarks do not regress and
  candidate coverage improves.
- Candidate retrieval returns up to 3 unique canonical candidates (measure before/after).
- Label-hygiene findings measured; any cleanup applied only with evidence and no S6 risk.
- Full-flow (photo candidates + confirmation) measured and reported honestly against the
  90-95% target; all tests green; metrica.json/README verified.

## Delivery strategy

- Strategy: `ask-on-risk` (default). Forecast: ~350 authored changed lines (scripts +
  small production edits + docs), below the ~400 heuristic; keep work-unit commits.
- Work units: T1 evaluator commit; T2 ronda 13 pipeline/ingest (commit only code/log
  evidence, no binary index in git); T3 retrieval/hygiene commit with tests; T4 docs +
  metrics commit.

## Tasks

- [x] **T1 — Canonical full-flow benchmark (baseline)** — route: inline (single new script
  + measurement). Write `scripts/eval_flujo_completo.py` measuring on v16: raw top-k,
  canonical-distinct top-k, current production k=3 raw -> dedup behavior, and k-sensitivity
  (k=3,5,10,20,50,200) for guia/campo/ext3/web/museo; by level (family/genus/species).
  Save `modelos/eval_flujo_completo.json` + log. Checks: alignment asserts; baseline numbers
  match those recorded above.
- [ ] **T2 — Complete ronda 13 (neighbor-country field refs)** — route: inline edit (1-3
  lines) + background ingest/embed jobs with <=3 threads. Fix `VEC` bug in
  `scripts/ronda13_pipeline.py`; resume `ingestar_vecinos.py`; embed all vecinos photos with
  BioCLIP2 ONNX into `tiles_embeds_vecraw.npy` + `vec_rutas.json`; run autoconsistency
  filter + dedup + ext6 fusion; measure with T1; deploy only if honest non-regression and
  improved candidate coverage, else restore v16. Checks: cache/routes/order asserts, benchmark
  before/after, production tests + banco F.
- [x] **T3a — Candidate retrieval k=20 -> up to 3 unique canonical species** — route: inline
  (one production file + tests). Applied in `agente/nucleo.py` (`K_RECUPERACION_FOTO=20`,
  `MAX_CANDIDATOS_FOTO=3`) and covered by `test_foto_dedup` + `test_foto_tres_candidatos`.
  Observed after production tests 13/13 and clave 9/9 green. Full-flow re-measure pending
  T2/T3b.
- [ ] **T3b — Index label hygiene (cross-class duplicates + synonym canonicalization)** —
  route: inline measurement/audit; delegate writer only if 2+ files change. Audit exact
  cross-class duplicate images and synonym canonicalization (`_nombre_checklist`); decide
  cleanup with evidence, apply only if S6-safe and benchmarks do not regress; re-measure.
- [ ] **T4 — Combined full-flow confirmation measurement + closeout** — route: inline
  measurement/verification + docs. Measure photo candidates x descriptor/key confirmation on
  cases with independent user evidence; report full-flow results per domain vs 90-95% target;
  update `modelos/metrica.json`, README evidence, notes; run 13/13 + 9/9 + banco F honest;
  work-unit commits, RDD assessment per commit.

## Progress log

- L1 (user): chose "Flujo completo (Recomendado)" as target metric; authorized work.
- L2: read SPEC/README/notes, baseline canonical-distinct measured, branch created;
  feature doc created before first source write.
- L3 (T1 complete): `scripts/eval_flujo_completo.py` ran in 18.5 s on v16; raw numbers match
  metrica.json exactly. Key gap: production retrieves k=3 raw neighbors then canonical-dedups,
  delivering only 2.27/1.78/1.75/1.67/1.73 unique candidates (guia/campo/ext3/web/museo) and
  top-3 coverage 67.2/83.0/82.8/86.9/87.9%. Retrieving k=10-20 raw then showing 3 canonical
  unique candidates recovers the canonical-distinct ceiling: 70.7/88.2/88.6/91.2/91.4%.
  Outputs: `modelos/eval_flujo_completo.json`, `.log`.
- L4 (T2 in progress): backup v16 saved (`modelos/backup_v16/`), ONNX parity with index
  verified cos=1.000000 in ext2/ext4/ext5/png; `ronda13_pipeline.py` `VEC` bug fixed and
  embedding rewritten to production ONNX (3 threads, nice, resumable by route); background
  job started for 7,053 vecinos photos (~0.66 s/img with 3 threads).
- L5 (T3a + evaluator follow-ups): independent T1/T3a verifications found evaluator missing
  k=200/levels and production protocol stale, plus `_nombre_checklist` rescanning CSV per
  hit and lookalike gate starved by early cap. Fixed: evaluator now reports k=200,
  family/genus top1/top3, `agent_actual` (k=20 cap 3) and `agent_pre_t3a`; memoized
  checklist name lookup (0.005 ms/call vs ~13 ms); lookalike gate sees all unique k=20
  candidates while display caps at 3; tightened exact-candidate test + added
  `lookalikecola` test. Evaluator re-run on v16 in 44.5 s; tests: 13/13, 9/9, focused
  dedup/tres/lookalikecola/nomariposa/sinonimos all pass. Commits: T1 `91d7607`, T3a
  `5de1326`, follow-up commit for these fixes.
- L6 (T3b audit): md5 audit found 2,019 duplicate groups / 4,219 rows; 1,543 groups
  (3,219 rows) span conflicting canonical labels under current `_nombre_checklist`,
  largely unmapped trinomial/subspecies guide labels vs checklist species. Investigate
  evidence-backed canonicalization/cleanup and measure effect before touching index.
