# Feature: full-flow 90-95% butterfly identification (ronda 13+)

Objective: raise the honestly measured **full-flow** accuracy (candidate list + key/pista
confirmation) toward 90-95% using only this CPU-only PC (i5-1135G7, 15 GiB RAM, no GPU,
115 GB free), without freezing the machine.

## Why / context

- The user selected "flujo completo (candidatos + confirmacion)" as the target definition.
- Production v16 (deployed 2026-12-18): BioCLIP2 frozen ONNX + k-NN 42,280 refs / 4,093
  label taxa; declared top-1 60.2%. README states the reachable 90-95% is the full flow,
  not top-1 species. **Update 2026-12-20: production v17 deployed with ronda 13 (48,904
  refs / 4,093 taxa; +6,624 neighbor-country refs; declared top-1 60.2%).**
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

Production `agent_actual` with the original `_nombre_checklist` dedup (T3a, k=20 -> cap 3
unique labels) gave 70.7 / 88.2 / 88.6 / 91.2 / 91.4 top-3, matching the table above.

### Species-level canonical protocol (T3b, T3a-compatible)

`_nombre_checklist` leaves trinomial subspecies labels (`Actinote anteas anteas`) distinct
from their species binomial (`Actinote anteas`); production now collapses any mapped label to
its species binomial (first two tokens) before dedup, and the evaluator applies the same
rule. Index labels collapse 4,093 -> 3,366 species (2,842 binomials + 1,251 trinomials).

| Benchmark | n | top-1 | top-3 | top-5 | actual top-3 |
| --- | --- | --- | --- | --- | --- |
| Guia fija | 11,332 | 55.4 | 75.9 | 82.5 | 75.9 |
| Campo ext2 | 8,961 | 77.9 | 91.7 | 94.7 | 91.6 |
| Ext3 | 5,773 | 77.4 | 91.7 | 95.4 | 91.7 |
| Web ext4 | 5,032 | 76.6 | 92.8 | 95.9 | 92.7 |
| Museo ext5 | 9,446 | 77.5 | 92.5 | 95.9 | 92.5 |

Family/genus coverage of production candidates (top1/top3): familia 95.5/99.5 (guia),
97.3/99.7 (campo), 97.3/99.7 (ext3), 97.9/99.8 (web), 98.1/99.8 (museo); genero 81.6/92.0,
92.4/97.1, 92.5/97.6, 92.3/97.9, 91.4/97.4.

Known defects/pending state:
- Ronda 13 ingestion stopped at class 3,600/4,093: 7,051 photos / 1,307 classes of
  neighbor-country iNat observations in `agente-datos/imagenes/externas_vecinos/`.
  `scripts/ronda13_pipeline.py` VEC bug fixed and ONNX embedding running in background
  (cache `modelos/tiles_embeds_vecraw.npy` saved every 200; resume-safe by route).
- Index exact-image duplicate audit (`scripts/auditar_duplicados.py`, v16, 42,280 refs):
  2,019 duplicate md5 groups (4,219 rows); under current species-level canonicalization
  1,317 groups (2,725 rows) are same-species and 702 groups (1,494 rows) conflict between
  distinct species names. Conflicting groups are mostly GBIF/iNat records fetched under two
  taxon names (e.g. `Anastrus neaeris narva` vs `Anastrus obscurus`, same `fuente_id`) and
  guide genera not mapped by `fotoguia_indice.csv` (`Abaeis albula` vs `Eurema albula`).
  No index mutation applied: exact-label truth cannot be resolved from the corpus alone.
- Production photo route requested k=3 raw neighbors -> candidates could be <3 unique (T1).
  Fixed in T3a (k=20 -> up to 3 unique canonical); subspecies collapse fixed in T3b.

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
Update 2026-12-23 (user): explicitly authorized everything needed to reach the 90-95%
full-flow target, including new regional sources, a nomenclature curator pass and/or an
independent labelled confirmation set. New external evidence must be recorded under
`agente-datos/` with provenance (S6) and never fabricated or silently merged; 90-95%
still cannot be claimed as user-confirmed without real labelled confirmations.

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
- [x] **T2 — Complete ronda 13 (neighbor-country field refs)** — route: inline edit (1-3
  lines) + background ingest/embed jobs with <=3 threads. Fix `VEC` bug in
  `scripts/ronda13_pipeline.py`; resume `ingestar_vecinos.py`; embed all vecinos photos with
  BioCLIP2 ONNX into `tiles_embeds_vecraw.npy` + `vec_rutas.json`; run autoconsistency
  filter + dedup + ext6 fusion; measure with T1; deploy only if honest non-regression and
  improved candidate coverage, else restore v16. Checks: cache/routes/order asserts, benchmark
  before/after, production tests + banco F.
  Result (2026-12-20): 7,051/7,051 embedded (cache + vec_rutas), filter 6,624 saved / 427
  discarded, fuse 6,624 ext6 → 48,904 refs / 4,093 taxa / 3,366 canonical species. Bugs
  fixed: `ecdeff9` manifest-only routes + zero-row resume + drop vectors; `2363608` restore
  ext5_ branch (its 9,446 rows had fallen into sequential bio). Integrity: ext6 rows match
  cache (0 mismatch); 42,280 non-ext6 rows byte-identical to backup v16. Benchmarks
  v16→v17 (canon top1/3): guia 55.4/75.9→55.5/76.2; campo 77.9/91.7→78.1/91.9; ext3
  77.4/91.7→77.8/91.6; web 76.6/92.8→76.4/92.9; museo 77.5/92.5→77.1/92.5; vecinos new
  72.6/89.4; same-5 pooled 71.3/87.6→71.3/87.7; 6-benchmark pooled 71.5/87.9. Deployed v17
  (backup v16 kept); declared raw top-1 60.2% unchanged (48,904 LOO; 60.1-60.2% tie-sensitive
  float32/float64, 1,893 rows with <1e-7 ties). Tests 13/13 + 9/9;
  banco F re-run real against server: 9/13.
- [x] **T3a — Candidate retrieval k=20 -> up to 3 unique canonical species** — route: inline
  (one production file + tests). Applied in `agente/nucleo.py` (`K_RECUPERACION_FOTO=20`,
  `MAX_CANDIDATOS_FOTO=3`) and covered by `test_foto_dedup` + `test_foto_tres_candidatos`.
  Observed after production tests 13/13 and clave 9/9 green. Full-flow re-measure pending
  T2/T3b.
- [x] **T3b — Index label hygiene (cross-class duplicates + synonym canonicalization)** —
  route: delegated audit evidence (new script + measurement; no index mutation). Species
  canonicalization (trinomial -> binomial) done in `eb57b52`; exact-duplicate audit
  (`scripts/auditar_duplicados.py`) => 1,317 same-species groups (2,725 rows) + 702
  conflicting groups (1,494 rows). Cleanup NOT applied: conflicting exact images come from
  contradictory source labels (GBIF/iNat duplicated records or unmapped guide genera), and
  S6 corpus cannot decide truth. Revisit only with an authoritative source.
- [x] **T4 — Combined full-flow confirmation measurement + closeout** — route: delegated
  evidence map + inline measurement script (new file) + docs. Baseline on v16 measured with
  `scripts/eval_flujo_confirmacion.py`: LOO candidate ceiling (ideal confirmation) top-3 =
  75.9 (guia), 91.6/91.7/92.7/92.5 (campo/ext3/web/museo), pooled 87.6, field-like pooled
  92.1; no independent user-confirmation set exists, confirmation evidence sparse (host
  plant 0.3%, regional rows 18.2%, characters 8.2% of 2,285 true classes); banco F 9/13
  executable; historical JSONL re-scored 62.9/71.3 (sin Commons 72.6/81.9). Conclusion:
  90-95% NOT claimable as user-confirmed accuracy. `metrica.json` + README + `odd/notas-foto.md`
  updated. Final re-measure + closeout after ronda 13 (2026-12-20, v17): top-3 ceiling
  76.2 guia, 91.9/91.6/92.9/92.5 campo/ext3/web/museo, 89.4 vecinos; pooled 87.9 (47,168),
  field-like 91.6 (35,836); confirmation set still absent, evidence coverage unchanged;
  banco F re-run real 9/13; declared top-1 60.2%. 90-95% remains a candidate ceiling, not
  user-confirmed accuracy. `metrica.json`, README, notas and this doc closed.
- [x] **T5 — Retrieval-side improvement sweep on v17 embeddings** — route: inline
  experiment script + measurement; production write delegated to a bounded writer (failed
  on provider free usage limit before completion), finished inline with explicit user
  continuation ("sigue"). Write `scripts/eval_mejoras_recuperacion.py`
  measuring under the exact v17 canonical protocol (LOO, `_nombre_checklist` + species
  binomial, unique canon top-1/3/5, production k=20 cap-3) cheap embedding/ranking
  transforms on the frozen index: mean-centering, top-PC removal (1, 3), regularized PCA
  whitening (eps 0.1, 1.0), PCA-256 reduction, CSLS hubness correction (k=5,10), alpha-query
  expansion (k=3,5,10; query-included and pure), database-side augmentation (k=3,5) and
  similarity-weighted species voting (top-20/50, temperatures). Output per-benchmark +
  pooled canon top-1/3/5 (6-bench and same-5) vs the raw v17 baseline; raw baseline must
  reproduce `modelos/eval_flujo_completo.json` within float32 tie tolerance. Deploy a
  variant only if pooled top-3 (and field-like) gains materially without honest
  per-benchmark regressions; otherwise record the closed evidence. Checks: protocol
  reproducibility vs committed evaluator; shape/finite asserts; job runs <=3 threads + nice.
  Result (2026-12-20 sweep / 2026-12-21 deploy): sweep run on 48,904x768 index, baseline
  reproduced exact (`max_abs_diff=0.0`), 17 transforms + raw. Negative: centering/top-PC/
  whitening/PCA-256/QE/DBA lose 0.1-4.8 pooled top-3; CSLS k10 +0.3 pooled but web top-3
  -0.4 (k5 min bench -0.7). Deployed `vote_m50_T0.01`: weighted species vote
  exp((s-s0)/0.01) over raw top-50, canonical species, max 3 shown. Pooled6 72.1/88.3/92.5
  (raw 71.5/88.0/92.2), same5 top-3 88.1, deltas +0.3 top-3 / +0.4 same5 / +0.6 top-1,
  min bench top-3 +0.2, all 6 benchmarks up top-1 and top-3 (guia 56.6/76.7, campo
  78.2/92.1, ext3 78.0/92.0, web 77.6/93.2, museo 77.9/92.8, vecinos 72.8/89.7). Fresh
  evaluators match sweep exactly; field-like 77.0/92.0 (35,836); declared raw top-1
  unchanged 60.2%; 90-95% still NOT user-confirmed (candidate ceiling only; guia/vecinos
  below target and next lever is data/domain, not ranking transforms).

- [x] **T6 — Ronda 14: unlock low-coverage neighbor refs (ingest fix + prioritized batch)** —
  route: inline (script fix + bounded real ingest; subagent unavailable: provider free
  usage limit). Evidence from L12/probe (2026-12-21): `ingestar_vecinos.py` flat tail was
  ambiguous; iNat returns valid licensed new observations for tail classes (e.g. `Siseme
  neurodes`: 40 results / 29 licensed-new across probed countries), while trinomial /
  subspecies labels return 0 when queried raw but abundant species-level results when
  queried by checklist species binomial (`Adelpha irmina tumida` raw 0 vs `Adelpha irmina`
  30 new in 3 countries; `Ancyluris mira furia` raw 0 vs `Ancyluris mira` 13; `Batesia
  hypochlora hypoxantha` raw 0 vs `Batesia hypochlora` 43). Fix `consultar()` to separate
  API errors from empty data (explicit `ErrorAPI`, retry+backoff on 429/5xx/timeouts,
  per-request throttle ~0.7 s, abort after 3 consecutive failed classes, counters/log);
  query by `nombre_busqueda(clase)` = checklist species binomial; add accepted `obs_id` to
  `vistas` to avoid cross-label duplicates. Add `--prioridad guia-pobres` (guide PNG-
  eligible labels with total production refs <=5: 690 labels / 1,852 queries; 312 are
  trinomials) and `--max-clases` for bounded batches. Harden `ronda13_pipeline.py` rerun
  (exclude self-match from dup check, keep already-fused ext6 rows, map all existing ext6
  files from cache) because v17 index now contains ext6 rows. Tests: new
  `tests/test_ronda14.py` (canonical query binomial + mocked 429 retry / ErrorAPI vs empty
  distinction) TDD RED->GREEN. Run prioritized ingest with nice (I/O bound), then
  `ronda13_pipeline.py` with <=3 threads + nice (embed/filter/fuse); re-run fresh
  `eval_flujo_completo.py` / `eval_flujo_confirmacion.py`; deploy only if non-regressive
  or clearly positive; update metrica/README/notas/task doc; record RDD assessment.
  Honesty: added refs are species-level iNat photos from neighbor countries stored in the
  original label folder; subspecies distinction is not claimed; 90-95% still not
  user-confirmed. Checks: test_ronda14, test_nucleo, test_clave; manifest consistency;
  per-benchmark deltas; rollback backup v17.
  **Result (2026-12-21): index NOT deployed, reverted to v17.** Ingest wrote 2,508 new
  licensed photos (+6 smoke) into 690 target classes (0 API errors, 1,923 empty-country
  responses); pipeline embedded 2,508 new in 2,015 s and kept 2,372 (8,996 total ext6 /
  51,276 refs). Exact same-protocol comparison on the 40,544 fixed-benchmark queries
  (guia/campo/ext3/web/museo): top-1 71.98→71.91 (-28 net), top-3 88.07→88.10 (+13 net).
  Per benchmark: guia 56.57/76.68→56.71/77.00 (top1 +16/-0, top3 +41/-4); campo
  78.17/92.08→78.17/92.14; ext3 78.00/92.00→77.98/91.79; web 77.56/93.20→77.29/93.12;
  museo 77.95/92.81→77.64/92.66. Targeted subset (690 labels): guia 41.0/60.7→41.6/62.6
  (n=1,852), campo 46.5/62.0→58.0/75.5 (n=200), museo 38.5/50.0→53.8/73.1 (n=26). New
  refs are consistent with their class production centroid (p10/p50/p90 = 0.805/0.869/
  0.921), so no label-noise evidence. Since the net effect is flat/slightly negative on
  top-1 and fails the "non-regressive or clearly positive" bar, tiles were restored to
  v17 (new 2,372 ext6 copies removed; 48,904 files align with backup_v17 labels;
  `tiles_embeds.npy`/`tiles_labels.json` match HEAD) and eval artifacts reverted. Kept:
  `scripts/ingestar_vecinos.py` fixes, `ronda13_pipeline.py` rerun hardening,
  `tests/test_ronda14.py` (7/7), downloaded photos + manifest rows 7,052-9,559 and
  vecinos/vec_raw caches in `agente-datos` (untracked), `modelos/backup_v17/`. Caveat:
  the manifest now includes ronda 14 rows, so re-running `ronda13_pipeline.py` re-fuses
  them unless trimmed or filtered; reproducing v17 requires `modelos/backup_v17/`.

- [x] **T7 — Mostrar hasta 5 candidatos (techo de flujo completo 90-95%)** —
  route: inline (constant + evaluator/test/doc updates; small mechanical change, no
  subagent). Rationale from T5/T6 evidence: production (`MAX_CANDIDATOS_FOTO=3`) yields
  candidate ceiling pooled 88.3% top-3 / field-like 92.0%, while the same vote ranking's
  top-5 reaches pooled 92.5% / field-like 95.4% (guia 83.4, campo 94.9, ext3 95.8, web
  96.0, museo 96.1, vecinos 94.3). Widening the displayed list to 5 does not change top-1
  or top-3 ordering (purely additive; lookalike gate already sees all voted species).
  Changes: `agente/nucleo.py` `MAX_CANDIDATOS_FOTO = 5` and comments; `scripts/
  eval_flujo_completo.py` agent_actual keeps explicit top-3 semantics plus `top5` and
  `max_candidatos=5`; `scripts/eval_mejoras_recuperacion.py` keeps historical cap-3
  explicit; `tests/test_nucleo.py` foto candidates test expects 5; `scripts/
  eval_flujo_confirmacion.py` reports top-5 ceiling too; README, metrica.json, notas and
  task doc updated. Honesty: top-5 is still candidate ceiling with ideal confirmation,
  NOT a measured user-confirmation rate; 90-95% remains unconfirmed by user. Checks:
  test_nucleo (13), test_clave (9), votofoto (6), fresh eval_flujo_completo /
  eval_flujo_confirmacion, banco F if index unchanged; RDD assessment; commit.
  Result: deployed cap 5; fresh LOO eval confirms top-1/top-3 unchanged and top-5
  94.3-96.1% on the five field-like benchmarks (guia 83.4; pooled 92.5, field-like 95.4).
  The real Banco F run exposed a pre-existing crash: `responder_foto` lookalike lookup
  indexed `grupos` with the first genus member in the vote list (e.g. `Caligo telamonius`,
  not in the CSV), raising KeyError and HTTP 500; fixed to pick the first registered group
  member (fallback `miembros[0]`), TDD test `lookalikegenero` added. Banco F re-run:
  9/13 pass, no crash (F-10 now responds genus Caligo, F-11 candidates). Tests: test_nucleo
  13/13, test_clave 9/9, votofoto 6/6, idea/focalizados verdes, test_ronda14 OK. RDD:
  `high`/`unassessable` (OpenCode not eligible), no disable.

- [x] **T8 — Medir confirmación real (región/planta) y endurecer detección de región** —
  route: inline (new confirmation-simulation evaluator + small `regiones.py` bugfix +
  test; bounded scope, no research needed beyond evidence already mapped). Rationale:
  T7 measured the candidate ceiling (top-5 pooled 92.5% / field-like 95.4%) with ideal
  confirmation, but there is no measured confirmation step. Existing corpus confirmation
  evidence is sparse (`eval_flujo_confirmacion.json`: host plant 0.3%, regional row 18.2%,
  regional characters 8.2% of 2,285 true classes). `region_de_texto` also matches aliases
  as substrings ("calidad" -> Valle del Cauca, "procesar" -> Cesar, "bugambilia" -> Valle),
  which can misfire confirmation. Changes: new `scripts/eval_confirmacion_flujo.py`
  (LOO simulation using production weighted vote + Regional/hospederas evidence: coverage
  and top-1 of production-style combined answer over 50 voted species intersected with
  evidence, a conservative top-5-filtered variant with fallback to photo top-1, plant
  hint similarly; pooled and field-like; honest upper-bound caveat); fix `agente/regiones.py`
  word-boundary alias matching; `tests/test_confirmacion.py`; refresh
  `eval_flujo_completo.json` protocol string (still said max 3); README, metrica.json,
  notas, task doc. Checks: test_confirmacion, test_nucleo (13), test_clave (9),
  eval_confirmacion_flujo, eval_flujo_completo, RDD assessment, commit. Honesty: no
  independent labelled user-confirmation set; simulated hint is corpus-derived for the
  true species and measures a corpus confirmation upper bound, not confirmed accuracy.
  Result: `region_de_texto` now matches aliases as whole words; TDD `tests/test_confirmacion.py`
  13/13 (RED 10/13: "calidad", "procesar", "bugambilia" falsely resolved; GREEN after fix);
  `test_clave` 9/9 unaffected. `scripts/eval_confirmacion_flujo.py` (27 s, 3 threads, v17
  LOO 47,168 queries): photo top-1/top-5 pooled 72.1/92.5, field-like 77.0/95.4 (same as
  T7). Regional evidence covers 11,794 pooled queries (25.0%; field-like 25.7%) with
  18,495 hint trials. On covered queries: ideal top-5 ceiling 95.9% (field-like 97.1%)
  vs photo top-1 79.7% (82.7%); simulated regional confirmation reaches 93.9% of trials
  with the production rule (top-5-only 92.7%; field-like 94.9/94.2), retains the true
  species in 99.3% of trials (top-5: 96.5%), average 2.52 retained species per trial.
  Host-plant evidence covers only 0.6% of queries (284; field-like 225), too sparse to
  matter (conditional top-1 100% with 1.0 retained species). Honest caveat: the hint is
  derived from corpus evidence for the true species (optimistic upper bound for a correct
  user hint), 75% of queries have no regional evidence, and there is no independent
  labelled user-confirmation set; 90-95% remains NOT user-confirmed. Fresh
  `eval_flujo_completo.py` rerun reproduced T7 numbers with the refreshed protocol string
  (now reads K/T/MAX constants).

- [x] **T9 — Expand regional evidence coverage from national guides** — route: bounded
  writer (delegated; fallback inline only if subagent runtime unavailable). Rationale: T8
  measured only 25.0% pooled query coverage from regional evidence (18,495 hint trials;
  93.9% simulated confirmation on covered) while photo top-5 ceiling is 92.5% pooled /
  95.4% field-like; regional evidence is the binding coverage gap. The corpus has three
  national guides with per-photo `CO-<loccode>, [alt] [month]` info and locality-code →
  department tables (`fotoguia_2024.txt`, `guia_hesp.txt`, `guia_lyca.txt`). Changes:
  extend `agente-datos/scripts/parse_regionales.py` with structural extraction (per-guide
  locality tables, multi-page headers, Unicode codes, x-position name attribution,
  checklist + confirmed `equivalencias_nomenclatura.csv` mapping, exclude placeholder
  `ND` and ambiguous codes such as `Rmo`, preserve legacy 1,472 rows), regenerate
  `agente-datos/data/caracteres_regionales.csv` (commit in agente-datos), expand
  `agente/regiones.py` ALIAS for departments actually present, add TDD
  `tests/test_regionales.py`. Checks: RED→GREEN tests, data integrity (only checklist
  taxa/known departments; no `ND`; source file/page evidence), photo-only benchmark
  unchanged, fresh `eval_confirmacion_flujo.py` under the same T8 protocol, honest
  coverage/precision tradeoff; revert the data change if corrupt or net evidence
  regresses. Honesty unchanged: corpus-derived hint is an optimistic upper bound, there
  is no independent labelled confirmation set, and 90-95% is NOT user-confirmed.
  Result: route inline (subagent runtime returned free usage limit; changes bounded and
  fully covered by TDD). `scripts/parse_regionales.py` now has `leer_info`/`codigos_usados`,
  `parsear_tabla_1col`/`parsear_tabla_2col` (country-header limit, repeated `Colombia CO`
  headers, continuation lines, case-sensitive codes `SNc`≠`SnC`, `Rmo` excluded in both
  fotoguia and hesp as Antioquia/Putumayo conflict), `cargar_checklist`/
  `cargar_equivalencias`, `extraer_guias` (name attribution within 6 lines and `|dx|<=6`,
  only checklist taxa via confirmed equivalences) and `construir_filas_guias` (new pairs
  only; one row per species+department with sources/files/pages). CSV grows 1,472 →
  3,847 rows (+2,375 pairs, 1,624 species, 22 departments; 1,472 legacy rows identical,
  verified prefix). 6,747 extracted records (fotoguia 4,786/5,091 info; hesp 1,500/1,677;
  lyca 461/499). `agente/regiones.py` adds 16 department aliases (word boundaries kept).
  `tests/test_regionales.py` 76/76 (legacy integrity, aliases, synthetic parser fixtures,
  checklist membership, unique pairs, seasons/altitudes/pages/source evidence); heavy
  regressions test_confirmacion 13/13, test_nucleo 13/13, test_clave 9/9, test_ronda14 OK.
  Fresh `eval_confirmacion_flujo.py` (28.7 s, 3 threads, v17 LOO 47,168): photo pooled
  72.1/92.5 and field-like 77.0/95.4 unchanged; regional coverage 66.8% pooled (31,485
  queries; 67,135 hint trials; field-like 66.3%/50,547) vs 25.0% in T8; on covered
  queries photo top-1 75.5%; ideal top-5 ceiling 94.0%; simulated regional confirmation
  89.8% of trials (top-5-only 88.8%; field-like 92.2/91.5), true species retained 98.9%
  (top-5 95.1%), 3.69 species/trial; host plant 0.6%. Historical bank evidence (2,285
  classes) refreshed: regional row 18.2%→56.1% (1,281), regional characters
  8.2%→47.3% (1,081), regional taxa in corpus 488→1,743; `eval_flujo_confirmacion.json/.log`
  updated. Conditional rate fell vs T8 (93.9→89.8) because coverage added harder queries,
  while confirmed trials rose ≈17,366→≈60,287. Honest limits unchanged: hint derived
  from corpus for true species (optimistic upper bound), 33.2% of queries still uncovered,
  no independent labelled confirmation set, 90-95% NOT user-confirmed. Agente-datos
  commit `e043b97`; docs updated (README, metrica.json, notas-foto).

- [x] **T11 — Ampliar cobertura regional con ocurrencias GBIF Colombia** — route:
  bounded data fetch/background (new source under `agente-datos`) + inline parser/loader
  changes covered by TDD. Rationale: T9 leaves 33.2% of pooled queries (15,683; 1,237
  checklist classes) without department evidence; user explicitly authorized new sources
  on 2026-12-23 to pursue the 90-95% full-flow target. Source: GBIF occurrence API
  (`species/match` strict EXACT species match; `occurrence/search` with
  `country=CO&facet=stateProvince&speciesKey=...`), saved verbatim under
  `agente-datos/raw/gbif_regional/` with query date and per-species keys. Build only
  known Colombian departments (reject unknown/foreign/empty, no guessing), write
  `agente-datos/data/regionales_gbif.csv` (taxon,region,registros,fuente,archivo), load
  both regional CSVs in `agente/regiones.py` (checklist filter preserved), expand
  `ALIAS` to every department present. TDD `tests/test_gbif_regional.py` first (RED),
  then implement/build. Checks: tests green + existing regressions
  (`test_regionales`, `test_confirmacion`, `test_nucleo`, `test_clave`); fresh
  `eval_confirmacion_flujo.py` under the same protocol; report per-query and per-trial
  confirmation honestly; keep S6 provenance and the "no user-confirmed 90-95%" caveat.
  If the new evidence fails an integrity check or does not improve honest coverage, keep
  it unshipped or document the negative result.

- [ ] **T12 — Banco de confirmaciones reales (usuario etiqueta)** — route: inline writer,
  TDD. Rationale: the T8/T9/T11 confirmation numbers are simulated upper bounds; only real
  human confirmations can establish the 90-95% full-flow rate (user choice 2026-12-23).
  Deliverable: `scripts/banco_confirmaciones.py` samples seeded LOO cases (truth among the
  5 production candidates + one plausible user hint), presents image + hint + numbered
  candidates without the truth, stores answers append-only in
  `modelos/confirmaciones/respuestas.jsonl`, and reports the measured human rate next to
  the production rule on the same cases. TDD `tests/test_banco_confirmaciones.py`
  (presentation never leaks the truth, closed answer domain, durable resume, report
  arithmetic, seeded sampling). Checks: test green; `reporte.json` regenerated from real
  answers. Status: harness + 40-case bank delivered (seed 42); the measured rate is
  PENDING user answers - never fill answers on the user's behalf.

- [x] **T13 - Auditoria de fuga por duplicados exactos en el banco LOO** - route: inline
  experiment, new read-only script. Rationale: the LOO protocol excludes only the query
  row, so an exact copy of the query at another path could inflate top-1. `scripts/auditar_fuga_duplicados.py`
  recomputes the production vote under both protocols (exclude by index vs exclude every
  same-md5 row) and asserts the baseline reproduces the published numbers (72.1/88.3/92.5).
  Observed on v17: 2,394 md5 groups / 5,009 rows; pooled top-1 72.1 -> 72.3, top-3
  88.3 -> 88.1, top-5 92.5 -> 92.4 (per benchmark mixed sign, max +-2.4). NEGATIVE result:
  no material leakage; the published numbers are not inflated and index dedupe is not a
  top-1 lever.

- [x] **T14 - Analisis de errores de top-1 y palancas de higiene** - route: inline experiments,
  read-only scripts. `scripts/analizar_errores_top1.py` over the v17 LOO benchmark (47,168):
  27.9% fallos de top-1; 73.2% de ellos tienen la verdad dentro del top-5 (rango mediano 2),
  56.7% son confusiones RECIPROCAS (A->B y B->A por igual: el corpus no separa esos pares),
  64.9% mismo genero y 83.5% misma familia. Techo de un reordenador perfecto del top-5:
  92.5%, pero la simetria de las confusiones significa que un reranker basado en la misma
  similitud no puede desempatarlas: solo explotaria priores de frecuencia (sobreajuste).
  Palancas de higiene medidas y descartadas: (a) duplicados exactos (T13): +0.2/-0.2/-0.1;
  (b) mapeo por `genero_anterior` del checklist + mismo epiteto (17 pares unicos, 56
  etiquetas): pooled identico 72.1/88.3/92.5. Conclusion: top-1 90-95 con una sola foto NO
  es alcanzable con este modelo+corpus en este PC; lo honestamente alcanzable es top-5
  92.5/95.4, genero ~91.5 y familia ~98, mas el flujo con confirmacion.

- [x] **T15 - Ronda 15: ingesta dirigida a especies confundidas + fusion medida** - route:
  background ingestion + background fusion pipeline (reused ronda 14 pipeline) + fresh LOO
  evaluation. Targets: 183 species that lose asymmetrically in the top-1 error analysis
  with <=12 index refs (`modelos/especies_ronda15.txt`); `ingestar_vecinos.py --lista`
  (TDD `clases_lista` in test_ronda14) downloaded 691 new iNat photos in ~25 min with 0 API
  errors. Fusion: 691 accepted, index 48,904 -> 51,890 refs / 4,171 taxa. Fresh LOO
  (`.venv/bin/python scripts/eval_flujo_completo.py`): pooled 72.3/88.5/92.6 vs 72.1/88.3/92.5,
  but the query set grew (vecinos 6,624 -> 9,610); on the five unchanged benchmarks the
  weighted top-1 delta is ~-0.04 (noise, mixed sign). NEGATIVE: no evidence of gain, so the
  index was reverted to v17 (md5 verified against backup_v17) per the no-regression rule;
  the 691 photos and manifest rows stay in agente-datos for future use.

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
- L7 (T3b species collapse + audit): production collapses `_nombre_checklist` output to
  species binomial (first two tokens) before dedup; commit `eb57b52` adds focused test and
  species-level evaluator table (guia 55.4/75.9/82.5, campo 77.9/91.7/94.7, ext3
  77.4/91.7/95.4, web 76.6/92.8/95.9, museo 77.5/92.5/95.9 top1/3/5; every benchmark rises
  over 3,925-label canon). Independent verification PASS (13/13, 9/9, focused tests;
  fresh evaluator matches JSON modulo elapsed; only minor protocol string fixed in script,
  JSON rerun pending). Regenerated audit under species rule: 2,019 dup groups (4,219
  rows) = 1,317 same-species groups (2,725 rows) + 702 conflicts (1,494 rows); no index
  mutation (exact label truth not derivable from corpus). T2 defect found/fixed in
  `ingestar_vecinos.py`: files <=10 KB were left on disk without manifest row (2 files:
  `Charidia lucaria/v_5.jpg`, `Euselasia extensa/v_3.jpg`); excluded before fuse.
- L8 (T4 evidence map): no independent user-labelled confirmation set exists; banco F
  has 14 cases / 13 executable (9 pass, 3 limitation, 1 partial); `prueba_campo_resultados.jsonl`
  has 9,620 old-query rows but images are absent; host-plant evidence covers 7/2,285 true
  classes, regional rows 415/2,285 (18.2%), regional characters 187/2,285 (8.2%). 90-95%
  cannot be claimed as user-confirmed accuracy; report candidate ceiling and evidence gap.
- L9 (T4 baseline + docs): `scripts/eval_flujo_confirmacion.py` ran; `modelos/eval_flujo_completo.json`
  refreshed with corrected protocol string; `modelos/eval_flujo_confirmacion.json/.log`
  written; README updated to v16 (42,280 refs, 3,366 canonical species, candidate table,
  honest full-flow section, 22 checks); `modelos/metrica.json` production v16 + `flujo_completo`
  block; `odd/notas-foto.md` section added.
- L10 (T2 resume after server restart): job was cancelled at 3.200/7.053 embedded (cache
  had 7.053 rows, 3.200 nonzero). Resuming exposed two pipeline bugs: `cargar_g3` treated
  zero cache rows as valid (would have fused zero vectors) and route scan globbed the 2
  unlisted tiny files. Fixed: routes come only from `manifiesto_vecinos.csv` (7.051, asserts
  file exists, no duplicates), zero/non-finite cache rows count as pending, and any route
  still without vector after embedding is excluded. Restarted job: 3.851 pending at ~0,8
  img/s (~80 min).
- L11 (T2 complete, v17 deployed + T4 closeout 2026-12-20): embedding completed
  7,051/7,051 (3,851 new, 3,235 s at ~1.2 img/s); filter 6,624 saved / 427 discarded. First
  fusion crashed: the `ext5_` branch had been renamed to `ext6_`, so its 9,446 rows fell
  into sequential `bio` consumption and exhausted the 22,125-row array (IndexError). Fixed
  in `2363608` (ext5_ from g3 cache, ext6_ from vecinos cache) and rebuilt: 48,904 refs /
  4,093 labels / 3,366 canonical species; 6,624 ext6 rows match cache; the 42,280 non-ext6
  rows are byte-identical to backup v16. Evaluators (canon top1/3/5): guia 55.5/76.2/82.7,
  campo 78.1/91.9/94.9, ext3 77.8/91.6/95.3, web 76.4/92.9/95.9, museo 77.1/92.5/95.8,
  vecinos 72.6/89.4/94.1; same-5 pooled 71.3/87.7/91.9 (top3 +0.1); 6-benchmark pooled
  71.5/87.9/92.2; field-like 76.5/91.6. Small per-benchmark top1 dips (museo -0.4, web
  -0.2) disclosed; aggregate non-regressive and new domain covered → deployed v17 (backup
  v16 retained). Global raw LOO top1 60.2% (29,450/48,904), top5 84.3%, median correct sim
  0.953. metrica.json v17 (also corrected v16 composition 12,954→12,132 png), README,
  notas and this doc updated; tests 13/13 + 9/9; banco F re-run real against server 9/13.
- L12 (vecinos ingest resume decision, 2026-12-20): NOT resumed in this cycle. Evidence:
  ingest stopped at class 3,600/4,093 with downloads flat at 7,051 since class 2,800
  (`modelos/vecinos13.log`: 2800..3600 all "7051"); 1,064 of 4,093 classes reach 6 valid
  photos, 3,029 have <6. Caveat: `consultar()` swallows API errors and returns [], so the
  flat tail could hide transient failures. If a ronda 14 revisits it, first distinguish
  no-data from API errors, then re-embed new rows (cache resumes by route), re-filter and
  re-fuse; current deployed v17 remains valid for the 7,051 manifest photos fused.
- L13 (T5 complete, 2026-12-21): `scripts/eval_mejoras_recuperacion.py` sweep finished
  (458.9 s, 3 threads + nice; 17 transforms + raw; baseline exact max_abs_diff=0.0) and
  evidence committed (`modelos/eval_mejoras_recuperacion.json/.log`). Decision: deploy
  `vote_m50_T0.01` (weighted species vote exp((s-s0)/0.01) over raw top-50, canonical
  species, max 3) because it improved every benchmark non-regressively, though gains are
  modest (+0.3 pooled top-3, +0.4 same-5, +0.6 top-1). Production changes: `nucleo.py`
  `K_RECUPERACION_FOTO=50`, `TEMPERATURA_VOTO_FOTO=0.01`, shared `especies_por_voto`;
  `eval_flujo_completo.py` agent_actual uses the same helper (fresh numbers match sweep
  exactly: guia 56.6/76.7, campo 78.2/92.1, ext3 78.0/92.0, web 77.6/93.2, museo
  77.9/92.8, vecinos 72.8/89.7; pooled 72.1/88.3, field-like 77.0/92.0); levels updated
  (familia 95.8-98.2 top1, genero 82.4-93.1 top1); `eval_flujo_confirmacion.json/.log`
  refreshed; `eval_mejoras_recuperacion.py` keeps its historical k=20 actual baseline and
  cross-checks only canon_distinct after deployment. Tests: `votofoto` 6/6, test_nucleo
  13/13, test_clave 9/9, focalizados de foto verdes. Docs: metrica.json, README, notas-foto
  updated. Remaining gap: candidate ceiling 92.0-93.2 field benches but guia 76.7,
  vecinos 89.7, pooled 88.3; confirmation set still absent; next lever ronda 14 data
  coverage (guide classes with <=5 refs = 1,296 queries) and/or user-labelled confirmation
  set.
- L14 (T5 commit + RDD assessment, 2026-12-21): T5 deployed in commit `7485515`
  (`feat(foto): rank candidates by weighted species vote over k=50 neighbors (T5)`),
  staging only the 14 intended paths; `modelos/backup_v16/`, `ronda13_run.log`,
  `vec_rutas.json`, `vecinos13.log` kept untracked. Banco F re-run real against the
  server after T5: 9/13 pass (F-01,02,04,05,06,07,08,14,15; 3 limitacion F-09/10/11,
  1 parcial F-13, 1 no ejecutable F-12) — unchanged behavior. Final tests: test_nucleo
  13/13, test_clave 9/9, votofoto 6/6, fotodedup/fototres/lookalikecola/fotosubespecie/
  nomariposa/fotosinonimos/integracion/equiv green; `refina` 1/3 is a pre-existing
  text-handler failure unrelated to T5 (unchanged code paths). RDD mode `on` (global);
  `gentle-ai review assess --agent opencode --base-ref de67d78 --committed-only --json`
  returns `risk=high` / `unassessable` (OpenCode runtime not eligible for immutable
  receipt review); RDD left enabled, no disable. Independent 4R verification via
  subagent unavailable (free usage limit), so verification is parent-run tests +
  evaluator cross-check against the sweep (exact match).
- L15 (T6 complete, 2026-12-21): ronda 14 ingest fix + prioritized batch committed in
  `2439105` (`fix(vecinos): query checklist binomial with API retry/priority batch; ronda 14
  evaluated, v17 kept`), including scripts, tests, task doc and notas. Real batch: 690
  target classes, 2,508 new licensed photos (+6 smoke), 0 API errors; pipeline embedded
  2,508 in 2,015 s at ~1.24 img/s, filter kept 2,372 (8,996 total ext6), temporary index
  51,276 refs. Exact fixed-benchmark comparison (40,544 queries): old 71.98/88.07 vs
  71.91/88.10 top1/top3 (top1 net -28, top3 net +13); guia 56.57/76.68 -> 56.71/77.00;
  targeted 690 labels improved on field photos (campo 46.5/62.0 -> 58.0/75.5 n=200;
  museo 38.5/50.0 -> 53.8/73.1 n=26; guia 41.0/60.7 -> 41.6/62.6 n=1,852). New refs match
  class production centroids (p10/p50/p90 = 0.805/0.869/0.921). Decision: not non-regressive
  overall, so index reverted to v17 (backup_v17; 2,372 new ext6 copies removed; 48,904
  tiles aligned with backup labels; tests/test_ronda14 7/7, test_nucleo 13/13, test_clave
  9/9). RDD mode remains `on`; `gentle-ai review assess --agent opencode --base-ref 619bace
  --committed-only --json` returns `risk=high` / `unassessable` (OpenCode runtime not
  eligible for immutable receipt review); no disable. Ronda 14 data/caches retained in
  `agente-datos` (ignored); manifest rows 7,052-9,559 must be trimmed or filtered before
  any rerun of `ronda13_pipeline.py` if v17 reproduction is wanted. 90-95% still NOT
  user-confirmed; candidate ceiling remains v17 (pooled 88.3 top-3, field-like 92.0).
- L16 (T7 complete, 2026-12-21): cap 3 -> 5 deployed in commit `9b43a7e`
  (`feat(foto): show up to 5 candidates and fix lookalike genus lookup (T7)`).
  Fresh v17 LOO eval (48,904 refs): top-1/top-3 unchanged (additive); top-5 per benchmark
  guia 83.4 / campo 94.9 / ext3 95.8 / web 96.0 / museo 96.1 / vecinos 94.3; pooled 47,168
  top-1/3/5 = 72.1/88.3/92.5; field-like 35,836 = 77.0/92.0/95.4. Banco F real against the
  server exposed a pre-existing KeyError in the lookalike lookup (unregistered genus member
  ranked first, e.g. `Caligo telamonius`) -> HTTP 500; fixed to use the first registered
  group member, test `lookalikegenero` added TDD (RED KeyError -> GREEN), banco F re-run
  9/13 with no crash (F-10 now responds genus Caligo; F-11 candidates). Tests: test_nucleo
  13/13, test_clave 9/9, votofoto 6/6, focalizados green, test_ronda14 OK. RDD mode stays
  `on`; `gentle-ai review assess --agent opencode --base-ref 4f3b9af --committed-only
  --json` returns `risk=high` / `unassessable` (OpenCode runtime not eligible for immutable
  receipt review; review_due=true); no disable. Honesty unchanged: top-5 is candidate
  ceiling with ideal confirmation, not a user-confirmed rate; 90-95% still NOT
  user-confirmed (no independent labelled confirmation set).
- L17 (T8 complete, 2026-12-21): regional-hint detection hardened and confirmation simulated.
  `agente/regiones.py` `region_de_texto` now matches aliases with word boundaries (fixes
  "calidad"->Cali, "procesar"->Cesar, "bugambilia"->Buga false positives); TDD
  `tests/test_confirmacion.py` 13/13 (RED 10/13 -> GREEN). New
  `scripts/eval_confirmacion_flujo.py` (27 s, 3 threads, v17 LOO 47,168) simulates the
  confirmation step with corpus-derived hints: photo pooled top-1/top-5 72.1/92.5
  (field-like 77.0/95.4); regional evidence covers 25.0% of queries (18,495 hint trials);
  on covered queries photo top-1 79.7% vs ideal top-5 ceiling 95.9%, simulated regional
  confirmation (production intersection rule) 93.9% of trials (top-5-only 92.7%;
  field-like 94.9/94.2), true species retained 99.3%; host-plant evidence covers 0.6%.
  Honest limits: hints are derived from corpus evidence for the true species (upper bound,
  not a measured confirmation rate); 75% of queries lack regional evidence; no independent
  labelled confirmation set, so 90-95% is still NOT user-confirmed. Fresh
  `eval_flujo_completo.py` rerun matched T7 numbers and refreshed its protocol string.
  Tests: test_confirmacion 13/13, test_nucleo 13/13, test_clave 9/9, test_ronda14 OK. RDD
  mode stays `on`; `gentle-ai review assess --agent opencode --base-ref a7eb367
  --committed-only --json` returns `risk=high` / `unassessable` (OpenCode runtime not
  eligible for immutable receipt review; review_due=true); no disable. Deployed in commit
  `71daa8a` (`feat(confirmacion): simulate corpus regional/plant confirmation and fix
  word-boundary region hints (T8)`).
- L18 (T9 complete, 2026-12-22): regional evidence expanded from the three national guides.
  `agente-datos` commit `e043b97` (`Datos: evidencia regional por departamento desde guias
  nacionales (T9)`) updates `scripts/parse_regionales.py` and regenerates
  `data/caracteres_regionales.csv` (1,472 → 3,847 rows: +2,375 new species-department pairs,
  1,624 species, 22 departments; legacy prefix byte-identical; 6,747 extracted records from
  fotoguia/hesp/lyca). Deployed in commit `0ee8f97` (`feat(regionales): extract department
  evidence from national guides and expand aliases (T9)`): 16 department aliases in
  `agente/regiones.py`, TDD `tests/test_regionales.py` 76/76, refreshed
  `eval_confirmacion_flujo.json/.log` and `eval_flujo_confirmacion.json/.log` (historical
  bank regional row 18.2%→56.1%, regional chars 8.2%→47.3%, corpus regional taxa 488→1,743),
  README, metrica.json, notas-foto and task doc. Fresh evaluator (28.7 s, 3 threads, v17 LOO
  47,168): photo pooled top-1/top-5 72.1/92.5 (field-like 77.0/95.4) unchanged; regional
  coverage 66.8% pooled queries (31,485; 67,135 hint trials; field-like 66.3%/50,547) vs
  25.0% in T8; on covered queries photo top-1 75.5%, ideal top-5 ceiling 94.0%, simulated
  confirmation 89.8% of trials (top-5-only 88.8%; field-like 92.2/91.5), true retained 98.9%
  (top-5 95.1%); host plant 0.6% unchanged. Conditional rate fell vs T8 (93.9→89.8) because
  coverage added harder queries while confirmed trials rose ≈17,366→≈60,287. Honesty
  unchanged: corpus-derived hint is an optimistic upper bound, 33.2% of queries remain
  uncovered, no independent labelled confirmation set, 90-95% is NOT user-confirmed. Tests:
  test_regionales 76/76, test_confirmacion 13/13, test_nucleo 13/13, test_clave 9/9,
  test_ronda14 OK. RDD mode stays `on`; `gentle-ai review assess --agent opencode --base-ref
  1c649c8 --committed-only --json` returns `risk=high` / `unassessable` (OpenCode runtime
  not eligible for immutable receipt review; review_due=true); no disable.
- L19 (T10 investigation closed, 2026-12-22): no corpus-confirmed equivalence or additional
  regional hint supports opening T10. (1) Nomenclature: of the 263 non-checklist guide
  classes / 2,301 uncovered queries, 190 classes / 1,752 queries have no same-epithet
  checklist species; 62 classes / 469 queries have a unique same-family epithet candidate
  (57/415 `samefam_epithet/uniq` + 5/54 `prev_genus_match+samefam_epithet/uniq`), plus
  5/27 ambiguous, 6/53 other-family. `equivalencias_nomenclatura.csv` has 265 confirmed
  usable pairs and 3 `sin_correspondencia_checklist`; `fotoguia_indice.csv` has 349
  `sin_match` and 11 `revisar_nomenclatura`. `notas/lectura-deriva.md` explicitly forbids
  mapping by name similarity and leaves pending cases to a curator; no corpus evidence
  confirms labels such as `Abaeis albula`, `Archonias sisamnus`, `Actinote ozomene`,
  `Caligo teucer` or `Argyrogrammana holosticta`. At most 83 classes / 832 queries have
  guide department evidence under unresolved printed names (5.3% of uncovered queries;
  ~1.8% of all 47,168), and only 469 queries even have a unique same-family epithet match,
  so a curator pass cannot close the gap. (2) Altitude/month: parsing CO-only records
  (including `CO-ND`) from the national guides yields alt keys 1,628, month keys 1,479,
  pairs 1,208; on the 15,683 regionally uncovered queries it covers alt 1,522 (9.7%),
  month 1,969 (12.6%), pair 1,019 (6.5%), union 2,384 (15.2%). Simulated confirmation on
  those harder queries is lower than T9 (month 84.6%, altitude ±100 m 80.4%, pair 86.0%),
  so adding those trials would raise regional coverage only 66.8%→~71.8% while lowering
  the global trial rate to ~89.3% (65,315/73,158 crude sum). All-country altitude/month
  numbers looked larger but include foreign records and are not a valid local hint.
  Decision: do not open T10; current corpus ceiling stands (candidate top-5 92.5% pooled /
  95.4% field-like; simulated regional confirmation 89.8% / 92.2%; coverage 66.8%; 33.2%
  without regional evidence). Further progress requires user authorization for a new
  regional source, a human-confirmed nomenclature pass, or an independent labelled
  confirmation set; RDD stays `on`, no push/PR/merge.
- L20 (T11 complete, 2026-12-23): GBIF Colombia occurrence evidence added. `agente-datos`
  `scripts/importar_gbif_regional.py` fetches all 3,642 checklist binomials
  (`species/match` strict EXACT species + same binomial, else rejected; `occurrence/search`
  `country=CO&facet=stateProvince` on `speciesKey`, keep-alive session, 429 backoff with
  Retry-After; resumable `raw/gbif_regional/especies.jsonl`, raw git-ignored) and builds
  `data/regionales_gbif.csv` (15,909 rows, 2,250 taxa, 33 departments; only recognized
  departments incl. documented GBIF spellings, unknown/foreign province names rejected -
  3 strict species with facets had no mapped department). Fetch: 3,642 consulted, 0 errors,
  2,809 strict matches, 2,253 with CO records. `agente/regiones.py` loads both regional
  CSVs through one `_registrar` (checklist filter preserved) and ALIAS covers all 33
  departments. TDD `tests/test_gbif_regional.py` 56/56 (strict match, department mapping,
  rejections, builder aggregation, real CSV invariants, loader); `test_regionales` 86/86,
  `test_confirmacion` 13/13, `test_nucleo` 13/13, `test_clave` 9/9, `test_ronda14` OK.
  `test_clave` regional assertion changed from a fixed pre-GBIF count (<400) to relative
  narrowing (<50% of the Nymphalidae total), since real GBIF records legitimately widen
  Boyacá to 422 of 1,122.
  Fresh evaluator (31.2 s, 3 threads, v17 LOO 47,168; T9 baseline re-run with the same
  script reproduced 66.8%/89.8%): regional coverage 66.8% -> 88.0% (41,500 queries;
  392,642 trials, 9.46/query vs 2.13), but the conditional confirmation rate FALLS:
  per trial 89.8% -> 84.7% (top-5-only 88.8 -> 84.3), per query macro 88.2% -> 82.7%
  (87.1 -> 82.1), avg retained species 3.69 -> 5.12. True species retained 99.0%. Photo
  top-1 unchanged (72.1/92.5 pooled). Field-like: coverage 89.5%, 86.7% per trial / 85.8%
  macro. A combined proxy (macro confirmation on covered + photo top-1 on uncovered) is
  flat: 80.6% (T9) vs 79.8% (T11), i.e. the gain on newly covered queries is offset by
  weaker hints on the already covered ones (a species present in many departments makes
  any single department hint less discriminative). Honest verdict: coverage and key
  filtering improve (S3b can now use every department; historical bank regional-row
  evidence 56.1% -> 84.0%, regional taxa 1,743 -> 2,663), but this does NOT move the
  full-flow target - GBIF is occurrence presence, not a confirmation signal, and its
  hint is partly derived from sources that overlap the photo corpus. 90-95% remains NOT
  user-confirmed; no independent labelled set exists. RDD stays `on`;
  `gentle-ai review assess --agent opencode` returns `high`/`unassessable`; no
  push/PR/merge.
