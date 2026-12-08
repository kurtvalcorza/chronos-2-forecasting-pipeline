# Philippine dengue capstone — implementation and evidence

Status: **Candidate**, revision `0.2.0-candidate` (see the review sections at the end). The
default path has passed fresh Colab T4 runs (2026-09-28 browser run of blob `a8a4348b`;
2026-10-03 Colab CLI run of blob `de007324`). The 2026-10-12 review fixes change the notebook and
need a new hosted run; hosted BYOD and learner observation remain pending. (2026-11-07: that run was recorded on 2026-10-12 for blob `714070a3`, below; 2026-12-08: the current blob `598fbe52` (branch `deps/transformers-5.20.2` at `49e8a1a`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 lock; autogluon 1.6.3, torch 2.10.0) passed its default path on a fresh Colab Tesla T4 on 2026-12-08 (Colab CLI `colab exec -f`, not a browser `Run all`): 9 code cells, 0 errors, 546.1 s, every stage `PASS`, the test MAEs and weather difference equal to the `714070a3` run, 73 other printed metric values differing by at most 1.17e-05; the `main` blob `3c7ec320` (after the lock upgrades `d77c52d` and `c1f7363`; no hosted run) and the `714070a3` run are history since the transformers 5.20.2 upgrade, REL14; see `release-verification.md`.) No GPU or pretrained
weights were used locally for any build.

## Approved interpretation

The maintainer approved an exploratory source-block benchmark on 2026-09-27 after the pinned
source's own README and validation script confirmed inconsistent calendar descriptions.
We retain the published `(YR, WN)` ordering and do not reconstruct actual dates or claim verified
weekly timing or case–weather alignment. The zero-reporting-delay default is a retrospective
assumption; the two-block sensitivity is illustrative. Final weather products and revised
counts do not establish historical publication availability. Pretraining overlap is unknown.

## Source audit

Zenodo release: https://zenodo.org/records/21978184 (v1.1.0), ODC-ODbL 1.0 with original source
terms and citation retained. Both author and UPRI-NOAH repositories distribute the same workbook;
they are not independent replication datasets. Download verifies the full archive and workbook
bytes/hashes before parsing. `tools/dengue_dataset_audit.json` contains the measured inventory,
dictionary mapping, year-level missingness/flags, ranges and source evidence.

The QC subset has 832 unique rows, 2010–2025, with complete selected case/rain/temperature fields.
Counts range 1–697. The output `DATA_LICENSE.md` preserves the full original publisher licence
and README. Source photos, health records and spatial archives are not needed by this capstone.

## Experiment and implementation choices

- Initial history 2010–2021; validation 2022–2023; test 2024–2025.
- Each evaluation partition has 26 origins and 104 origin/horizon pairs, with common source keys.
- Persistence, seasonal naïve, fixed Ridge, Chronos-2, Mitra case-only and Mitra plus weather.
- Mitra uses labelled in-context conditioning, not gradient fine-tuning. Each query creates a
  fresh support-only preprocessor; safe support arrays reconstruct the state at reload.
- Validation chooses a 52/104-block issuance window using case-only Mitra, ties favour 52.
  Both Mitra variants use the same window/rows; Chronos and Ridge retain fixed 104-block windows.
- A target is eligible for context only once mature at the current cutoff. The optional delay
  activity uses validation targets only and leaves the canonical experiment intact.
- Raw and nonnegative point forecasts are exported; no rounding before evaluation. Chronos raw
  model quantiles are explicitly uncalibrated. Paired bootstrap groups contiguous forecast origins.
- Fresh-process reload checks the final completed origin and unscored final inference.
  Receipt hashes bind source, dataset, policy and stage outputs; CSV verification checks all fields.

The implementation requires six complete years for optional BYOD, correcting the draft spec's
five-year minimum: two history years are needed before the four validation/test years with
52-block lags. It rejects extra columns and requires aggregate source-block/unit confirmation.
Default selected fields have no missing values; this version rejects missing BYOD fields rather
than silently imputing them. All compared systems therefore share the same complete cohort.

The capstone environment is isolated from the repository's runtime. Its fully hashed lock uses
AutoGluon 1.6.3 with Torch 2.10.0, transformers 5.20.2, huggingface-hub 1.32.0, NumPy 2.3.5 and
pandas 2.3.3. Snapshot manifests retain the existing immutable Chronos/Mitra revisions and
independently verified file digests.

## Verification boundary

The original offline repository suite passed before integration (344 tests). Local CPU validation
includes source parsing, feature/label availability, future-data poisoning, exact paired cohorts,
baseline math, bootstrap/interval math, download/cache tampering, synthetic stage integration,
safe artifacts and reload refusals. Synthetic model outputs are software fixtures, not performance
evidence. The model adapter also received a tiny random-weight upstream CPU interface check.

Final full offline run: **413 passed, 22 live integration tests deselected**. Ruff, all three
notebook generation checks and release-asset validation passed. The generated notebook contains
19 cells with empty execution outputs and passes nbformat and code parsing checks. All 69 new
tests passed; live integration tests were deliberately excluded because they require real weights.

Actual pinned-source preparation and all three simple validation baselines have run from the
notebook's embedded source. Equal-horizon validation MAE: persistence **16.9327**, seasonal naïve
**43.1731**, Ridge **75.1282**. These are retrospective source-block results; Ridge's poor result
is retained, not tuned away. Foundation-model scores and gains from weather remain unmeasured.

Keep the generated notebook output-free for distribution. For qualification preserve the executed
notebook, exact source revision, data/model manifests, experiment lock, predictions, metrics,
receipts, resource measurements, `verification.json` and `results.zip`. The 60-minute/20-GiB/12-GiB
resource targets remain unverified. Optional BYOD needs a hosted representative run too.

```text
python tools/build_dengue_capstone.py
python tools/build_dengue_capstone.py --check
python tools/validate_release_assets.py
pytest -m "not integration"
ruff check src tests tools
```

No commit, push or publication is included in this local build.

## Revision 0.2.0-candidate — Notebook Review Framework v1 findings (2026-09-28)

A review of PR #20 at `209d8f5` (notebook blob `66309b6a`) concluded **Needs revision** and
recommended requesting changes. It reported three major findings (DENGUE-01 to 03) and three
smaller ones (DENGUE-04 to 06). It also recorded that the availability, maturity, pairing,
interval, cohort and activity-isolation controls passed its checks. Those controls are unchanged.
The review and its probe ZIP are archived in
[`reviews/2026-09-28-dengue-capstone-review/`](reviews/2026-09-28-dengue-capstone-review/).

`tests/test_dengue_review_fixes.py` adds 30 tests. They execute the notebook's own table helper
and section cells, plus the embedded runtime, on synthetic series with model doubles. All 30 fail
on `209d8f5`.

| Finding | Correction in 0.2.0 | Acceptance check |
|---|---|---|
| **DENGUE-01** (major): tables showed the first nine columns and twelve rows, so the forecasts, clipping, quantiles and three systems were hidden | `table(name, columns, limit)` selects columns by name and refuses a missing column. The runtime writes learner views: `future_forecast_view.csv` (four target blocks by six systems), `largest_misses.csv` (reference, prediction, signed and absolute error), `delay_summary.csv` (paired zero-delay and two-block MAE with the change) and `delay_comparison.csv` (paired forecasts). Full CSVs keep every column | The section-6 cell shows the four-by-six view and all 24 forecasts, with no reference column. Each largest miss shows `error = prediction − reference`. The delay summary equals both metric files over 104 pairs per system |
| **DENGUE-02** (major): BYOD accepted fractional counts, a temperature of 500 and extra row values; a missing value gave a raw error; constant support failed only inside Mitra, after the models were loaded | `core.value_problem` is shared by the default and BYOD paths: nonnegative integer counts, nonnegative rain, and Celsius from −30 to 60. The BYOD parser names the file, line and column, and refuses wrong-width rows. `prepare` checks all 1,264 planned Mitra contexts (both partitions, both windows, delays 0 and 2, both systems, and the future origin) with the adapter's own `support_problem` rule. It stops before any model is staged and writes `context_preflight.json` | Six malformed-value cases are refused with line and column. Zero counts in a varying series pass. An all-zero series is refused (1,264 of 1,264 contexts) without loading a model. A locally constant stretch is named by origin, horizon, window and delay. The real pinned source checks 1,264 contexts and refuses none |
| **DENGUE-03** (major): reload needed the original `data.json` and `run_config.json`, which the ZIP lacks | A new `dengue_runtime.py --consume results.zip --workdir DIR --models CACHE` entry point extracts the bundle safely and verifies every member hash. It requires `source.json` and `model_manifest.json` to equal the trusted embedded copies, and it checks the lock and feature-schema hashes and a `bundle_identity`. That identity covers the provenance, plan, lock, recorded data digest and code, but no run path. It then reproduces the final test origin and the future forecasts. Section 7 runs it from a new directory holding only the embedded code. The artifact manifest discloses the aggregate support data it retains. Same-workspace `reload` is unchanged | After the original run directory is deleted, the bundle reproduces all 32 predictions. A changed lock, area, plan or data digest, an extra member, a different model manifest, and a changed support context (even with updated hashes) are each refused. The reviewer's ZIP reconstructs in a separate process (`consumer_verification_0.2.0.json`) |
| **DENGUE-04**: BYOD provenance had no area | New `BYOD_AREA` and `BYOD_SOURCE_CITATION` controls are required for BYOD. They go into `plan.json`, `dataset_audit.json`, figure titles and `run_summary.json`, with the units; they are never predictors. The default path records Quezon City | A missing or multi-line area is refused; the recorded values are checked |
| **DENGUE-05**: long carrier cell; no traced feature row; delay comparison split across two files | The carrier cell is collapsed (`cellView: form`, `source_hidden`) with a title and an explanation above it. `feature_example.csv` traces every weather-model feature of the first test origin to its source blocks, plus the latest mature label. Section 5 shows the paired delay view | Metadata check; each traced block is at or before the origin, and each value equals `feature_row` |
| **DENGUE-06**: the summary lacked limitations and runtime identity | `run_summary.json` carries the limitations (calendar, final data vintages, delay, pretraining overlap, evaluation span), area, source, units and environment. The environment covers Python, platform, device, precision, and NumPy, pandas, scikit-learn, torch, Chronos, Transformers, AutoGluon, safetensors and Matplotlib versions. Resource figures are labelled as targets, next to the measured stage seconds and peak GPU allocation | Field check on a complete synthetic run |

### Specification amendment A1 (applies from revision 0.2.0)

These choices were already documented above; they are now recorded as a versioned amendment to
the capstone specification:

1. **Scope:** an exploratory published-source-block benchmark (approved 2026-09-27). Performance
   claims about verified weekly timing, alignment or prospective availability are out of scope.
2. **BYOD minimum:** six complete 52-block years (the draft said five): two history years, then
   two validation and two test years.
3. **Complete cases only:** missing selected values are refused, never imputed or set to zero.
   The draft's median imputation is not implemented.
4. **Constant support:** when any planned Mitra context has a constant target or no varying
   feature, the whole experiment stops before model staging. The affected contexts are listed.
   No origin is dropped, no variance is invented, and no fallback is reported as a Mitra forecast.
5. **Units and area:** counts are nonnegative integers, rain is nonnegative mm per block and
   temperature is Celsius from −30 to 60, on both paths. BYOD names its area and source.

### Verification of revision 0.2.0 (not hosted execution evidence)

- **Repository checks:** `ruff check src tests tools`, both notebook generation checks and
  release-asset validation pass. `pytest -m "not integration"` gives 482 passed, 22 deselected:
  the earlier 453 plus the 29 new tests.
- **Reviewer's harness, re-run against the regenerated notebook's embedded source**
  (`revised_probe_results_0.2.0.json`). The only harness change adds the new BYOD area fields.
  - Probes 05 and 09 now stop at the corrected behaviour (constant BYOD refused during
    preparation; `table()` needs named columns).
  - Probe 06 records every malformed value refused with line and column.
  - The other probes complete as before, including the synthetic 624-row run and the 32-prediction
    same-workspace reload.
- **Bundle consumer:** `consume_fixture.py` ran in a separate process on the harness's synthetic
  ZIP, from a fresh code directory, with the original run directory moved away. It reproduced 32
  predictions with a maximum difference of 0.0 (`consumer_verification_0.2.0.json`). Its model
  adapters were review doubles.
- **Real source on CPU:** `prepare` and `baselines` ran on the SHA-verified Zenodo archive
  (`real_source_cpu_check_0.2.0.json`). The preflight checked 1,264 contexts and refused none. The
  validation MAE is unchanged: persistence 16.9327, seasonal naïve 43.1731, Ridge 75.1282.

Still required at this exact revision (the first item is closed by the run recorded below):

- a fresh Colab T4 Run all with the real models, including the bundle-consumer step and the
  actual resource figures;
- a representative authorized BYOD run with separate invalid-input cases;
- the learner observation described in the review.

Status stays **Candidate**.

## Maintainer-supplied Colab execution of revision 0.2.0 — 2026-09-28

The maintainer supplied an executed Colab copy of revision `0.2.0-candidate`, preserved
byte-for-byte as
[evidence](execution-evidence/2026-09-28/DIMER_Philippine_Dengue_Forecasting_Capstone_0.2.0.ipynb).

- **Source:** commit `bd35d0d`, notebook blob `a8a4348b`. All 19 cell ids and sources match the
  committed notebook exactly, with no Colab `# @title` or parameter edits. Default settings were
  used, with BYOD off.
- **Executed-file SHA-256:** `85efcb065e402f934be98ff03e778bb55995d19728ab2c037badb2d9b101f838`.
- **Runtime:** Google Colab, Tesla T4. The isolated environment ran Python 3.12.12 with torch 2.9.1,
  chronos-forecasting 2.3.1, autogluon.tabular 1.5.0, transformers 4.57.6, NumPy 2.3.5, pandas
  2.3.3, scikit-learn 1.7.2, safetensors 0.8.0 and Matplotlib 3.10.8, all at float32.
- **Execution:** 9/9 code cells ran with counts 1–9 in order, and there are no saved errors.
  Every stage printed `PASS`: prepare, baselines, validation, lock, test, activity, future,
  reload and report. The last cell printed `consume: PASS (32 predictions)`.
- **Resources (measured):**
  - Stage times: prepare 34.1 s, baselines 1.0 s, validation 118.7 s, lock 0.0 s, test 66.8 s,
    activity 72.6 s, future 15.9 s, reload 18.4 s; 327.9 s in total. That excludes the
    environment build and the model downloads, whose time the saved outputs do not print.
  - Peak allocated GPU memory: 0.48 GiB (512,901,632 bytes), against the 12 GiB target.
  - The 60-minute and 20-GiB targets were not measured end to end.

| Journey or check | Result |
|---|---|
| Source and context preflight | 832 rows; 26 validation and 26 test origins; 1,264 of 1,264 planned Mitra contexts admitted (DENGUE-02); area "Quezon City, Philippines" printed and shown in figure titles (DENGUE-04) |
| Traced feature row (DENGUE-05) | First test origin 2023-B52 → target 2024-B01. All 27 features read only blocks at or before 2023-B52 (the two seasonal terms read none); the latest mature label is 2023-B52 (72 cases) |
| Validation (zero delay, 104 pairs each) | Equal-horizon MAE: persistence 16.93, Chronos 18.63, Mitra + weather 19.61, Mitra case-only 20.50, seasonal naïve 43.17, Ridge 75.13. The Mitra window selected was 52 (MAE 20.50 vs 21.01 at 104) |
| Held-out test (104 pairs each) | MAE: Chronos 57.70, persistence 59.05, Mitra + weather 64.79, Mitra case-only 71.41, seasonal naïve 109.83, Ridge 111.20 |
| Weather ablation | Mitra + weather minus case-only: −6.61 MAE, bootstrap interval [−21.48, 6.44] over 7 origin groups. The interval contains zero; descriptive only |
| High-case blocks (35 test pairs above 242.4) | MAE: Chronos 90.62, persistence 99.31, Mitra case-only 111.26, Mitra + weather 111.66, seasonal 195.60, Ridge 204.67 |
| Chronos nominal 80% interval | Coverage 0.69 / 0.65 / 0.62 / 0.54 for horizons 1–4, below nominal |
| Largest misses (DENGUE-01) | 10 of 20 shown with reference, prediction and signed error. The largest is Ridge at 2025-B10: 1,229 vs 321 |
| Delay activity (DENGUE-01/05) | Paired zero-delay vs two-block MAE change: persistence +6.04, seasonal 0.00, Ridge +33.92, Chronos +5.16, Mitra case-only +3.03, Mitra + weather +5.06 |
| Future forecasts (DENGUE-01) | All 24 shown: the four-by-six view plus the detail table, with Chronos q10/q50/q90. No flooring occurred. No reference column |
| Same-workspace reload | 32 predictions, max difference 0.0, fresh process |
| Bundle reconstruction (DENGUE-03) | `consume: PASS (32 predictions)`, max difference 0.0, `original_workspace_read: false`, bundle SHA-256 `bd49e267…` |
| Run summary (DENGUE-06) | Limitations, area, units, environment and resource targets present, with the targets labelled as not measurements |
| BYOD, invalid inputs | Not assessed in this run (BYOD off by default) |

These are retrospective source-block results under the published alignment. They are not
verified weekly or operational forecasts. The paired weather interval includes zero, so no
weather gain is claimed.

**Evidence boundary:** saved outputs were inspected; execution was not independently repeated.
The exported files and `results.zip` were not supplied separately, so the bundle's bytes were not
inspected. In `test_forecasts.png`, the systems' colours differ between the two panels; each
legend is correct.

**Still open:**

- a representative authorized BYOD run with invalid-input cases;
- the learner observation;
- an end-to-end wall-clock and disk measurement against the 60-minute and 20-GiB targets.

Status stays **Candidate**.

## Notebook source layout change (2026-10-02)

The generator now writes each carried file in the `FILES` cell as a parenthesised run of short
string pieces (`tools/notebook_carrier.py`) instead of one `repr(files)` line; the longest source
line fell from 242,899 to 754 characters. Python joins the pieces back into identical text, so the
carried text is unchanged: every carried file equals the previous notebook's byte for byte, except
that `source.json` records the generator's own SHA-256 (`generator_sha256`), which changes with any
generator edit. The per-file hashes in `source.json` and the runtime integrity check are the same.
Only cell `dengue-03` changed. The notebook blob changes from `a8a4348b` to `de007324`. The hosted
run recorded above was of blob `a8a4348b`; the new blob was re-run on 2026-10-03 (below). Status is
unchanged.

### Colab CLI execution of `08b2343` (blob `de007324`) — 2026-10-03

- **File:** [`execution-evidence/2026-10-03/DIMER_Philippine_Dengue_Forecasting_Capstone_08b2343_colab-cli-t4.ipynb`](execution-evidence/2026-10-03/DIMER_Philippine_Dengue_Forecasting_Capstone_08b2343_colab-cli-t4.ipynb), SHA-256 `4357fba57a290c097ccfe6a264bbfc78412f62705c916f0f7633293428af3b28`, a byte-for-byte copy of the CLI's output notebook.
- **Executor:** Google Colab CLI 0.7.4 on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`). Code cells ran in order in one kernel; this is not a browser Run all, and the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log. The notebook was downloaded from GitHub at `08b2343` and its git blob checked before the session was created.
- **Result:** **PASSED**: 9/9 code cells, no error output, 444.9 s wall. Default path.
- **Equivalence:** compared with the 2026-09-28 Colab run of revision 0.2.0 (blob `a8a4348b`). Of the 38 output files whose SHA-256 the notebook prints, 35 are byte-identical, including `future_predictions.json`/`.csv`, the metrics, selections and figures. Two differ as expected: `experiment_lock.json` and `artifact_manifest.json` store the run `identity`, which hashes the carried `source.json`, whose `generator_sha256` changed with the generator; the derived `identity` and `previous` chain hashes differ for the same reason. The third, `artifact_future_chronos.json` (the Chronos state saved by the future stage), differs for a reason not determined here: its sibling `artifact_test_chronos.json` is identical and the forecasts it produced are byte-identical. This is recorded as an open observation, not a regression.
- **Boundary:** saved outputs were inspected; BYOD was not exercised. Status remains Candidate.

## Review round 2026-10-12 — DNG-M1 and DNG-m1 to DNG-m9

A Notebook Review Framework v1 review of `81ab292` (notebook blob `de007324`, spec baseline 2.5)
concluded **Needs revision**: one major and nine minor findings, no owner decisions. Each has a
wording, display or code change in the generator (`tools/build_dengue_capstone.py`) and the carried runtime
(`tools/dengue_runtime.py`); the notebook is regenerated, never hand-edited. Computed numbers are
unchanged: no model, metric, split, window or seed changed.

| Finding | Correction |
|---|---|
| **DNG-M1** (major): the conclusion never compared weather Mitra with the naive floor or separated claim levels; on the 2026-10-03 run persistence (test MAE 59.05) beats Mitra + weather (64.79) and case-only (71.40) | Section 8 names three cumulative claim levels (signal: beats persistence; comparator: beats case-only with an interval excluding zero; operational: out of scope) and its template has persistence, case-only and Chronos slots. Section 4 says skill is relative to seasonal naïve and that persistence is the floor. The checkpoint after the test cell says an interval including zero does not establish a weather gain. The weather answer is scoped to this feature encoding and a window tuned for case-only Mitra |
| **DNG-m1**: no data-residency statement or authorisation warning for BYOD (DAT17, DAT18) | Infrastructure text: the file stays in the runtime, nothing is sent elsewhere, the bundle keeps aggregate contexts; no confidential, restricted, personal or regulated data without authorisation to process it in Colab |
| **DNG-m2**: point-forecast semantics unstated (§21.3) | Section 3: Chronos's point is its 0.5 quantile (median); Mitra and Ridge are expm1 of log1p fits, median-like and below the mean for skewed counts |
| **DNG-m3**: a refused CSV printed a child traceback and then a `RuntimeError` traceback; the year-count message omitted the file | The runtime raises `InputRefused` for BYOD and context-preflight refusals, prints one `Refused:` line and exits 3; every refusal names the file. The notebook's `run()` returns `False` on exit 3 with a recovery line, and each later stage cell prints `Skipped …`, so Run all ends with no traceback or error output. Other failures still raise |
| **DNG-m4**: no BYOD procedure after the default run | Numbered steps: upload in the Files pane, set the controls, Runtime > Run all, with its cost (environment rebuild and about 780 MB of weights) and why rerunning one cell does not switch data |
| **DNG-m5**: tuning parity undisclosed | Section 3: the window is selected on case-only Mitra and reused for weather; Chronos and Ridge are fixed |
| **DNG-m6**: identical progress blocks for windows 52 and 104 | Progress lines read `mitra_cases (window 52, delay 0): origin …`; Chronos shows its fixed 104-block window |
| **DNG-m7**: `record()` cut JSON at 14,000 characters silently; repeated limitations | Long output ends with a `[truncated excerpt: first 14,000 of N characters; the full file is linked below]` line; the linked file is complete. Three audit limitations that repeat run-level ones are listed once |
| **DNG-m8**: non-standard `profile`/`mode`/`spec_version` keys; no kind; no problem statement, use notice, troubleshooting or references | `metadata.dimer` now uses `notebook_spec` (still 2.2), `notebook_profile`, `notebook_mode` and `notebook_kind: CAPSTONE`; the legacy keys are removed. The opening cell adds a Problem statement and a use notice before the first code cell; the last cell adds Troubleshooting and IEEE-style References. The cell count (19) and ids are unchanged |
| **DNG-m9**: stale "hosted measurements are pending" text | The opening states the download size (about 780 MB of weights) and the recorded 2026-10-03 Colab CLI T4 run (445 s, 0.48 GiB peak GPU); README and `tutorials/README.md` are refreshed |

Regression tests: `tests/test_dengue_capstone_review_2026_10_12.py` (12 tests; the refusal tests
run the carried runtime in a separate CPU process and the notebook's own `run()` and `record()`).
`tests/test_dengue_review_fixes.py` now stubs `run()` as returning `True`, matching its new
contract. Not addressed (suggestions): DNG-S1 to S4.

**Evidence boundary:** offline CPU checks with synthetic model doubles only; no hosted run of the
changed notebook exists yet. Still required: a fresh hosted run of the new blob (REL14), a hosted
browser BYOD run with one accepted and one refused CSV (REL12), and learner observation. Status
stays **Candidate**.

### Peer-review follow-up (Codex, 2026-10-12)

A Codex peer review of the PR head disagreed with several of the explanations added above; the
orchestrator verified its items, and the wording, display and audit below replace them. These
are corrections to explanations and displays, not new scientific findings; no computed number
changed (synthetic default-path parity: 28 of 28 result files byte-identical with `main`).

| Item | Change |
|---|---|
| CX1 | The cumulative signal/comparator/operational ladder is replaced by three independent questions: does adding weather change Mitra's observed error; how do both Mitra variants compare with each predefined baseline; what uncertainty and source limitations constrain these. No "stop if" gate; operational use stays out of scope |
| CX2 | Chronos q50 is the model-distribution median; Ridge and Mitra are expm1 of log1p-scale predictions, generally neither the conditional mean nor median; MAE is a common metric and does not make predictions medians |
| CX3 | No zero-exclusion gate: the paired mean difference and the descriptive bootstrap range are reported separately, with the 7 groups (sizes 4,4,4,4,4,4,2) and the point that 2,000 replicates add no independent evidence |
| CX4 | BYOD text and the `artifact_manifest.json` `retained_data` description inventory the whole export (references and predictions for validation, test and activity, future forecasts, metrics, diagnostics, feature example, support contexts, provenance) and name the saved notebook as another copy; artifact contents unchanged |
| CX5 | Rankings of the two baselines are scoped to the run; learners compare each model with both |
| CX6 | Window reuse answers the ablation at the case-only-selected setting; no claimed direction of advantage |
| CX7 | Section 5 is a common two-block observation-availability delay: cases and weather are both delayed and training contexts are rebuilt |
| CX8 | `future_input_used` in `availability_audit.csv` is now derived (`future_input_used()`): source-block indices of both Mitra windows, with and without weather, the delay-2 activity, Ridge's task and Chronos's 104-block history (shared `chronos_history_indices`), labelled a row-index audit under assumed availability. The CSV is byte-identical on the synthetic run (all `False`) |
| CX9 | A worked example in section 2: one persistence forecast and its absolute error, and the validation window choice, with numbers quoted from the 2026-10-03 hosted run and labelled as not re-run (REL13) |
| CX10 | New `hard_targets.csv` view: the three targets behind the largest misses with the reference, high-case flag and all six systems' forecasts and errors; persistence added to `test_forecasts.png`. No metric changed |
| CX11 | Weather Ridge ablation: suggestion, not addressed |

### Colab CLI execution of `6eb5062` (blob `714070a3`) — 2026-10-12

- **File:** [`execution-evidence/2026-10-12/DIMER_Philippine_Dengue_Forecasting_Capstone_6eb5062_colab-cli-t4.ipynb`](execution-evidence/2026-10-12/DIMER_Philippine_Dengue_Forecasting_Capstone_6eb5062_colab-cli-t4.ipynb), SHA-256 `d3d4eb470cc794aa48f0c269abd712794b7f89fe50ac97424b7b682e70273c09`, a byte-for-byte copy of the CLI's output notebook, with the executor's [cell log](execution-evidence/2026-10-12/DIMER_Philippine_Dengue_Forecasting_Capstone_6eb5062_colab-cli-t4_exec.log) and [run summary](execution-evidence/2026-10-12/DIMER_Philippine_Dengue_Forecasting_Capstone_6eb5062_colab-cli-t4_run_summary.json).
- **Executor:** Google Colab CLI 0.7.4 on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`), 2026-10-12 16:14–16:24 UTC. Code cells ran in order in one kernel; this is not a browser Run all, and the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log. The notebook was downloaded from GitHub at `6eb5062` and its git blob `714070a35c00160a23e4dba0117a848d49bc9f7e` checked before the session was created; the executed copy has the same cell ids and order and no source change.
- **Result:** **PASSED**: 9/9 code cells, no error output, 574.5 s wall, peak GPU allocation 0.48 GiB. Default path, no toggles changed. Every stage printed `PASS`; the context preflight refused 0 contexts; same-workspace reload checked 32 predictions in a fresh process (maximum difference 0.0); `consume: PASS (32 predictions)` from the exported bundle with `original_workspace_read: false`.
- **Equivalence with the `08b2343` run (2026-10-03):** every printed forecast, metric, interval and bootstrap number is equal. Test MAE: persistence 59.05, Mitra + weather 64.79, Mitra case-only 71.40; weather minus case-only −6.61, bootstrap range [−21.48, 6.44]. Of the files whose SHA-256 both runs print, all are identical except `experiment_lock.json` (it stores the run `identity`, which hashes the carried source; the derived `identity` and `previous` chain hashes differ for the same reason) and `test_forecasts.png` (persistence is now drawn, CX10). The remaining text differences are the ones this revision makes: progress lines name the window and delay (DNG-m6), the long JSON excerpt ends with a labelled truncation line (DNG-m7), the run summary lists 11 limitations instead of 14 (DNG-m7), a new `hard_targets.csv` view (CX10), and `future_input_used` is derived (CX8; every row shown is `False`). Stage seconds and process ids differ, as expected.
- **Journeys:** clean default path — pass; active-learning prompts — not assessed (CLI); reuse and recovery (reload and bundle reconstruction) — pass; BYOD — not assessed (CLI); browser Run all and forms — not assessed (CLI); first-time learner — not assessed.
- **Boundary:** saved outputs were inspected; BYOD, forms and uploads were not exercised. A hosted browser BYOD run (REL12) and learner observation are still required. Status remains **Candidate**.
