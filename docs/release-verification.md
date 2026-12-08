# Release verification

`tutorials/chronos_2_forecasting_colab.ipynb` (`TASK-INFERENCE`) is a **release candidate** until
the exact notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests,
JSON validation, code-cell compilation, and `tools/validate_release_assets.py` are necessary
checks but are **not** runtime evidence under DIMER Notebook Specification 2.2. This file is
the durable release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no
  persisted outputs or execution counts; no unresolved placeholder markers; every code cell
  is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `TASK-INFERENCE`
  profile, the notebook-spec version and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, mode `GUIDED`, `standalone: true` and `generated_from` (repository, module commit, the seven carried modules, their combined SHA-256, generator);
- the standalone carrier (ST1–ST6, PAR1–PAR3): no clone, repository install or repository import on the
  primary path; one cell tagged `embedded_module` per module of `src/chronos2_pipeline/` (seven, in dependency order:
  `errors`, `provenance`, `config`, `model`, `validation`, `inference`, `evaluation`), each equal to its module after the
  generator's documented rewrites (the `DEFAULT_WEIGHTS_DIR` rule plus the removal of package-relative imports); the inline
  `MANIFEST` equal to the committed `weights/chronos-2/dimer-base-manifest.json`; the inline `PINS` equal to the
  `pyproject.toml` runtime pins; the notebook byte-identical to `tools/build_notebook.py` output; the isolated-runtime
  install cell (pinned `uv` wheel checked by size and SHA-256, managed CPython 3.12.12, the carried hash-locked
  `tutorials/requirements-colab.lock.txt` installed with `--require-hashes --only-binary :all:`, Linux x86_64 only) and the
  router that sends every later cell to one worker in that environment, both titled `Infrastructure:` and collapsed like the
  carried module cells; `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` are bound only in the carried module cells (and repeated in the inline manifest,
  which the notebook asserts against the module before fetching), the revision is a 40-hex immutable commit, and the same
  identity string appears in `README.md` and `MODEL_CARD.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`, `load_pinned_model(weights_dir=...)`,
  `chronological_holdout`, `validate_inputs`, `forecast`, `evaluate_forecast`, `last_value_baseline`,
  `seasonal_naive_baseline`, `evaluation_report`), the ceiling print (`ResourceLimits`, `MIN_OBSERVATIONS`, the model's
  8,192-step context and 1,024-step native horizon), the exports, the learner-facing forecasting statements (median point
  forecast, uncalibrated quantiles, no shipped threshold, chronological holdout, MAE/RMSE/pinball/coverage semantics,
  the guarded seasonal-naive comparator, Mode C) and the gated-off BYOD default listed in the validator; forbidden
  patterns (credential-in-URL, any `git clone` / `github.com` / repository import on the primary path, a mutable
  `revision='main'`, direct `chronos` / `BaseChronosPipeline` / `predict_df` / `snapshot_download` /
  `from huggingface_hub import` / `from transformers import` use **outside the carried module cells**, any `worker.run(` /
  `worker_cli(` / `subprocess.run([` outside the generator-owned install and runtime cells, `trust_remote_code=True`, `pickle.load`,
  `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no
  document makes an unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter, single H1, required heading order, and the checkpoint provenance section.

CI also installs the locked environment (`uv sync --locked`), runs `ruff`, `tools/build_notebook.py --check`, and the
offline unit suite (`tests/`, including `test_fleet_snapshot.py`, `test_role_helpers.py`, `test_notebook_parity.py`;
no weights, injected downloader). These are source/provenance and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel | Kaggle CPU kernel, Python 3.12 image | Reproducible clean-room executor of the same class; the notebook is pushed verbatim plus one leading shim cell that provides `google.colab` and chdirs to a scratch directory (no repository checkout is needed — the notebook is standalone) |
| Repository CI integration job (`tools/run_notebook.py`) | GitHub-hosted Ubuntu runner, the locked `uv` environment with `DIMER_NOTEBOOK_CI_PREINSTALLED=1` | Executes the standalone notebook's code cells sequentially against the real pinned weights in a scratch working directory (default path, then the BYOD-shaped and Mode D branches); a **pre-flight** on the locked stack, not a fresh-boundary run of the inline `PINS` and not promotion evidence on its own |
| Local WSL harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and not promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU (or CUDA) runtime (Colab, or the Kaggle
   executor above) with **no repository checkout** and a clean model cache;
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their
   defaults for the sample path: `USE_BYOD = False`, `BYOD_PATH = ""`, `PREDICTION_LENGTH = 12`, `HORIZONS = "12, 24, 48"`,
   `FIXED_CONTEXT = 48`, `RUN_COVARIATE_DEMO = False`, `FORECAST_FUTURE = False`) and **in one pass** — a run that needs a
   manual restart is not a one-pass `Run all` and is recorded as such;
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the module commit recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS` (= `pyproject.toml`);
5. verify every default-path stage completes:
   - the isolated environment built from the carried lock with no GitHub access and no change to the kernel's packages
     (Section 1 prints the isolated Python 3.12.12 and the locked package count), and every later cell routed to it;
   - the seven carried module cells execute (define `load_pinned_model`, `forecast`, `validate_inputs`, `evaluation_report`
     and the rest) with no import of the repository package;
   - pinned `amazon/chronos-2` acquisition at the immutable revision through the package:
     the inline `MANIFEST` is asserted against the module identity and written to `weights/chronos-2/`,
     `stage_missing_files(WEIGHTS_DIR, allow_download=True)` reports all three manifest entries
     (`README.md`, `config.json`, `model.safetensors`) on a clean runtime, `verify_snapshot` returns the manifest dict
     with the digests equal to the pinned constants, and `load_pinned_model(weights_dir=WEIGHTS_DIR)` reports
     `revision_confirmed_against_hub == False` with the manifest named in its confirmation note;
   - synthetic 96-step hourly sample generated in code with SHA-256
     `eff96b1a9bec5a81aa4021b4d308c29e18fc89be0cf8eb54e755c2efe535c7f7` (equal to the repository's checked-in
     `examples/sample-data/chronos_univariate.csv`), the chronological holdout assertion, and the ceilings printed;
   - `validate_inputs` writes `outputs/chronos_2_forecasting_input_manifest.json` (verdict `accepted`, one recorded
     rejection finding from the non-finite-target probe);
   - forecasting through `forecast(split.history, config, pipe)` with `effective_context_length` and
     `effective_prediction_length` printed and the median/quantile columns present;
   - `evaluation_report` writes `outputs/chronos_2_forecasting_evaluation_report.json` with verdict `sample-sanity`,
     `evaluate_forecast` metrics for the model and both baselines (the 96-step hourly sample satisfies the seasonal-naive guard);
   - the SVG, the Mode C multi-target forecast with both target names, and the exports
     (`outputs/chronos_forecast.csv`, `chronos_multitarget_forecast.csv`, `chronos_evaluation_per_series.csv`,
     `chronos_provenance.json`, `chronos_evaluation.json`, `chronos_2_forecasting_result.json`) written with
     `NOTEBOOK_SOURCE`, model revision, model licence, runtime versions, device and dtype;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, transformers, device),
   model identifier and immutable revision, whether the model cache was clean, outcome, produced
   outputs, and any warning or applicable `SHOULD` deviation in the table below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release.

## Recorded executions

Notebook identity is the Git blob id of `tutorials/chronos_2_forecasting_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/chronos_2_forecasting_colab.ipynb`). Wall times, when recorded,
are the sum of per-cell times reported by the executor and include installs and the model download;
they are measurements for the stated runtime, not general estimates.

### Manual clean-runtime evidence

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-14 | `8485f55` / `e06fea3dcb8d` | Kaggle CPU (`kurtvalcorza/dimer-nb2-chronos-2-forecasting` v1) | Default sample path | 236.0 s (181.8 s + 54.0 s, both attempts) | **Completed only after a manual restart — not a one-pass `Run all`.** Attempt 1 stopped in the install cell with the restart `RuntimeError` (`numpy: loaded=2.0.2, installed=2.5.3`); attempt 2, after the restart, ran 17/17 code cells and wrote 9 files (8 data files and the SVG), 478 MB staged (`restarted_after_install_cell: true`). Not promotion evidence |
| 2026-10-03 | `33a2f53` / `607ba0e5818d` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (not a browser `Run all`) | Default sample path, no toggles changed | 235.7 s | **One pass, no restart, 0 errors** — 21/21 code cells; Chronos-2 on `cuda:0` from the verified snapshot; MAE 0.33015 / RMSE 0.34603 (last-value 5.91665 / 6.69292, seasonal-naive 6.0 / 6.0, coverage 1.0); 9 output files. Details in "Colab CLI execution of `33a2f53`" below |
| 2026-12-08 (04:42:04 UTC start) | `49e8a1a` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2 / huggingface-hub 1.32.0 lock) / `b35bfdccc47e` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-chronos-49e8a1a-e5c0`), via the workspace `colab-cli-serial-test-suite` (not a browser `Run all`); the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed | Default sample path, no overrides | 145.5 s | **One pass, no restart, 0 errors** — 21/21 code cells logged in order by `exec.log`; isolated CPython 3.12.12 (67 locked packages, 82 s); runtime `transformers` 5.20.2, `huggingface-hub` 1.32.0, `torch` 2.14.0; MAE 0.33015 / RMSE 0.34603 (last-value 5.91665 / 6.69292, seasonal-naive 6.0 / 6.0, coverage 1.0). Every printed metric equals the 2026-11-02 run of `6a5c4ac3`. Details in "Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)" below |

### Multi-model forecasting workshop

Notebook identity is the Git blob id of `tutorials/DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb`.
This notebook is verified separately from the primary tutorial above.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-26 | `7932079` / `6cdfa5a9d48d` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier (TiRex-2 on CPU, Chronos-2 on CUDA), synthetic `chronos_multi_series.csv` sample | not recorded | **PASSED** — 18/18 code cells executed without error; test macro MAE TiRex-2 1.147, Chronos-2 0.175; report bundle SHA-256 `518b770c8d92…`. The saved copy differs from the blob only by an empty `# @title` line Colab inserted in one cell. |
| 2026-09-26 | `129142b` / `13e92f12ef0b` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default) | not recorded | **PASSED** — 18/18 code cells executed without error, notebook unmodified; test macro MAE TiRex-2 1.147, Chronos-2 0.175 (identical to the `7932079` run); report bundle SHA-256 `4cb835100d1c…` |
| 2026-09-26 | `129142b` / `13e92f12ef0b` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier, `SAMPLE_DATASET = "OPEN_METEO_PH"` (only that control changed) | not recorded | **PASSED** — 18/18 code cells executed without error; sample digest `74163ee609cd…` verified; test macro MAE TiRex-2 0.463, Chronos-2 0.450, seasonal-naive 0.496; report bundle SHA-256 `2cdac3575695…` |
| 2026-09-26 | `eb426b9` / `40b307491592` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default), guided-text revision | not recorded | **PASSED** — 18/18 code cells executed without error, notebook unmodified; report bundle SHA-256 `505c03e9f59a…` |
| 2026-09-26 | `eb426b9` / `40b307491592` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier, `SAMPLE_DATASET = "OPEN_METEO_PH"` (only that control changed) | not recorded | **PASSED** — 18/18 code cells executed without error; sample digest `74163ee609cd…` verified; report bundle SHA-256 `8b02fa737519…` |
| 2026-09-26 | `eb426b9` / `40b307491592` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `FULL` tier, `SAMPLE_DATASET = "OPEN_METEO_PH"` | not recorded | **FAILED** — all three environments built and TiRex-2 and Chronos-2 forecast the validation period, but the Toto runner exited while importing `toto2`: Colab's `MPLBACKEND=module://matplotlib_inline.backend_inline` was inherited by the subprocess, and `matplotlib` (loaded through `gluonts` → `lightning` → `torchmetrics`) rejected it. Fixed in the next revision by setting `MPLBACKEND=Agg` for every runner |
| 2026-09-26 | `4199536` / `2213095d1e58` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `FULL` tier (TiRex-2 on CPU; Chronos-2 and Toto 2.0 2.5B on CUDA), `SAMPLE_DATASET = "OPEN_METEO_PH"` (only those two controls changed) | not recorded | **PASSED** — 18/18 code cells executed without error; sample digest `74163ee609cd…` verified; Toto loaded its 9,362 MiB checkpoint in 124 s and forecast in 1.4 s; test macro MAE TiRex-2 0.463, Chronos-2 0.450, Toto 2.0 0.494, seasonal-naive 0.496 (TiRex-2 and Chronos-2 identical to the `STANDARD` runs); report bundle SHA-256 `850bda69a927…` |
| 2026-09-26 | `00abb68` / `2213095d1e58` | Google Colab, Tesla T4, Python 3.13.15 kernel (model environments on Python 3.12) | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default path, notebook unmodified) | not recorded | **PASSED** — 18/18 code cells executed without error; test macro MAE TiRex-2 1.147, Chronos-2 0.175 (identical to every earlier synthetic run); report bundle SHA-256 `c0eb16a1e7ba…` |
| 2026-10-04 | `8cda8d5` / `ff0389bccd42` | Google Colab (browser, maintainer-run), Tesla T4, Python 3.13.15 kernel (model environments on uv-managed CPython 3.12.12) | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default path, notebook unmodified) | not recorded | **PASSED** — 19/19 code cells executed in order without error; uv isolated environment built for TiRex-2 and Chronos-2 with no restart; test macro MAE TiRex-2 1.164, Chronos-2 0.175 (identical to the 2026-09-28 run of `9b13733993da`); report bundle SHA-256 `aff7efb03c47…` |
| 2026-10-14 | `3629edd` / `d76495c3e0a5` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (not a browser `Run all`) | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default path, no toggles changed); forms and uploads not exercised | 369.9 s | **PASSED** — 19/19 code cells, 0 errors; validation macro MAE TiRex-2 2.438, Chronos-2 0.267 and test macro MAE 1.164 / 0.175, every metric and forecast line identical to the `8cda8d5` run; frozen choice Chronos-2 had the lowest observed test macro MAE; report bundle SHA-256 `fc2655b9e22d…`. Status stays Candidate. Details in "Colab CLI execution of `3629edd`" below |
| 2026-12-08 (04:44:31 UTC start) | `49e8a1a` (branch `deps/transformers-5.20.2`, unpushed) / `7c98d3e2d152` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-chronos-49e8a1a-b747`), via the workspace `colab-cli-serial-test-suite` (not a browser `Run all`); committed bytes from `git cat-file`, Git-blob check passed | `STANDARD` tier, `SAMPLE_DATASET = "SYNTHETIC"` (default path, no overrides); forms and uploads not exercised | 477.8 s | **PASSED** — 19/19 code cells, 0 errors; Chronos-2 runner on transformers 5.20.2 / huggingface-hub 1.32.0; validation macro MAE TiRex-2 2.438, Chronos-2 0.267 and test macro MAE 1.164 / 0.175; every metric and forecast line equals the `3629edd` run; report bundle SHA-256 `67ef9b5481ae…`. Status stays Candidate. Details in "Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)" below |

Notebook blob `13e92f12ef0b` (from `129142b`) is unchanged at `e7d9cd8`. Both default and optional sample paths of the `STANDARD` tier passed at that blob.

Notebook blob `2213095d1e58` (unchanged from `4199536` to `00abb68`) now has passing Google Colab T4 runs of the default `STANDARD` path with the synthetic sample and of the `FULL` tier with the Open-Meteo sample, which together exercise all three models and both samples; the `STANDARD` + Open-Meteo combination passed at the two preceding blobs. As for the primary tutorial, this table is the evidence record. The notebook's `metadata.dimer.clean_runtime_evidence` stays `pending` as authored, because editing it would change the blob these runs verify.


### Guided learning follow-up — 2026-09-26

The historical runs above remain evidence for notebook blob `2213095d1e58`,
not a claim that the updated notebook has been run in a fresh hosted runtime.
The follow-up changes learner-facing explanations and collapse metadata, fixes
the context-length attribution in the test checkpoint, and adds one optional,
default-off seasonal-period activity. The original 18 code-cell sources are
unchanged. The updated notebook has 19 code cells and remains **Candidate**
pending execution of this exact revised artifact and the remaining BYOD gate.

Local verification (Windows, Python 3.12; no foundation-model inference):

- Baseline: 7/7 existing workshop tests and release-asset validation passed.
- After: 13/13 workshop tests passed, including actual path-mode BYOD loading,
  schema validation, chronological splitting and baseline scoring on a
  separately generated two-series CSV. The path branch bypasses Colab upload.
- Missing targets, duplicate timestamps, irregular timestamps and non-finite
  values were each rejected before model acquisition.
- The optional activity was executed both disabled and enabled. Its two
  conditions score identical validation targets, agree with an independent
  NumPy MAE calculation, do not read test inputs, and preserve canonical data
  and output files.

Reproduce these lightweight checks without installing the model stack:

```shell
python -m pytest --noconftest tests/test_multimodel_forecasting_workshop.py tests/test_forecasting_workshop_learning.py
python tools/validate_release_assets.py
python tools/build_multimodel_forecasting_workshop.py --check
```

`--noconftest` isolates these notebook-cell checks from the repository-wide
model fixtures; it does not stand in for the full unit/integration suite.

**Remaining REL12 procedure (not claimed complete):**

1. In a fresh Colab T4 runtime, save the exact revised notebook and record its
   Git commit/blob, runtime versions and controls. Run the default path first
   and retain the executed notebook and report ZIP SHA-256.
2. In a separate fresh runtime, place a representative user-owned compatible
   CSV at `/content/byod.csv`, set `BYOD_CSV_PATH` to that location and run all
   with the other default controls. Verify `sample_kind=BYOD`, validation,
   both foundation-model validation forecasts, freeze, test evaluation, future
   forecasts and export. Save the input digest and report ZIP digest. A built-in
   `OPEN_METEO_PH` run alone does not exercise this file-reading branch.
3. In a separate negative run, remove the `target` column from a copy of that
   CSV. Use that path and confirm `Missing required columns` before any model
   download. Retain the rejection output and input digest.
4. Optionally enable the seasonal-period activity in the successful run after
   writing a prediction, and save its separate comparison CSV and conclusion.
   Do not change or retune the frozen test comparison using that activity.

The local positive/negative checks establish the input and baseline boundary;
they do **not** yet establish BYOD foundation-model execution through export.
Promote only after the exact-revision hosted and BYOD evidence is recorded.

### Philippine dengue capstone

Notebook identity is the Git blob id of `tutorials/DIMER_Philippine_Dengue_Forecasting_Capstone.ipynb`.
Earlier runs of this notebook (2026-09-28 and 2026-10-03) are recorded in [the dengue evidence notes](dengue-capstone.md).

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-10-12 | `6eb5062` / `714070a35c00` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (not a browser `Run all`) | Default path, no toggles changed; forms and uploads not exercised | 574.5 s | **PASSED** — 9/9 code cells, 0 errors; every stage `PASS`, reload and `consume: PASS (32 predictions)` with max difference 0.0; test MAE persistence 59.05, Mitra + weather 64.79, Mitra case-only 71.40, weather difference −6.61 [−21.48, 6.44], all equal to the `08b2343` run. Status stays Candidate. Details in [dengue-capstone.md](dengue-capstone.md#colab-cli-execution-of-6eb5062-blob-714070a3--2026-10-12) |
| 2026-12-08 (06:25:33 UTC start) | `49e8a1a` (branch `deps/transformers-5.20.2`, unpushed; autogluon 1.6.3, torch 2.10.0, transformers 5.20.2 runtime) / `598fbe52a5ec` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-chronos-49e8a1a-519d`), via the workspace `colab-cli-serial-test-suite` (not a browser `Run all`); committed bytes from `git cat-file`, Git-blob check passed | Default path, no overrides; forms and uploads not exercised | 546.1 s | **PASSED** — 9/9 code cells, 0 errors; every stage `PASS`, `reload: PASS` with max difference 0.0 and `consume: PASS (32 predictions)`; test MAE persistence 59.05, Mitra + weather 64.79, Mitra case-only 71.40, weather difference −6.61 [−21.48, 6.44], equal to the `6eb5062` run (autogluon 1.5.0, torch 2.9.1, transformers 4.57.6). 73 other printed values differ from that run by at most 1.17e-05 (relative 7.7e-07); listed, not judged, in "Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)" below. Status stays Candidate |

### Philippine reef heat-stress capstone

Notebook identity is the Git blob id of `tutorials/DIMER_Philippine_Reef_Heat_Stress_Capstone.ipynb`.
Earlier runs of this notebook (2026-09-28 to 2026-10-03) are recorded in the reef sections below.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-10-14 | `56ebffc` / `7179c5bda1ac` | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (not a browser `Run all`) | Default path, no toggles changed (`ACTIVITY_CONTEXT_DAYS` 180, `USE_BYOD` off); forms and uploads not exercised | 333.1 s | **PASSED** — 14/14 code cells in order, 0 errors; DHW reconstructed within 0.0001 °C-weeks, every stage complete, "365-day context retained. Test settings locked.", "All mandatory stages completed." Every metric equals the `d55d51c` run. Details in "Colab CLI execution of `56ebffc`" below |
| 2026-12-08 (04:52:30 UTC start) | `49e8a1a` (branch `deps/transformers-5.20.2`, unpushed) / `8d66fe325949` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-chronos-49e8a1a-0faf`), via the workspace `colab-cli-serial-test-suite` (not a browser `Run all`); committed bytes from `git cat-file`, Git-blob check passed | Default path, no overrides; forms and uploads not exercised | 391.2 s | **PASSED** — 14/14 code cells in order, 0 errors; isolated Python 3.12.13; DHW reconstructed within 0.0001 °C-weeks, "365-day context retained. Test settings locked.", "Fresh-process baseline, DHW and real-model reload parity passed.", "All mandatory stages completed." Every metric line equals the `56ebffc` run. Details in "Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)" below |

### Hosted Colab T4 runs of blob `f1381e18` (2026-10-29)

These runs executed the PR head `9181c3e7a504c6f2212ef526cda89220141a9c0a`, notebook `tutorials/chronos_2_forecasting_colab.ipynb` blob `f1381e1875a9f6fea079e68b146e98b6f93ad61f`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-29 01:41:14 UTC start).** Default settings, no overrides; session `suite-chronos-9181c3e-e5c0`; wall 113.9 s (`wall_s`); `code_cells` 21, `executed_cells` 14, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-29/`](execution-evidence/2026-10-29/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 3, 'revision': '95a9710e2596287d08352589f42634fa5abdf0a7'}
Chronos-2: {'n': 12, 'mae': 0.3301503153483054, 'rmse': 0.3460319431029174, 'interval_lower_quantile': 0.1, 'interval_upper_quantile': 0.9, 'interval_coverage': 1.0}
Last-value: {'n': 12, 'mae': 5.91665, 'rmse': 6.69291900033162}
Seasonal-naive: {'n': 12, 'mae': 6.0, 'rmse': 6.0}
  "verdict": "sample-sanity",
largest |aux median - (0.5 x target median + 10)|: 0.0
```

**DAT20 refusal record (2026-10-29, blob `f1381e18`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `""` → `'/etc/hostname'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `chronos_2_forecasting-26`, dropping 25 cells (9 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `a96eff2f9e179fbdeb128690dd476b7ac7ecd77938cc8db756ce53dba7aabc4e` (Git blob `666874b7`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: hostname: The CSV has no column named ['series_id', 'timestamp', 'target']; its columns are ['7d8ec35137da']. Set ID_COLUMN, TIMESTAMP_COLUMN and TARGET_COLUMN in this cell to your own column names and run this cell again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 25 cut cells, which did not run in it. Session `suite-chronos-9181c3e-e5c0`, wall 94.7 s. Retained evidence: [`docs/execution-evidence/2026-10-29/`](execution-evidence/2026-10-29/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-29/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_default.ipynb` | `7b950006fedc0f373402866ed042ef5b528ac91ecd5c99ca43cdb3bb4e3d0a37` | `7b950006fedc0f373402866ed042ef5b528ac91ecd5c99ca43cdb3bb4e3d0a37` (unchanged, no local path) |
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_default_exec.log` | `64638aeb8b5ff41d7626669467627232b3a90ab8b8061f59a87161bb4af9816a` | `ca1e66bd3f1a50e451fed21e59d241a6356a40142fbdbb63b6dba4cc7eef1a48` (2 local-path replacements) |
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_default_run_summary.json` | `aca174b2a7423e2dcf8017f5d195f22200fa85cd11888baaa9b253453a09191a` | `aca174b2a7423e2dcf8017f5d195f22200fa85cd11888baaa9b253453a09191a` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-29/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_refusal.ipynb` | `72bf61f0e61fa55133220e1d4ab5e12aaa8f8d9a94d2a427fc1fef15670b9e96` | `72bf61f0e61fa55133220e1d4ab5e12aaa8f8d9a94d2a427fc1fef15670b9e96` (unchanged, no local path) |
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_refusal_exec.log` | `8ed40ce2b6b2cca24d4a0a73fd2d3d298dc1f423cd6dd0b43f76a4b03d9f8ff4` | `e56f7b91d7b39a593c00208b907dafbc21e6f13a0905cec80dd25a7fe081b24d` (2 local-path replacements) |
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_refusal_run_summary.json` | `cb76a5044353c6865abcbeb6b74057e33918c01464f80e931f37cf4e64cc5050` | `cb76a5044353c6865abcbeb6b74057e33918c01464f80e931f37cf4e64cc5050` (unchanged, no local path) |
| `chronos_2_forecasting_colab_9181c3e_colab-cli-t4_refusal_run_copy.ipynb` | `a96eff2f9e179fbdeb128690dd476b7ac7ecd77938cc8db756ce53dba7aabc4e` | `a96eff2f9e179fbdeb128690dd476b7ac7ecd77938cc8db756ce53dba7aabc4e` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

### Hosted Colab T4 runs of blob `6a5c4ac3` (2026-11-02)

These runs executed `main` at `7d4b947fb5a38b815e4c8f3dc416cfd7fbd05274`, notebook `tutorials/chronos_2_forecasting_colab.ipynb` blob `6a5c4ac37603dd01b58ed50dfa10a39e9fdb0ddc`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-02 16:01:44 UTC start). Default settings, no overrides; session `suite-chronos-7d4b947-e5c0`; wall 112.5 s (`wall_s`); `code_cells` 21, all logged in order by `exec.log` (`executed_cells` 14: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-02/`](execution-evidence/2026-11-02/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 3, 'revision': '95a9710e2596287d08352589f42634fa5abdf0a7'}
Chronos-2: {'n': 12, 'mae': 0.3301503153483054, 'rmse': 0.3460319431029174, 'interval_lower_quantile': 0.1, 'interval_upper_quantile': 0.9, 'interval_coverage': 1.0}
Last-value: {'n': 12, 'mae': 5.91665, 'rmse': 6.69291900033162}
Seasonal-naive: {'n': 12, 'mae': 6.0, 'rmse': 6.0}
  "verdict": "sample-sanity",
largest |aux median - (0.5 x target median + 10)|: 0.0
```

**Refused as designed** (DAT20 refusal record, 2026-11-02 16:04:32 UTC start, blob `6a5c4ac3`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `""` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `chronos_2_forecasting-26`, dropping 25 cells (9 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `41f6b9a2c7fef8a67076ee174c3819f11788e04234046ee1b5b83803d496ace7` (Git blob `1062bdbc`), equal to the summary's `run_copy_sha256`. Its 12 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: The CSV has no column named ['series_id', 'timestamp', 'target']; its columns are ['b2f7feedac24']. Set ID_COLUMN, TIMESTAMP_COLUMN and TARGET_COLUMN in this cell to your own column names and run this cell again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 25 cut cells, which did not run in it. Session `suite-chronos-7d4b947-e5c0`, wall 83.6 s. Retained evidence: [`execution-evidence/2026-11-02/`](execution-evidence/2026-11-02/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-02/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_default.ipynb` | `f97a441aeaa53d85fa27a5da40920c0744a7f50a320b0b81e7892be9b9fcb8ba` | `f97a441aeaa53d85fa27a5da40920c0744a7f50a320b0b81e7892be9b9fcb8ba` (unchanged, no local path) |
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_default_exec.log` | `e4aabf5b21f028f70da2ed847cdfea8c1f5042a699c1313185be0160a6c38cd8` | `3f83aa7c09e85789d09032857e2308a611e27a0aa4761b36fb19bb36d7ca5963` (2 local-path replacements) |
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_default_run_summary.json` | `26d2d3720baec880a52837695aa8296065e5cc2ca93e745945051dd82d1a63b2` | `26d2d3720baec880a52837695aa8296065e5cc2ca93e745945051dd82d1a63b2` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-02/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_refusal.ipynb` | `d31ead66fdd5a5954be07ac2cf05c34d899fd64e0a134aa1a882f2d89ec400fa` | `d31ead66fdd5a5954be07ac2cf05c34d899fd64e0a134aa1a882f2d89ec400fa` (unchanged, no local path) |
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_refusal_exec.log` | `9e11840b3d7df02fa5e5cb34b24d216f474b342ebb3846be0285f74d9b1b30fa` | `541a4b42b6a0d468e8e53f00aefafce7d26638d156381ecf1c63a20ef69c18a1` (2 local-path replacements) |
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_refusal_run_summary.json` | `4102d9f58e83b05effe1978499d15e9384c66294c229748e4b5b9b2e382344d9` | `4102d9f58e83b05effe1978499d15e9384c66294c229748e4b5b9b2e382344d9` (unchanged, no local path) |
| `chronos_2_forecasting_colab_7d4b947_colab-cli-t4_refusal_run_copy.ipynb` | `41f6b9a2c7fef8a67076ee174c3819f11788e04234046ee1b5b83803d496ace7` | `41f6b9a2c7fef8a67076ee174c3819f11788e04234046ee1b5b83803d496ace7` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)

These runs executed commit `49e8a1a99f0b6027d3abca433b36429b698172ca` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2, huggingface-hub 1.32.0, safetensors 0.8.0; the dengue capstone also moved to autogluon 1.6.3 and torch 2.10.0) with Colab CLI 0.8.0 (`colab exec -f`), each on a fresh Colab Tesla T4 session, via the workspace `colab-cli-serial-test-suite`: sequential CLI execution, not a browser `Run all`; the CLI records no execution counts, so order is evidenced by `exec.log`. The branch was unpushed, so the suite was fed the committed bytes from `git cat-file`, and its Git-blob check passed. Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true, `stop_verified` true (the VM was released) and `log_sequential_complete` true, and the SHA-256 of each executed notebook equals the summary's `executed_sha256`. Default settings, no overrides, in all four runs. Retained evidence: [`execution-evidence/2026-12-08-49e8a1a/`](execution-evidence/2026-12-08-49e8a1a/).

Each comparison is a `difflib` diff of the printed output lines of the two executed notebooks after normalising times, durations, progress-bar states and rates, sizes, pids, timestamps and paths.

| Notebook | Blob | Start (UTC) | Session | Wall | Code cells | Compared with |
|---|---|---|---|---|---|---|
| `chronos_2_forecasting_colab.ipynb` | `b35bfdccc47e230bdb99a5ef79fedc070197b53e` | 04:42:04 | `suite-chronos-49e8a1a-e5c0` | 145.5 s | 21 (14 printed output) | 2026-11-02 default run of `6a5c4ac3` |
| `DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb` | `7c98d3e2d152d869eecebb247869465c550d5b5a` | 04:44:31 | `suite-chronos-49e8a1a-b747` | 477.8 s | 19 (19) | 2026-10-14 run of `d76495c3` (`3629edd`) |
| `DIMER_Philippine_Reef_Heat_Stress_Capstone.ipynb` | `8d66fe325949900d5a168b8d8c2cb3b523329439` | 04:52:30 | `suite-chronos-49e8a1a-0faf` | 391.2 s | 14 (11) | 2026-10-14 run of `7179c5bd` (`56ebffc`) |
| `DIMER_Philippine_Dengue_Forecasting_Capstone.ipynb` | `598fbe52a5ec9a76ea2c18ad837dae3105fd4d3e` | 06:25:33 | `suite-chronos-49e8a1a-519d` | 546.1 s | 9 (8) | 2026-10-12 run of `714070a3` (`6eb5062`) |

**Primary tutorial (blob `b35bfdcc`).** One pass, no restart, 0 errors. Printed by the run (verbatim lines from the executed outputs):

```text
{'verified_files': 3, 'revision': '95a9710e2596287d08352589f42634fa5abdf0a7'}
Chronos-2: {'n': 12, 'mae': 0.3301503153483054, 'rmse': 0.3460319431029174, 'interval_lower_quantile': 0.1, 'interval_upper_quantile': 0.9, 'interval_coverage': 1.0}
Last-value: {'n': 12, 'mae': 5.91665, 'rmse': 6.69291900033162}
Seasonal-naive: {'n': 12, 'mae': 6.0, 'rmse': 6.0}
largest |aux median - (0.5 x target median + 10)|: 0.0
```

Compared with the 2026-11-02 run of `6a5c4ac3` (206 vs 208 normalised lines): every metric line equals. The differing lines are `locked_packages` 54 → 67; the printed `NOTEBOOK_SOURCE` revision `001f8cb` → `725fd65` and `module_sha256` `39e18d89…` → `99669b6d…`; the printed versions `transformers` 4.57.6 → 5.20.2 and `huggingface-hub` 0.36.2 → 1.32.0; and the inline SVG object address. New under transformers 5.20.2 / huggingface-hub 1.32.0: the Hub's unauthenticated-request warning (1 line) and one `Loading weights` progress bar.

**Workshop (blob `7c98d3e2`).** 19/19 code cells, 0 errors. Compared with the 2026-10-14 run of `d76495c3` (254 vs 254 normalised lines): every metric, freeze and forecast line equals (validation macro MAE TiRex-2 2.438, Chronos-2 0.267; test macro MAE 1.164 / 0.175; frozen choice Chronos-2; 37 files in the report). The differing lines are the experiment id; the kernel's `numpy` 2.1.3 → 2.4.6, `packaging` 26.3 → 26.4 and Python 3.13.15 → 3.13.16; the platform kernel `6.6.122+` → `6.6.159+` and free disk; the runtime table's `huggingface-hub` 0.36.2 → 1.32.0 (both runners) and `transformers` 4.57.6 → 5.20.2 (Chronos-2 runner); the load, inference and wall seconds of each model; and the report bundle SHA-256 `fc2655b9e22d…` → `67ef9b5481ae…`. No new output lines.

**Reef capstone (blob `8d66fe32`).** 14/14 code cells, 0 errors, "All mandatory stages completed." Compared with the 2026-10-14 run of `7179c5bd` (257 vs 264 normalised lines): every metric and table line equals. The differing lines are the kernel Python 3.13.15 → 3.13.16, the RAM figures of the stage-start and `still working` heartbeat lines (and how many heartbeats printed), and 5 new `Loading weights` progress bars from transformers 5.20.2.

**Dengue capstone (blob `598fbe52`; autogluon 1.6.3, torch 2.10.0, transformers 5.20.2).** 9/9 code cells, 0 errors; every stage `PASS`, `reload: PASS` (`max_absolute_difference` 0.0), `consume: PASS (32 predictions)`. Compared with the 2026-10-12 run of `714070a3` under autogluon 1.5.0, torch 2.9.1 and transformers 4.57.6 (1,653 vs 1,673 normalised lines). These differences are recorded, not judged:

- Equal to the printed precision: test MAE persistence 59.04807692307692, Mitra + weather 64.79175816486736, Mitra case-only 71.40450682921112, weather difference −6.612748664343753 [−21.475152912462782, 6.441538327715383], and every top-level printed line apart from the ones below.
- 73 printed metric values differ, in the stage outputs of validation (14), test (32), the delay activity (14) and reload (13): the `chronos` metric blocks (for example test MAE 57.696622518392715 → 57.69662226163424, validation MAE 18.628139569209175 → 18.628141687466545) and the interval widths and high-case metrics printed with them. Largest absolute difference 1.17e-05, largest relative difference 7.7e-07.
- Runtime versions printed by the run: `torch` 2.9.1 → 2.10.0, `transformers` 4.57.6 → 5.20.2, `autogluon.tabular` 1.5.0 → 1.6.3; platform kernel `6.6.122+` → `6.6.159+`.
- Derived identifiers change with them: the run identity, each stage's `previous` hash, the SHA-256 of the artifacts that hold the changed values (for example `metrics.json`, `interval_metrics.json`, `predictions.csv`), the bundle SHA-256 `94a08ae3f124…` → `f5e235083d6c…`; the artifact listings print in a different key order; pids and stage seconds differ.
- New output lines: 5 torch `UserWarning`s "In CUDA:0 autocast, but the target dtype is not supported. Disabling autocast." (3 lines each, with the `torch.autocast` source line) and 5 `Loading weights` progress bars.

**Local-path redaction.** Local paths in each `exec.log` were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebooks and run summaries held no local path. Each executed notebook was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-08-49e8a1a/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `chronos_2_forecasting_colab_49e8a1a_colab-cli-t4.ipynb` | `ab7678cc4359bbaed30ea3d85b528c98ea3030649d654428d473b68376480106` | unchanged (no local path) |
| `chronos_2_forecasting_colab_49e8a1a_colab-cli-t4_exec.log` | `60888fe833c46a931e03a788f555de42ee3c42799c185b86c4a37f452394c605` | `c179edd62bb58ba19c49bd6ff8a2c75e677035292aec629f0713f4fa5108af97` (2 local-path replacements) |
| `chronos_2_forecasting_colab_49e8a1a_colab-cli-t4_run_summary.json` | `c628d58fd59ff68a4dca59333888b393939a39e4e33d68d3368635e2c304c7bd` | unchanged (no local path) |
| `DIMER_MultiModel_TimeSeries_Forecasting_Workshop_49e8a1a_colab-cli-t4.ipynb` | `3a8ed8b034db38b8ca4860a222bef47bf63535b1402920d92196d690c7703915` | unchanged (no local path) |
| `DIMER_MultiModel_TimeSeries_Forecasting_Workshop_49e8a1a_colab-cli-t4_exec.log` | `c72e4faef857851061d4138461be4c94732efddecba06f7e9f0851ecdc060f00` | `31dde883895f721f9ff0891241679a52019f15c95eee797387f460da0d800dcd` (2 local-path replacements) |
| `DIMER_MultiModel_TimeSeries_Forecasting_Workshop_49e8a1a_colab-cli-t4_run_summary.json` | `8c958c104302d0452069836f762997fa4b395f5709c28335b7cec3e642265272` | unchanged (no local path) |
| `DIMER_Philippine_Reef_Heat_Stress_Capstone_49e8a1a_colab-cli-t4.ipynb` | `403aa9ce92d8a51e02e740b21c05534c252554c9c3de9d44235ab225f409a42d` | unchanged (no local path) |
| `DIMER_Philippine_Reef_Heat_Stress_Capstone_49e8a1a_colab-cli-t4_exec.log` | `f9fa0e1cfbee263b316a6591eb040a66daf930756ed2be1e18a4bce88ecd2d73` | `0fffd17de48fbb13bd28e81dddb103214e5c23fd4242bf28c92cf0d29be9dff6` (2 local-path replacements) |
| `DIMER_Philippine_Reef_Heat_Stress_Capstone_49e8a1a_colab-cli-t4_run_summary.json` | `b2ca14dd69986b04935f005c652f61134fdd28b6ec034ef25e4e4f0ca575db1b` | unchanged (no local path) |
| `DIMER_Philippine_Dengue_Forecasting_Capstone_49e8a1a_colab-cli-t4.ipynb` | `59699c7bdfe6eb0f372b7e0a3d18fe65252d6b70ebcafca09b8ee71030f6102c` | unchanged (no local path) |
| `DIMER_Philippine_Dengue_Forecasting_Capstone_49e8a1a_colab-cli-t4_exec.log` | `1229a502d77133595973c90a836611ca9981a88a911ad0d19deaf05e4806475f` | `8bc2ed41fdc19020b63b621f776059fe82cb2188894cdeafd00bf92f770beaf3` (2 local-path replacements) |
| `DIMER_Philippine_Dengue_Forecasting_Capstone_49e8a1a_colab-cli-t4_run_summary.json` | `14b342dbc041b8ba43534e09d97695f36b336a8fe5c8649e62cfec74a5d6dd73` | unchanged (no local path) |

Not exercised by these runs: an accepted BYOD input in any notebook (REL12), a DAT20 refusal run of blob `b35bfdcc`, the forms and uploads, a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

## Current status

**Candidate.** On branch `deps/transformers-5.20.2` at `49e8a1a` (the transformers 5.20.2 / huggingface-hub 1.32.0 lock; unpushed, not yet on `main`) the current blobs are `b35bfdcc` (primary tutorial `chronos_2_forecasting_colab.ipynb`), `7c98d3e2` (workshop `DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb`), `8d66fe32` (reef capstone) and `598fbe52` (dengue capstone, which also moved to autogluon 1.6.3 and torch 2.10.0). Each passed its default path on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; exit 0, 0 errors): `b35bfdcc` 21 code cells, 145.5 s, every printed metric equal to the 2026-11-02 run of `6a5c4ac3`; `7c98d3e2` 19 code cells, 477.8 s, every metric equal to the 2026-10-14 run of `d76495c3`; `8d66fe32` 14 code cells, 391.2 s, every metric equal to the 2026-10-14 run of `7179c5bd`; `598fbe52` 9 code cells, 546.1 s, every stage `PASS` and the test MAEs and weather difference equal to the 2026-10-12 run of `714070a3`, with 73 other printed metric values differing by at most 1.17e-05 (listed in "Hosted Colab T4 runs of the transformers 5.20.2 notebooks (2026-12-08)"). No DAT20 refusal run was made of `b35bfdcc`. The hosted runs of earlier blobs, including `6a5c4ac3` (2026-11-02), are history (REL14), as are the `main` blobs `0e3c3a25`, `caacbd5b`, `3c7ec320` and `3f59f202`, which have no hosted run. REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys) stay open for the current blobs, as does every other open gate named in this file.

**Previous status (2026-11-02; history since the transformers 5.20.2 lock, REL14).** The blob `6a5c4ac3` (the current blob on 2026-11-02, `main` at `7d4b947`, after the 2026-11 lock upgrades) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 21 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `chronos_2_forecasting-26`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `f1381e18`, are history for it (REL14). REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys) stay open for this blob. Three other notebooks have their own gates open: the workshop `DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb` (current blob `caacbd5b`, `c1f7363`, the pillow 13 lock upgrade of 2026-11-02), the dengue capstone (current blob `3c7ec320`) and the reef capstone (current blob `3f59f202`), both after the lock upgrades `d77c52d` of 2026-10-31 and `c1f7363`; none has a hosted run yet, and the runs of `d76495c3` (2026-10-14), `714070a3` (2026-10-12) and `7179c5bd` (2026-10-14) are history (REL14).

**History (earlier blob; REL14).** The blob `f1381e18` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `931a880`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (21 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `chronos_2_forecasting-26`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates then were REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).

**History (earlier blob; REL14).** **Tier C wording revision (2026-10-25, branch `fix/chronos-2-forecasting-tier-c-2026-10-25`, code commit `88916d6`).** Markdown, header and metadata only for `tutorials/chronos_2_forecasting_colab.ipynb`: pretraining-overlap statement (DAT9), run-labelled numbers (REL13), use notice, `notebook_kind`, IEEE references and the DIMER Notebook Specification 2.5 declaration. The regenerated notebook blob `d6949e43265f608a43722be717a21ade1faeba08` (PR #29 head `2251ad3`) was then **Candidate**; it passed a Colab CLI sequential execution on a fresh Colab Tesla T4 on 2026-10-25 (21/21 code cells, one pass, no restart, 0 errors, 106.5 s; default path only; see "Colab CLI execution of `2251ad3` (blob `d6949e43`) — 2026-10-25"). Remaining gates then: REL12 (a BYOD run, one input accepted and one refused) and REL2 (a browser run of the interactive journeys). Under REL14 the 2026-10-03 Colab T4 run of `33a2f53` is history for blob `607ba0e5`.

Use the per-notebook, per-blob execution tables above for historical outcomes;
the earlier blanket statement that no clean-runtime execution had been recorded
was stale. The revised multi-model notebook's hosted rerun and full BYOD gate
are **pending** as described above. The registry status remains **Candidate**
until a reviewer confirms a recorded run against the notebook blob under review and
an integrator promotes it; promotion is not performed by the builder. Three facts a reviewer should
weigh for the primary tutorial `chronos_2_forecasting_colab.ipynb`: the 2026-09-14 Kaggle CPU row above executed the
standalone carrier (the seven carried module cells, the real `hf_hub_download` fetch of all three manifest entries and
`load_pinned_model` on the verified snapshot) for blob `e06fea3dcb8d`, but only after a manual restart, so it is not a
one-pass `Run all`; the 2026-10-03 revision below replaces the in-kernel install with the isolated runtime, and its blob
`607ba0e5818d` (commit `33a2f53`) ran the default path in one pass with no restart and no error on a fresh Colab T4
through the Colab CLI (sequential execution, not a browser `Run all`). The primary tutorial stays **Candidate**: the
BYOD positive and negative runs and the Next experiments (Mode D, Section 13) are not yet exercised on a hosted runtime. The earlier repository-installing notebook ran in CI against the real weights at
`95a9710e2596287d08352589f42634fa5abdf0a7`; that evidence predates the standalone carrier and does not transfer to it.


## Maintainer-supplied Colab execution — 2026-09-26

The maintainer reported that this notebook passed an end-to-end Colab run and authorized merging its open PR. The supplied [executed notebook](execution-evidence/2026-09-26/DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb) is preserved byte-for-byte as evidence.

- Reviewed source commit: `9e10f240fd76eb6799eded892776a60ec21539c8`.
- Executed-file SHA-256: `b84f24987b939b073b3147535491c7399a37b9df1d5fe5f4a119b82e2124ac9e`.
- Independently inspected: 19 executed code cells; zero saved error outputs; terminal completion and exports present.
- Configuration/source comparison: STANDARD tier with SAMPLE_DATASET=OPEN_METEO_PH. This is the supported weather sample route, not evidence for the default SYNTHETIC setting. Other code is unchanged.
- Evidence boundary: saved outputs were inspected; execution was not independently repeated. This submission establishes the recorded path, not optional FULL/BYOD paths. Fresh-runtime/restart details beyond the maintainer's explicit prior confirmations are not inferred.

This record supersedes the pending rerun item for the source/configuration above. It does not promote the whole pipeline or close untested optional-path qualification.


## Multi-model forecasting workshop: Notebook Review Framework v1 findings — revision 0.2.0-candidate (2026-09-27)

A review under the Notebook Review Framework v1 examined commit `e13b362` (notebook blob `8d65d164`) and concluded **Needs revision**. It reported six major and four minor findings. The review and its probes are archived in [`reviews/2026-09-27-notebook-review/`](reviews/2026-09-27-notebook-review/). Revision `0.2.0-candidate` (notebook blob `9b13733993da`) addresses every finding.

`tests/test_forecasting_workshop_review_fixes.py` executes the notebook's own cells end to end, with pretrained models replaced by a small fake runner program that has the same command-line and file contract. It uses the notebook's real `run_model`, freeze, test and export cells. All 39 of its tests fail on the reviewed revision and pass on 0.2.0. These are orchestration and contract checks, not model runs.

| Finding | Correction in 0.2.0 | Acceptance check |
|---|---|---|
| **TS-R01** (major): pre-model EDA plotted and summarised the test targets | The test boundary is fixed before any plot. §4.1 plots and summarises only development rows, draws the test interval as an empty band, and fits the z-scores on development rows. The complete series is plotted in §9.2, after scoring | For the synthetic sample, the Open-Meteo sample and BYOD, every plotted timestamp precedes the test start and the summary counts only development rows; the chronological-split check is kept |
| **TS-R02** (major): TiRex received one joint multivariate item, while Chronos and Toto forecast each series independently | One policy, `independent-per-series`: TiRex gets one univariate `TimeseriesType` per series; Chronos keeps `cross_learning=False`; Toto keeps a distinct `series_id` per series. The pinned `toto-2==2.0.0` source confirms that distinct IDs mask cross-series attention. Every runner reports its conditioning, and `run_model` refuses any other report | In-process adapter tests show TiRex receiving one `(1, T)` item per series and Chronos called with `cross_learning=False`. A runner reporting joint groups is refused. Real-model perturbation (below) |
| **TS-R03** (major): numeric-looking IDs passed validation, then broke scoring after a CSV round trip | IDs are read as text from the first read (`dtype=str`, with missing-value parsing limited to `target`). Every runner and the forecast reader do the same. The evaluator rejects a non-text ID instead of repairing it | IDs `001`, `1`, `101` and `A` survive acquisition, requests, forecasts, scoring, the forecast beyond the data, and export; series named `NA` and `null` are kept |
| **TS-R04** (major): the evaluator accepted missing rows or series and crossed or missing quantiles | `validate_forecast_table` requires the exact model × series × timestamp grid with correct steps and origins. It also requires finite values, the point equal to q0.5, and q0.1 ≤ q0.5 ≤ q0.9. Crossing is rejected rather than sorted. The same contract applies to the forecast beyond the data | A missing row, missing series, unexpected series, duplicate, shifted timestamp, renumbered step, non-finite or missing quantile, crossed bounds, median ≠ point, or missing model are each rejected. A complete table keeps its metrics |
| **TS-R05** (major): the freeze did not bind the staged request bytes | The freeze records request-file digests, split boundaries, runner digests, environment pins and signatures, context limits and evaluation rules. §9.1 recomputes all of these from the current files and refuses on any difference, and `run_model` rechecks the input digest immediately before each call. A freeze is never overwritten, and a frozen test runs once | A changed request value or timestamp, runner, seasonal period, environment or context limit each stops §9.1 before any model call. An unchanged re-freeze keeps the file; a second test is refused |
| **TS-R06** (major): a report could contain an earlier run's files | Each run of §1.1 creates `outputs/<experiment ID>/`. Model environments and checkpoints are shared under `work/`, but results are not. The ZIP holds only the current experiment and lists every file in `provenance/inventory.json` | FULL on Open-Meteo with the optional activity, then STANDARD on the synthetic sample: the second report contains no Toto file or activity, and the first report is unchanged. A re-export flags an activity as optional |
| **TS-R07** (minor): "real future" for dates that have already happened | §11 is now "Forecast beyond the supplied dataset", with status "not evaluated: matching future targets were not provided", and it explains prospective forecasting | Status and wording checks; the synthetic forecast starts 2026-01-05 |
| **TS-R08** (minor): macro MAE presented as scale normalisation; the overlay called min–max | Pooled and macro scores are described as target-unit aggregation. Equal pooled and macro MAE on complete grids is explained, skill is the scale-free comparison, and a new `skill_series` count is reported. The overlay is described as z-scores | The complete-grid test asserts pooled MAE = macro MAE; wording checks |
| **TS-R09** (minor): opaque long runs; FULL GPU checked after a 9.8 GB download | §1.2 checks the GPU, its memory and free disk for the tier before any download. Runners print `[stage]` lines, which `run_model` streams along with a 30-second heartbeat and a full log. Toto checks CUDA before staging. Runtime text says the timings compare configurations, not architectures | FULL without a GPU stops in §1.2; stage lines appear during a run; static order check on Toto |
| **TS-R10** (minor): incomplete reproducibility record | The manifest records the notebook file and revision (`0.2.0-candidate`), run controls, parent versions against a tested range (warns, never blocks), each environment's intended pins and the package versions observed in it, device, precision, and request digests | Manifest and freeze content checks |
| Optional: first result before the long install | §5.1 shows both baselines' validation scores immediately; test baselines stay unscored until §9 | The first table holds validation scores only (seasonal naive 3.60, last value 5.53) |

The generator source and the notebook had drifted since `e13b362` because the AI-disclosure edit was made to the notebook only. As a result, `test_generator_parity` failed on `main`. The disclosure now lives in `tools/multimodel_forecasting_workshop_source.py`, and the notebook is regenerated from it, so parity passes again.

### Real-model check of the conditioning fix (CPU, 2026-09-27)

The pinned TiRex-2 runner was executed on CPU with `tirex-2==0.2.1`, `torch==2.8.0+cpu`, `numpy==2.3.3`, `pandas==2.3.3`, `huggingface-hub==0.36.2` and `triton==3.4.0`. It used the real checkpoint at revision `05e5b26d`, fed with the notebook's own request files. TiRex runs on CPU in Colab as well. The script and full results are in [`reviews/2026-09-27-notebook-review/`](reviews/2026-09-27-notebook-review/) (`tirex_cpu_rerun.py`, `tirex_cpu_rerun_0.2.0.json`).

- **Environment fidelity:** the reviewed revision's joint runner reproduced the recorded Colab figures exactly:
  - synthetic validation MAE 3.28 (`A`) and 2.34 (`B`);
  - synthetic test MAE 1.76 and 0.54;
  - Open-Meteo validation skill +0.05, with Manila at −0.09.
- **Perturbation:** only the second series' last 12 context hours were changed.

  | Runner | Change in the unchanged series' q0.5 | Change in the edited series' q0.5 |
  |---|---|---|
  | Joint (reviewed revision) | synthetic `A` 0.54; Open-Meteo Cebu 0.032, Manila 0.035 | 43.1 (synthetic `B`), 25.6 (Davao) |
  | Independent (0.2.0) | **0.0 exactly** for every unchanged series | 43.7 (`B`), 25.5 (Davao) |

  The joint runner let one series change another's forecast. The independent runner does not.
- **TiRex-2 figures after the fix, used in the regenerated sample answers:**

  | Sample | Period | Macro MAE | Macro skill | Coverage | Width |
  |---|---|---|---|---|---|
  | Synthetic | Validation | 2.44 (`A` 2.83, `B` 2.04) | 0.32 | 0.65 | 5.00 |
  | Synthetic | Test | 1.16 (`A` 1.84, `B` 0.49) | 0.70 | 0.94 | 4.63 |
  | Open-Meteo | Validation | 0.53 | +0.085 (Manila +0.004) | 0.75 | 1.73 |
  | Open-Meteo | Test | 0.47 | −0.066 | 0.81 | 1.57 |

  The Chronos-2 input, settings and runner semantics did not change, so its quoted figures are unchanged. The EDA answers now quote development-period statistics.

Code cells changed, so no earlier hosted run describes this revision. **Status: Candidate.** The following exact-revision evidence is required:

- a fresh Colab T4 `STANDARD` run on the synthetic sample;
- a `STANDARD` run on the Open-Meteo sample;
- a `FULL` Open-Meteo run on the intended GPU (this also covers Toto under the new contract);
- a BYOD run with text, numeric and leading-zero IDs through export;
- the corrected rejection paths;
- a sample or tier switch within one session, checking that each report holds only its own experiment;
- the optional activity.

The review's learner-observation recommendation is not addressed by code and remains open.

### Maintainer-supplied Colab execution of revision 0.2.0 — 2026-09-28

The maintainer supplied an executed copy of revision `0.2.0-candidate`. It is preserved byte-for-byte as [evidence](execution-evidence/2026-09-28/DIMER_MultiModel_TimeSeries_Forecasting_Workshop.ipynb).

- **Source:** branch `fix/forecasting-review-findings` at `ff27feb`, notebook blob `9b13733993da`. All 50 cell IDs and sources match exactly.
- **Executed-file SHA-256:** `206cf627caeb8b38f15e16002f2be64fa1291ee897317ef556e105b39a6ec140`.
- **Runtime:** Colab Tesla T4, host Python 3.13.15. Host packages: NumPy 2.1.3, pandas 2.2.3, matplotlib 3.10.0, packaging 26.3, all within the tested range. Free disk was 202 GB.
- **Path:** `STANDARD` tier, `SYNTHETIC` sample, default controls.
- **Execution:** 19 of 19 code cells ran in order, with no error outputs. The completion summary reports revision `0.2.0-candidate`, experiment `20260928T012724Z-3dd52a`, and the status "not evaluated: matching future targets were not provided".
- **Behaviour of the fixes in the saved outputs:**
  - **TS-R01:** EDA summarises only the 144 development rows (means 126.39 and 159.26).
  - **TS-R02:** every runner reports "forecasting 2 series independently", and the conditioning check passed.
  - **TS-R04:** the complete-grid contract passed for all models, and `skill_series` is 2.
  - **TS-R05:** the freeze was followed by a verified test run.
  - **TS-R06:** the report covers only its own experiment folder (36 files, with inventory); its SHA-256 is `f1f54a446c0049dbb26af7f3e8621fbcc44ea117eb7738fdd9b997b0f9082382`.
  - **TS-R07:** the forecast beyond the data covers 2026-01-05.
  - **TS-R09:** stage lines and a heartbeat were printed while the models ran.
  - **Optional improvement:** the early baseline table shows last value 5.53 and seasonal naive 3.60.
- **Results:**

  | Model | Period | Macro MAE (A / B) | Skill | Coverage | Width |
  |---|---|---|---|---|---|
  | TiRex-2 | Validation | 2.438 (2.83 / 2.04) | 0.317 | 0.646 | 5.00 |
  | TiRex-2 | Test | 1.164 (1.84 / 0.49) | 0.702 | 0.9375 | 4.63 |
  | Chronos-2 | Validation | 0.267 (0.29 / 0.25) | 0.924 | 1.00 | 3.87 |
  | Chronos-2 | Test | 0.175 | 0.952 | 1.00 | 1.98 |

  The TiRex-2 figures equal the CPU rerun that regenerated the sample answers, to the displayed precision. The Chronos-2 figures equal the earlier recorded reference.
- **Evidence boundary:** the saved outputs were inspected, but the execution was not repeated independently.

This satisfies the fresh `STANDARD` synthetic item for revision 0.2.0. The following items remain open:

- `STANDARD` on the Open-Meteo sample;
- `FULL` on a GPU;
- BYOD with numeric and leading-zero IDs through export;
- the rejection paths;
- a sample or tier switch within one session;
- the optional activity.

**Status: Candidate.**

### 2026-10-03 uv isolated environment

The workshop's model environments move to the uv isolated environment. Notebook blob `9b13733993da` becomes `ff0389bccd42`.

- Cell 6.1 no longer installs uv into the notebook kernel with pip. It downloads the pinned uv 0.12.15 wheel and checks its size and SHA-256 (the same wheel the dengue capstone uses). It builds each model environment with `uv venv --managed-python --python 3.12.12`, then installs with `uv pip install --require-hashes --only-binary :all:` from a hash-locked lock carried in the cell (`tools/forecasting-workshop-{tirex,chronos,toto}-requirements.lock`). Nothing is installed into the kernel, so Run all needs no restart.
- Direct model pins are unchanged. The locks add exact versions and hashes for every dependency. The model Python moves from "3.12" to the managed CPython 3.12.12.
- The runners' environment drops `PYTHONPATH`, `PYTHONHOME` and `PYTHONSTARTUP` and keeps `MPLBACKEND=Agg`. The freeze and the manifest also record the uv version and each lock's SHA-256.
- User-visible change: the model environments use Linux x86-64 wheels, so the notebook runs on Colab, Kaggle or a Linux x86-64 Jupyter runtime only. Section 1.2 warns, and Section 6.1 stops before any download, on other platforms.
- Local checks only (not clean-runtime evidence): the contract tests, including `tests/test_forecasting_workshop_uv_env.py`, and a `uv pip install --dry-run` of each lock for x86_64-manylinux_2_28 with Python 3.12.
- The comparison reference is the 2026-09-28 Colab T4 run of blob `9b13733993da` above. A hosted T4 re-run of `ff0389bccd42` is pending.

**Status: Candidate.**

### Maintainer-supplied Colab execution of `8cda8d5` — 2026-10-04

The maintainer ran the uv isolated-environment revision in a browser Colab T4 session and supplied the executed copy. It is preserved byte-for-byte as [evidence](execution-evidence/2026-10-04/DIMER_MultiModel_TimeSeries_Forecasting_Workshop_8cda8d5_colab-browser-t4.ipynb).

- **Source:** branch `fix/tsw-uv-2026-10-03` at `8cda8d5`, notebook blob `ff0389bccd42`. All 50 cell IDs, their order and every cell source match the blob exactly; no `# @param` or `# @title` line differs.
- **Executed-file SHA-256:** `a2b349aa4a7452d7348076c1777ddd1c07b2767b77f0a26643aafb8609f0fd30`.
- **Executor:** Google Colab (browser, maintainer-run), Tesla T4. Host Python 3.13.15; NumPy 2.1.3, pandas 2.2.3, matplotlib 3.10.0, packaging 26.3. Free disk 207.5 GB. torch/CUDA versions are not printed by the notebook.
- **Path:** `STANDARD` tier, `SYNTHETIC` sample, default controls; the optional activity was skipped.
- **Execution:** 19 of 19 code cells ran in order (execution counts 1..19), with no error outputs. Section 6.1 printed "uv 0.12.15: downloaded and checked" and built the TiRex-2 and Chronos-2 environments on Python 3.12.12 from the hash-locked wheels; no kernel install and no restart. Experiment `20261003T234232Z-053317`; the report bundle holds 36 files, SHA-256 `aff7efb03c47ff4d540b1be09f291b33d028fcfcfaf9f5a3f0647f04010eee32`.
- **Wall:** not recorded (the saved copy carries no per-cell timing). Runner times printed: validation 59 s / 34 s, test 21 s / 12 s, forecast beyond the data 20 s / 12 s (TiRex-2 / Chronos-2).
- **Results:** every printed metric table (early baselines, validation and test metrics per model and per series, coverage, interval width, pinball losses, and the forecast beyond the data) is identical to the 2026-09-28 Colab T4 run of `9b13733993da`, compared line by line after whitespace normalisation. Test macro MAE: TiRex-2 1.164, Chronos-2 0.175; validation: 2.438 and 0.267. The only differences are the experiment ID and paths, timings, free disk, the bundle digest (which covers the new experiment ID and timings) and the new uv build lines in 6.1.
- **Evidence boundary:** default path only. The saved outputs were inspected; the execution was not repeated independently. The open items listed for revision 0.2.0 above (Open-Meteo sample, `FULL` on GPU, BYOD, rejection paths, sample or tier switch, optional activity) were not exercised by this run.

**Status: Candidate.**

### 2026-10-12 review fixes (TSW2-m1 to m8)

The 2026-10-12 Notebook Review Framework v1 review of blob `ff0389bccd42` (commit `81ab292`) found eight Minor issues, two of them owner decisions. All are fixed in the generator; the notebook blob becomes `d76495c3e0a5`.

- **TSW2-m1 (REL13).** Each sample answer and the Section 10 timings now name the run they quote and say they were not re-run with this revision: synthetic answers and TiRex-2/Chronos-2 timings from the Colab T4 run of `8cda8d5`; Open-Meteo Chronos-2 and baseline figures from the 2026-09-26 run of `9e10f24`; Open-Meteo TiRex-2 figures from `reviews/2026-09-27-notebook-review/tirex_cpu_rerun_0.2.0.json`; Toto timings from the `FULL` run of `4199536`. Cell 1 and Appendix A agree.
- **TSW2-m2 (ENV3).** Section 7.1 prints, per model, the Python, device, precision, torch, model package and other package versions reported by the runner in its own environment; the submission checklist points at it.
- **TSW2-m3 (owner decision: option B, 2026-10-12).** Section 8.1 has a `CHOSEN_MODEL` field (default: the model with the lowest validation macro MAE), with `SELECTION_CRITERION` and `SELECTION_RATIONALE`. The freeze stores the choice, criterion, rationale and validation scores as part of the experiment identity, so changing them after the freeze stops the test. Section 9.1 reports the outcome on this test origin and writes `test/validation_choice_check.json` (see the Codex follow-up below). The choice changes no forecast.
- **TSW2-m4.** The input copy `data/validated_panel_source.csv` is written in Section 3.2 after `validate_panel` passes (same bytes as before), the report's contents (input copy, validation and test truth) are disclosed, and a new control `REPORT_INCLUDES_INPUT_DATA` (default on) leaves the copy out of the report when unticked.
- **TSW2-m5.** BYOD text says only fixed-width steps are supported (calendar months, quarters and years are refused) and that horizons and `SEASON_LENGTH` count the data's own steps; the irregular-frequency message names the fixed-width requirement.
- **TSW2-m6.** Every recovery message says to rerun from Section 1.1 onward.
- **TSW2-m7.** The comparison is described as zero-shot, untuned, at upstream defaults, over whole configurations (device, torch stack, Toto padding); the Open-Meteo coverage answer no longer reads a one-day change as calibration.
- **TSW2-m8 (owner decision: option A, 2026-10-12).** The workshop now declares NOTEBOOK_SPEC 2.5 (header, `metadata.dimer.notebook_spec`, and the spec field in the freeze, manifest and completion summary) with the 2.5 write-up layer: `notebook_kind = "WORKSHOP"`, a Problem statement with use cases, useful outcome and scope boundary (DOC1–DOC4), a Data context (DOC5–DOC8), the canonical use notice before the first code cell (DOC17–DOC21), a What did not work section citing the 2026-09-27 review (DOC9–DOC12), and IEEE References citing Chronos-2, TiRex-2, Toto 2.0 and Open-Meteo (DOC13–DOC16, KND7). The primary tutorial (2.2) and the dengue and reef capstones keep their own declarations.
- **Codex peer review follow-up (CX1–CX9).** The choice check now freezes the selection criterion and, for a hand-picked model, a rationale (`SELECTION_CRITERION`, `SELECTION_RATIONALE`); Section 9.1 reports literally whether the choice had the lowest observed test macro MAE (`chosen_has_lowest_test_macro_mae`, with differences and ties named), checks the frozen criterion where it can be computed, and reports the baselines separately (macro-MAE differences, mean per-series skill with its series count, series with positive skill). The data preview moved from 3.1 to 3.2, after sorting and before the test boundary, so a reverse-ordered BYOD file shows no test values. Recovery text says a restart reuses the same holdout. The test period is described as a later chronological holdout with correlated errors; the freeze text lists only the checks performed (the scoring code is not bound into the identity); the useful-outcome criteria are stated separately; the pretraining claim cites the pinned revisions' Hub commit dates (Chronos-2 2025-10-30, Toto 2.0 2026-06-04, TiRex-2 2026-07-21) and the Open-Meteo dataset manifest gains its source product, coordinates, request and retrieval date (2026-09-26); coverage answers use pinball losses and no longer claim a trend; a limitation notes that a trend-aware seasonal baseline is not tested.
- **Local checks only (not clean-runtime evidence):** the review's acceptance checks fail on `ff0389bccd42` and pass on `d76495c3e0a5`; `tests/test_forecasting_workshop_review_2026_10_12.py`; a stand-in-model run of both blobs' default path gives identical request digests, runner-program sources, sample digest, validation and test metric tables, and 20 of 29 output files byte for byte (input copy, forecasts, metrics); the other 9 carry the experiment ID, timestamps or timings, the freeze also holds the recorded choice, and the experiment manifest records the new control. One file is new: `test/validation_choice_check.json`.
- A hosted T4 re-run of `d76495c3e0a5` (default path, then Open-Meteo, BYOD accept/refuse and `FULL`) is pending.

**Status: Candidate.**

### Colab CLI execution of `3629edd` — 2026-10-14

The default path of the 2026-10-12 review-fix revision ran on a fresh Colab T4 through the Colab CLI. The executed copy is preserved byte-for-byte as [evidence](execution-evidence/2026-10-14/DIMER_MultiModel_TimeSeries_Forecasting_Workshop_3629edd_colab-cli-t4.ipynb), with its [execution log](execution-evidence/2026-10-14/DIMER_MultiModel_TimeSeries_Forecasting_Workshop_3629edd_colab-cli-t4_exec.log) and [run summary](execution-evidence/2026-10-14/DIMER_MultiModel_TimeSeries_Forecasting_Workshop_3629edd_colab-cli-t4_run_summary.json).

- **Source:** PR #28 head `3629edd02f9fb2192a454c04c20909b0f623d86d`, notebook blob `d76495c3e0a5100a54eefb3c64ce61a2d0eebc62`, fetched at that commit and checked against the blob before upload; all 50 cell sources in the executed copy match the blob.
- **Executed-file SHA-256:** `a77c56b28c97bc733c55bfea97ffb8504203701c229d82cf56f873c005156163`.
- **Executor:** Colab CLI 0.7.4, `colab exec -f` on a fresh Colab Tesla T4 session, released after the run. Model environments on uv 0.12.15-managed CPython 3.12.12 (TiRex-2 on CPU, Chronos-2 on CUDA, torch 2.14.0).
- **Path:** `STANDARD` tier, `SYNTHETIC` sample, default controls (`CHOSEN_MODEL` left at its automatic default, `REPORT_INCLUDES_INPUT_DATA` on); the optional activity was skipped.
- **Execution:** 19 of 19 code cells, in order, with no error outputs; 14:21:29–14:27:31 UTC, wall 369.9 s. Experiment `20261014T142133Z-4a813b`; the report bundle holds 37 files (the extra file is the disclosed input copy `data/validated_panel_source.csv`), SHA-256 `fc2655b9e22d45af5184fd8b0985515f43e0df9f4188dcaf51c5997c777b1e02`.
- **Choice check:** the freeze recorded `chosen_model` Chronos-2, criterion "lowest macro MAE", rule "validation macro MAE winner" (validation 2.438 / 0.267). Section 9.1 printed Chronos-2 0.1754 and TiRex-2 1.1644 (+0.9890), "Chronos-2 had the lowest observed macro MAE on this test origin", and separately against the baselines: macro MAE −3.4246 vs seasonal naive, −5.3594 vs last value, mean per-series skill +0.952 with positive skill on 2 of 2 series.
- **Results:** every printed metric table (early baselines, validation and test metrics per model and per series, coverage, interval width, pinball losses) and the forecast beyond the data are identical to the `8cda8d5` run above, compared line by line after whitespace normalisation. The differences are the experiment ID, timings, free disk, the bundle digest and file count, and the lines this revision adds or moves: the `report_includes_input_data` control and input-copy disclosure (TSW2-m4), the model-environment table after 7.1 (TSW2-m2), the recorded choice and the 9.1 choice and baseline printouts (TSW2-m3, Codex follow-up), the data preview now shown in 3.2 after parsing (timestamps print as parsed values), and `notebook_spec` 2.5 (TSW2-m8). This confirms on hosted hardware that default-path computation is unchanged.
- **Evidence boundary:** CLI sequential execution, not a browser `Run all`; forms and uploads were not exercised. Open-Meteo, BYOD accept/refuse, `FULL`, a hand-picked `CHOSEN_MODEL` and the optional activity remain pending.

**Status: Candidate.**

## Philippine reef heat-stress capstone: maintainer-supplied Colab execution — 2026-09-28

Notebook identity is the Git blob of `tutorials/DIMER_Philippine_Reef_Heat_Stress_Capstone.ipynb`.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-28 | `f3c4a1e` / `61fae866df91` | Google Colab, Tesla T4, Python 3.13.15 kernel (isolated environment on uv-managed Python 3.12.13) | Default Run all | not recorded | **INCOMPLETE** — the runtime disconnected during the first stage. The notebook reports no error. |

- **File.** The [executed notebook](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_f3c4a1e.ipynb)
  is preserved byte for byte. SHA-256 `e15148da3bdcc54a92ea62caa34e28690d6e720d43109454ff2202cb7a9d9a3d`.
- **Source match.** The source equals revision `f3c4a1e` except for:
  - the maintainer's title edit, which removes "7" from "DIMER Capstone 7";
  - empty `# @title` lines that Colab inserted in seven collapsed cells. These are not substantive.
- **Executed cells.** Cells `reef-003` to `reef-009` ran, with execution counts 1–5.
  - Setup printed `Isolated Python 3.12.13 dependencies ready (kernel Python 3.13.15)`. This is
    hosted evidence that the R1 interpreter fix works on a Python 3.13 Colab kernel.
  - The embedded NOAA archive verified.
  - `reef-010` (runner assembly and the `prepare` stage) has no execution count or output. No later
    cell ran.
- **Cause.** Not determined from the notebook: a disconnect leaves no traceback in the saved file.
  The same cells ran offline without error from a non-3.12 kernel, with the full hash-locked
  environment on managed Python 3.12.13:
  - setup took 71 s and produced a 6.8 GB environment;
  - `prepare` took 3 s;
  - baselines took 29 s over 299 origins.

  They were also run with Colab's `PYTHONPATH` and inline `MPLBACKEND` set. Colab's runtime log
  would be needed to identify the cause.
- **Follow-up in the next revision.** Every child process now:
  - runs with `PYTHONPATH`, `PYTHONHOME` and `PYTHONSTARTUP` removed and `MPLBACKEND=Agg`;
  - writes a log under `reef_capstone_run/logs/`;
  - echoes progress into the cell, with a heartbeat every 30 s during silent steps.

  A failure shows the log tail. Setup no longer prints a stray `116`.
- **Evidence boundary.** Saved outputs were inspected; the hosted execution was not repeated. No
  model stage ran, so this run is not model or forecast evidence.

**Status: Candidate.** A complete fresh-T4 Run all is still required.

### Maintainer-supplied Colab execution of `2de49e1` — 2026-09-28

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-28 | `2de49e1` / `9a4d35edf291` | Google Colab, Tesla T4, Python 3.13.15 kernel (isolated environment on uv-managed Python 3.12.13) | Default Run all with `USE_BYOD` and `HOTSPOT_SEMANTICS_CONFIRMED` ticked, path empty | about 3 min to the failure | **FAILED** — the 180-day context activity stopped with `ValueError: Crossing quantiles`. |

- **File.** The [executed notebook](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_2de49e1_byod.ipynb)
  is preserved byte for byte. SHA-256 `dcad18fcca01df7a014af9aa782e6527d4021b8e9e90f3a1140d2b792ea6a88d`.
- **Source match.** The source equals `2de49e1` except for:
  - the two BYOD `# @param` toggles;
  - empty `# @title` lines that Colab inserted in collapsed cells. These are not substantive.
- **Executed cells.** Execution counts run 1–9 in order, with no disconnect.

  | Step | Result |
  |---|---|
  | Setup | 80 s for the locked sync |
  | `prepare` | 6 s; the origin table matches the plan |
  | Baselines | 43 s, 299 origins |
  | Validation, real Chronos-2 | 40 s, 115 origins, peak GPU 513,587,712 bytes |
  | `activity` | Failed after origin 25 |

  The stage log and the error were shown in the cell, as the previous revision intended.
- **Cause.** Chronos-2 2.3.1 returns the trained quantile slices without enforcing their order, so a
  small crossing is a model property. The adapter treated it as corrupt output. A CPU probe with the
  pinned weights (`95a9710e…`) over all 115 validation origins found exactly one crossing day:
  - context: 180 days;
  - region: eastern;
  - origin: 2023-05-01;
  - q10 exceeds q50 by 0.000023 °C, with both about −0.0038 °C.

  No 365-day forecast crossed. The CPU probe is not hosted evidence; GPU values can differ slightly.
- **Fixed in the next revision.** Chronos quantiles are sorted before use (monotone rearrangement).
  The point forecast is the rearranged median. The model's unsorted values (`model_q10`–`model_q90`)
  and the crossing size (`quantile_crossing_c`) are kept in every forecast file and checked at reload.
  Stage summaries and `run_summary.json` count crossing days.
- **Not assessed in this run.** Lock, test, scoring tables, outlook, reload, report, BYOD.
- **Evidence boundary.** Saved outputs were inspected; the hosted execution was not repeated.

**Status: Candidate.** A complete fresh-T4 Run all is still required.

### Maintainer-supplied Colab execution of `6ad2ac4` — 2026-09-28

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-28 | `6ad2ac4` / `2675506667d0` | Google Colab, Tesla T4, Python 3.13.15 kernel (isolated environment on uv-managed Python 3.12.13) | Default Run all, notebook unmodified | about 2 min to the disconnect | **INCOMPLETE** — the runtime disconnected at the start of `prepare`. |

- **File.** The [executed notebook](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_6ad2ac4.ipynb)
  is preserved byte for byte. SHA-256 `06008642482e0a196493c28c3c5e8da0c482626cd726f9ceb697096127d0c6f4`.
- **Source match.** The source is identical to `6ad2ac4`. The BYOD toggles were not ticked.
- **Executed cells.** Setup completed: the locked sync took 93 s, and uv no longer warned about
  `--system`. Cells up to `reef-009` ran, with execution counts 1–5. `reef-010` printed
  `[16:17:13] stage prepare started` and nothing after it, not even the first 30 s heartbeat.
- **Pattern.** This matches the `f3c4a1e` run: both disconnected seconds after a fresh 6.8 GB install,
  when the first stage started. The `2de49e1` run passed the same point in 6 s.
- **Offline measurement.** Local, not Colab. A fresh hash-locked install peaked at:
  - 0.14 GB uv resident memory;
  - 0.73 GB total memory in use;
  - 1.5 GB of dirty and writeback page cache.

  `os.sync()` then took 2 s. Neither memory nor the install explains a disconnect on a 12.7 GB
  runtime. A disk-writeback stall on Colab's slower disk is possible but unconfirmed. The cause needs
  Colab's runtime log.
- **Changes in the next revision.**
  - Setup calls `os.sync()` after installing, so the environment is on disk before any stage reads it.
  - Every stage start, every heartbeat and `setup_summary.json` print available RAM, unwritten page
    cache and free disk. A further disconnect will leave the last machine state in the saved notebook.
- **Evidence boundary.** Saved outputs were inspected; the hosted execution was not repeated.

**Status: Candidate.** A complete fresh-T4 Run all is still required.

### Maintainer-supplied Colab execution of `77a116d` — 2026-09-28

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-28 | `77a116d` / `85835a14445b` | Google Colab, Tesla T4, Python 3.13.15 kernel (isolated environment on uv-managed Python 3.12.13) | Default Run all, notebook unmodified | about 2 min to the disconnect | **INCOMPLETE** — the runtime disconnected at the start of `prepare`. |

- **File.** The [executed notebook](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_77a116d.ipynb)
  is preserved byte for byte. SHA-256 `03d7222959a2033340b14aeb6f5d668d4b552cddb781ce55e0c424434e811658`.
- **Source match.** Identical to `77a116d`. The BYOD toggles were not ticked.
- **Executed cells.** Execution counts 1–5 (`reef-003` to `reef-009`). Setup: locked sync 94 s, flush
  1 s, 11.4/12.7 GB RAM available, 195 GB disk free. `reef-010` holds one line and no execution count:
  `[22:03:49] stage prepare started (RAM available 11.6/12.7 GB, unwritten 0.0 GB, disk free 195 GB)`.
- **Reading.** A child that exits non-zero raises `RuntimeError` with its log tail, and a healthy
  `prepare` prints its origin table within 3–6 s. Neither appeared, and neither did the 30 s heartbeat.
  So the kernel's output stopped within about 30 s of launching the child, which points at the Colab
  session rather than the stage. This is an inference: the child's own log did not survive the session.
- **Evidence boundary.** Saved outputs were inspected; the hosted execution was not repeated.

### Kaggle T4 execution of `77a116d` with BYOD — 2026-09-28

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-28 | `77a116d` / `85835a14445b` | Kaggle, Tesla T4 (`kurtvalcorza/dimer-nb2-philippine-reef-heat-stress-capstone` v1), fresh nbclient kernel on Python 3.12.13 | Run all with `USE_BYOD` and `HOTSPOT_SEMANTICS_CONFIRMED` ticked, path empty | 339.4 s | **PASSED** — 14/14 code cells executed in order, no errors. |

- **Files.** Both are preserved byte for byte:
  - the [executed notebook](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_77a116d_kaggle_byod.ipynb),
    SHA-256 `5bba7e4c914fec48350b3e8a6e47133a7dd439bbe9138c74ca371fe770032c6c`;
  - the executor's [run summary](execution-evidence/2026-09-28/DIMER_Philippine_Reef_Heat_Stress_Capstone_77a116d_kaggle_run_summary.json),
    SHA-256 `2bba78f4800efb7f5271d10125bb14f841e847dafa63ff9f9456ccd1565be2d4`.
- **Source match.** The executor fetched the notebook from `raw.githubusercontent.com` at the full
  commit SHA and verified blob `85835a14445bfad8efc0a7df17affe1b21567f36` before running. It then
  changed only the two `# @param` toggle lines (input blob `b50e783e8fd5`). `inspect_run.py` confirms
  that is the only source difference and that cell ids and order are unchanged.
- **Runtime.**
  - Kaggle GPU image `sha256:37c64f7dd9c5…`; Tesla T4, driver 580.159.04; 31.3 GB RAM.
  - The isolated environment reports Python 3.12.13, torch 2.9.1, chronos-forecasting 2.3.1,
    NumPy 2.3.5, pandas 2.3.3 and transformers 4.57.6.
  - The Hugging Face cache was empty at start.
- **Stages.**

  | Stage | Time | Result |
  |---|---|---|
  | Setup | 79 s sync, 8 s flush | Passed |
  | `prepare` | 3 s | Passed. Test/validation origins: 46/23 for central, eastern and northern; 23/23 for southern and western |
  | Baselines | 49 s | Passed; 299 origins |
  | Validation | 34 s model time | Passed; 115 origins, 0 crossing days, peak GPU 0.51 GB |
  | 180-day activity | 24 s model time | Passed; 1 crossing day of 0.000023 °C, rearranged |
  | compare / lock | — | Passed; 365-day context retained |
  | test / score | 39 s / 15 s | Passed; 184 origins, tables A–F printed |
  | future | 9 s | Passed; origin 2026-09-26, 2 regions excluded for missing context |
  | reload / report | 30 s / 24 s | Passed. Fresh-process baseline, DHW and real-model parity held; `reef_evidence.zip` exported (SHA-256 `06e593e41d4c…`) |
  | BYOD | 9 s | Passed. `byod/bae569f03fe0b80f/` holds `forecasts.csv` and `receipt.json` (400 rows, 1 region, unscored) |

- **Headline test result (14-day HotSpot MAE, °C).**

  | Period | Chronos | Persistence | Seasonal |
  |---|---|---|---|
  | Full test | 0.153 | 0.152 | 0.213 |
  | Common 2024 | 0.157 | 0.153 | 0.237 |
  | 2025 (3 regions) | 0.137 | 0.139 | 0.150 |
- **Kaggle-specific observations.**
  - uv reported `Using CPython 3.12.13 interpreter at: /usr/bin/python3`. On this image the kernel's
    Python is already 3.12.13, so the environment was built on it rather than on a downloaded Python.
    The R1 path from a non-3.12 kernel is covered by the Colab runs above, not by this one.
  - Every stage printed `Error in sitecustomize; ... No module named 'wrapt'`. The image's
    `sitecustomize` is visible to an environment built on the image's Python. The message is not a
    notebook error and did not affect any result.
- **Journeys.**

  | Journey | Verdict |
  |---|---|
  | Default Run all, all mandatory stages | **Passed** |
  | Real Chronos-2 validation, activity and test | **Passed** |
  | Fresh-process reload parity | **Passed** |
  | BYOD with the generated example | **Passed** |
  | Entry from a non-3.12 kernel | Not assessed in this run |
  | Repeated Run all in a warm runtime | Not assessed in this run |

- **Evidence boundary.** The Kaggle executor ran the committed bytes; the outputs, run summary and run
  files were inspected. Kaggle is not Colab, so this run does not explain the Colab disconnects.

### Agent-driven Colab T4 execution of `77a116d` (not preserved) — 2026-09-29

Two further Colab T4 attempts were driven cell by cell through the Colab MCP bridge. Each fetched the
committed bytes at the full SHA, verified the blob and ran the cells in the notebook kernel with
`get_ipython().run_cell`.

| Attempt | Setup | `prepare` | Model stages | test / score / future / reload / report |
|---|---|---|---|---|
| First | 87 s | 4 s | Completed | Not observed |
| Second | 82 s | 4 s | Completed | Completed; reload parity held |

Metrics equal the Kaggle run to the printed precision.

In both attempts the bridge went silent at the cell that displays the three figures (`reef-023`), and
the reconnected runtime was a new VM. No executed notebook or run files survived, so these attempts are
recorded as observations, not evidence. They do show `prepare` completing twice on a Colab T4 runtime.

**Status: Candidate.** The `77a116d` Kaggle run is complete hosted evidence for every mandatory stage
and for BYOD. A saved Colab Run all is still needed if the release gate requires Colab.

### Kaggle T4 execution of `d55d51c` with BYOD — 2026-09-29

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-29 | `d55d51c` / `238285bda22a` | Kaggle, Tesla T4 (`kurtvalcorza/dimer-nb2-philippine-reef-heat-stress-capstone` v2), fresh nbclient kernel on Python 3.12.13 | Run all with `USE_BYOD` and `HOTSPOT_SEMANTICS_CONFIRMED` ticked, path empty | 363.8 s | **PASSED** — 14/14 code cells executed in order, no errors. |

- **Files.** Both are preserved byte for byte:
  - the [executed notebook](execution-evidence/2026-09-29/DIMER_Philippine_Reef_Heat_Stress_Capstone_d55d51c_kaggle_byod.ipynb),
    SHA-256 `11c1341f306fb5b32ee5bde6819b0e8f4962ec45bcae6e59617830d56e641946`;
  - the executor's [run summary](execution-evidence/2026-09-29/DIMER_Philippine_Reef_Heat_Stress_Capstone_d55d51c_kaggle_run_summary.json),
    SHA-256 `1c773bdff499f999af8ce135c9c30fa5ba9375ab16622891490c3799b1964a19`.
- **Source match.** The executor fetched the notebook at the full commit SHA and verified blob
  `238285bda22a83a12238b2a0001f96396ea47144`. It then changed only the two `# @param` toggle lines
  (input blob `8fe90c98f4ce`). `inspect_run.py` confirms that is the only source difference and that
  execution counts run 1–14 in order.
- **Runtime.** Same Kaggle GPU image as the `77a116d` run (`sha256:37c64f7dd9c5…`); Tesla T4, driver
  580.159.04. The Hugging Face cache was empty at start.
- **Diagnostics from `d55d51c`, observed working.**
  - `prepare` printed `child pid 149 launched`, `[runner pid 149] imports loaded; stage prepare` and
    `Loaded 76220 regional daily records from the verified archive.`
  - Every stage log opens with `=== attempt started … ===` and closes with `=== exit 0 after … s ===`.
- **Parity with the `77a116d` run.** All model and data outputs are byte-identical to the `77a116d`
  Kaggle run: the baseline, validation, activity and test forecasts, `forecasts.csv`, `metrics.json`,
  `metrics.csv`, `outlook.csv`, the origin manifest, the seasonal reference, `failure_examples.csv`
  and the BYOD forecasts. The files that differ hold only:
  - stage timings;
  - the runner and `reef_runtime.py` digests, which the logging change was expected to alter;
  - checksums and bundle entries derived from those.
- **Journeys.**

  | Journey | Verdict |
  |---|---|
  | Default Run all, all mandatory stages | **Passed** |
  | Real Chronos-2 validation, activity and test | **Passed** (1 activity crossing day of 0.000023 °C, rearranged) |
  | Fresh-process reload parity | **Passed** |
  | BYOD with the generated example | **Passed** (`byod/bae569f03fe0b80f/`) |
  | Stage diagnostics (PID, checkpoints, per-attempt logs) | **Passed** |
  | Entry from a non-3.12 kernel | Not assessed in this run |
  | Repeated Run all in a warm runtime | Not assessed in this run |

- **Evidence boundary.** The Kaggle executor ran the committed bytes; the outputs, run summary and run
  files were inspected and compared with the `77a116d` run. Kaggle is not Colab.

**Status: Candidate.** This is complete hosted evidence for the current head on Kaggle T4. A saved
Colab Run all is still needed if the release gate requires Colab.

### Maintainer-supplied Colab execution of `d55d51c` — 2026-09-29

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-29 | `d55d51c` / `238285bda22a` | Google Colab, Tesla T4, Python 3.13.15 kernel (isolated environment on uv-managed Python 3.12.13) | Default Run all; BYOD toggles not ticked | 84 s locked sync, then 229 s of stages (05:42:39–05:46:28) | **PASSED** — 14/14 code cells executed in order, no errors. |

- **File.** The [executed notebook](execution-evidence/2026-09-29/DIMER_Philippine_Reef_Heat_Stress_Capstone_d55d51c.ipynb)
  is preserved byte for byte. SHA-256 `38155442baac3b3eb42cf8bfd93de8423afeae62e2ed9c974d7238aa9f5e9106`.
- **Source match.** The source equals `d55d51c` except for empty `# @title` lines that Colab inserted at
  the top of seven collapsed cells (`reef-003` to `reef-010`, `reef-016`). They are not substantive. Cell
  ids and order are unchanged, and execution counts run 1–14.
- **Runtime.** Colab `gpuType` T4; 12.7 GB RAM; 195 GB disk free after setup. Setup printed
  `Isolated Python 3.12.13 dependencies ready (kernel Python 3.13.15)`: hosted evidence of the R1
  entry path from a non-3.12 kernel on a complete run.
- **Stages.** Every stage printed its child PID and the runner's `imports loaded` checkpoint.

  | Stage | Time | Result |
  |---|---|---|
  | `prepare` | 7 s | Passed; 76,220 records; origin table as planned |
  | Baselines | 41 s | Passed; 299 origins |
  | Validation | 45 s | Passed; 115 origins, 0 crossing days, peak GPU 0.51 GB |
  | 180-day activity | 21 s | Passed; 1 crossing day of 0.000023 °C, rearranged |
  | compare / lock | — | Passed; 365-day context retained |
  | test / score | 36 s / 14 s | Passed; 184 origins, tables A–F printed |
  | future | 9 s | Passed; origin 2026-09-26, southern and western excluded |
  | reload / report | 28 s / 23 s | Passed; fresh-process baseline, DHW and real-model parity; `reef_evidence.zip` exported |
  | Summary (`reef-023`) | — | Passed; the 14-day table and three figures displayed |

- **Results.** The printed validation and test tables and the primary 14-day summary equal the Kaggle
  runs of `77a116d` and `d55d51c` to the printed precision. The full-test 14-day HotSpot MAE is 0.153
  for Chronos, 0.152 for persistence and 0.213 for seasonal.
- **Figures.** All three figures were inspected: the outlook, the DHW components and the failure
  examples. The outlook title names the frozen origin and the excluded regions. In the Eastern and
  Northern panels the Chronos DHW line lies under the seasonal line, because its forecast HotSpot stays
  near zero; this is model behaviour, not a plotting defect.
- **Journeys.**

  | Journey | Verdict |
  |---|---|
  | Entry from a non-3.12 kernel (R1) | **Passed** |
  | Default Run all, all mandatory stages | **Passed** |
  | Real Chronos-2 validation, activity and test | **Passed** |
  | Fresh-process reload parity | **Passed** |
  | Stage diagnostics (PID and checkpoint lines) | **Passed** |
  | BYOD | Not assessed in this run (toggles not ticked); passed on Kaggle T4 at this head |
  | Export re-run, repeated Run all | Not assessed in this run |

- **Evidence boundary.** Saved outputs were inspected; the hosted execution was not repeated. The
  evidence bundle itself was not supplied, so its contents were not inspected for this run.

**Status: Candidate.** Hosted evidence at `d55d51c` now covers every mandatory stage on both Colab T4 and
Kaggle T4, the R1 entry path on Colab, and BYOD on Kaggle. Promotion is the maintainer's decision.

### Notebook source layout change (2026-10-02)

The generator now writes the carried requirements lock, the two manifests and the base64 NOAA archive
as parenthesised runs of short string pieces (`tools/notebook_carrier.py`) instead of single
`repr` lines; the longest source line fell from 1,387,428 to 1,006 characters. Python joins the
pieces back into identical text, so the carried text is unchanged: `REQUIREMENTS`, `DATA_MANIFEST`,
`MODEL_MANIFEST` and `ARCHIVE_B64` equal the previous notebook's values byte for byte, and the
archive SHA-256 check is the same. Only cells `reef-003` and `reef-005` changed. The notebook blob
changes from `238285bda22a` to `90dfa21f20e2`. Every hosted run recorded above was of blob
`238285bda22a` or earlier; the new blob was re-run on 2026-10-03 (below). Status is unchanged.

### Colab CLI execution of `08b2343` (blob `90dfa21f`) — 2026-10-03

- **File:** [`execution-evidence/2026-10-03/DIMER_Philippine_Reef_Heat_Stress_Capstone_08b2343_colab-cli-t4.ipynb`](execution-evidence/2026-10-03/DIMER_Philippine_Reef_Heat_Stress_Capstone_08b2343_colab-cli-t4.ipynb), SHA-256 `e73ae12586750d3bcafb902bcd1f1232be1e4b2481e95107f6535f2562ad731a`, a byte-for-byte copy of the CLI's output notebook.
- **Executor:** Google Colab CLI 0.7.4 on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`). Code cells ran in order in one kernel; this is not a browser Run all, and the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log. The notebook was downloaded from GitHub at `08b2343` and its git blob checked before the session was created.
- **Result:** **PASSED**: 14/14 code cells, no error output, 331.4 s wall. Default path; no toggles changed.
- **Equivalence:** compared line by line with the 2026-09-29 Colab run of `d55d51c` (blob `238285bda22a`) after removing clock times, RAM and disk readings and durations: 233 lines each; the only differences are the install flush time (1 s vs 0 s) and the order of two interleaved `validation` progress lines. Origins, rows, metrics and stage results are identical, so the carrier split changed no runtime behaviour.
- **Boundary:** saved outputs were inspected; BYOD and the optional semantics toggle were not exercised. Status remains Candidate.


### Notebook Review Framework v1 findings — 2026-10-12 fixes

The review of blob `90dfa21f` (revision `81ab292`) found eight Minors (REEF-m1 to REEF-m8), two Suggestions
and one owner decision (REEF-m4). The corrections are listed in [reef-review-fixes.md](reef-review-fixes.md#2026-10-12-review-notebook-review-framework-v1-reef-m1-to-reef-m8);
REEF-m4 was then resolved by the owner as option A: a bounded, validation-only `ACTIVITY_CONTEXT_DAYS`
setting (90/180/270, default 180) recorded in the lock and never passed to the 365-day test. **The recorded
hosted T4 runs above cover the previous design** (a fixed 180-day activity); none exercises the new setting. A peer review of that fix (CX1 to CX7) withdrew a
0.01 °C equivalence rule, aligned table F with the equal-region primary outcome and added estimand labels, a
paired event table and quantile explanations; no earlier computed number changed. The notebook blob changes, so every hosted run recorded
above is of an earlier blob (REL14). Local checks are CPU-only with a model double and are not clean-runtime
evidence. Needed before release: a Colab CLI T4 run of the new blob, a browser BYOD run with one valid and one
invalid CSV (REL12), and maintainer review. Status remains Candidate.

### Colab CLI execution of `56ebffc` (blob `7179c5bd`) — 2026-10-14

The default path of the 2026-10-12 review-fix revision (REEF-m1 to m8, REEF-m4 option A, peer-review fixes CX1 to CX7) ran on a fresh Colab T4 through the Colab CLI. The executed copy is preserved byte-for-byte as [evidence](execution-evidence/2026-10-14/DIMER_Philippine_Reef_Heat_Stress_Capstone_56ebffc_colab-cli-t4.ipynb), with its [execution log](execution-evidence/2026-10-14/DIMER_Philippine_Reef_Heat_Stress_Capstone_56ebffc_colab-cli-t4_exec.log) and [run summary](execution-evidence/2026-10-14/DIMER_Philippine_Reef_Heat_Stress_Capstone_56ebffc_colab-cli-t4_run_summary.json).

- **Source:** PR #27 head `56ebffcf05d2b9fb4470918e5e865a14004d21d2`, notebook blob `7179c5bda1ac8c484013d6376404a621ef85f17a`, fetched at that commit and checked against the blob before upload; all 28 cell sources in the executed copy match the blob.
- **Executed-file SHA-256:** `364f1f6967a52b970986007bcea1ca32dae4e07f678c81d93b8b349cb9c4a5f0`.
- **Executor:** Colab CLI 0.7.4, `colab exec -f` on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite`, released after the run. The CLI records no execution counts; order is evidenced by its `Executing cell k/N` log. Isolated hash-locked environment on uv-managed CPython 3.12.13 (kernel Python 3.13), installed in 74 s.
- **Path:** default; `ACTIVITY_CONTEXT_DAYS` left at 180, `USE_BYOD` and `HOTSPOT_SEMANTICS_CONFIRMED` off.
- **Execution:** 14 of 14 code cells, in order, with no error outputs (`reef-007` to `reef-009` print nothing); 14:47:16–14:52:06 UTC, wall 333.1 s. Baselines 299/299 origins, validation 115/115 and activity 115/115 (`context_days` 180) complete; the lock printed "365-day context retained. Test settings locked."; test Chronos forecast days: 0 with crossing quantiles, 141 with a negative median clipped to 0, of 5152; the notebook ended with "All mandatory stages completed." and `reef_evidence.zip`.
- **Results:** compared line by line with the 2026-09-29 Colab run of `d55d51c` after removing clock times, RAM and disk readings, durations and progress lines. Every computed value is identical: the validation comparison (including the 180-day activity arm, now the default of the new setting) and tables A, B and F. The differences are the lines this revision adds or relabels: the validation sentence about test records (CX3); estimand headers in table A (HotSpot MAE over leads 1 to the horizon, DHW MAE at the endpoint lead, target records); the quantile explanation with crossing and clipping counts; the new paired DHW threshold-event table; and table F's `equal_region_difference` column (CX2), which matches table A (full test vs seasonal −0.060 = 0.153 − 0.213) while `pooled_mean_difference` keeps the earlier pooled value (−0.055). No output says "indistinguishable" (CX1).
- **Evidence boundary:** CLI sequential execution, not a browser `Run all`; forms and uploads were not exercised. The 90- and 270-day settings, the BYOD accept/refuse run (REL12) and the semantics toggle remain pending.

**Status: Candidate.**

## Primary tutorial: Notebook Review Framework v1 findings — row 11 fixes (2026-10-03)

The review of `chronos_2_forecasting_colab.ipynb` at `d661102` (blob `e06fea3d`, PR #24) concluded **Needs revision**
with three major and five minor findings (CHR-M1..M3, CHR-m1..m5). The fixes are in the generator
(`tools/build_notebook.py` /2.1, `tools/notebook_template.py`); the notebook is regenerated, never hand-edited, and
`src/` is unchanged. Status remains **Candidate**.

| Finding | Correction |
|---|---|
| CHR-M1 (major): `Run all` needed a manual restart after the in-kernel install; the record called it a clean pass | The fleet uv isolated runtime (pinned `uv` 0.12.15 wheel, managed CPython 3.12.12, hash-locked `tutorials/requirements-colab.lock.txt`, `--require-hashes --only-binary :all:`), every later cell routed to one worker there; Linux x86_64 runtimes only. The 2026-09-14 row now records the restart |
| CHR-M2 (major): changing `PREDICTION_LENGTH` also shrank the context; "toward 1,024" was infeasible; no Mode D comparison | Section 5 states the coupling and the feasible range (1–93, seasonal comparator up to 72); the Section 11 activity forecasts several horizons from one cut-off with `context_length=FIXED_CONTEXT`; Mode D scores runs with and without covariates against the formula's true future |
| CHR-M3 (major): `GUIDED` without a guided layer | Audience, how to use, roadmap, Input → Model → Output, glossary, predictions, What to notice, sample answers, troubleshooting, conclusion template; Infrastructure titles and collapsed setup and carried cells; duplicated sentence removed |
| CHR-m1 (minor): degenerate baselines unexplained | Section 7 explains the exact 6.0 (24 × 0.25 trend) and why coverage 1.0 on 12 noiseless points says nothing about calibration |
| CHR-m2 (minor): BYOD friction | `BYOD_PATH`, `ID_COLUMN`, `TIMESTAMP_COLUMN`, `TARGET_COLUMN` fields; a UTF-8 message; a missing-column message naming the fields; Mode C never overwrites a user column |
| CHR-m3 (minor): no real-future path | Optional Section 13 forecasts from the full history (verdict `not-measurable`) |
| CHR-m4 (minor): partial, stale Mode D exports | `outputs/chronos_covariate_provenance.json`, referenced from the result JSON's `learner_runs`; optional sections remove their files when off |
| CHR-m5 (minor): spec versions and status text disagreed | This file, `STATUS.md`, `README.md` and `tutorials/README.md` name Specification 2.2 for this notebook; the current-status paragraph cites the recorded run |

**Local verification (not clean-runtime evidence).** Windows, CPU, repository `.venv` (torch 2.11.0+cpu, not the locked
2.14.0), the pinned `model.safetensors` hard-linked into a scratch directory and the two small files fetched by the
notebook from the Hub; every code cell executed verbatim from the regenerated notebook with
`DIMER_NOTEBOOK_CI_PREINSTALLED=1` (the Linux-only isolated install and the routing are skipped, as in the CI executor).
Default path 21/21 code cells; metrics equal the earlier record (Chronos-2 MAE 0.33015 / RMSE 0.34603, last-value
5.91665 / 6.69292, seasonal-naive 6.0 / 6.0, coverage 1.0). Section 11 at a fixed context of 48: MAE 0.269 / 0.569 / 2.694
at 12 / 24 / 48 steps. Mode D: MAE 2.458 with covariates, 9.600 without. Section 13: first forecast one hour after the
last input, verdict `not-measurable`. BYOD with its own column names, a UTF-16 file, an existing `target_aux` column and a
missing path behave as described above. `tests/test_chronos_2_forecasting_colab_review_fixes.py` covers these journeys
with a stand-in model.

**Before release:** a hosted Colab (T4 or CPU) `Run all` of the regenerated blob in **one pass** from a fresh runtime
with an empty cache, recorded in the table above with its blob id; then the BYOD positive and negative runs and each Next
experiment as written.

The first hosted attempt, at `f9e605e`, stopped in the model-loading cell (`ValueError: google.colab.__spec__ is None`
from the isolated worker's `google.colab` stubs); `33a2f53` gives those stubs a module spec (CHR-M1 follow-up). The
notebook blob changed from that attempt's to `607ba0e5818d`; `src/` and the carried modules are unchanged.

### Colab CLI execution of `33a2f53` (blob `607ba0e5`) — 2026-10-03

- **Files** (byte-for-byte copies of the CLI's output, in `execution-evidence/2026-10-03/`):
  - [`chronos_2_forecasting_colab_33a2f53_colab-cli-t4.ipynb`](execution-evidence/2026-10-03/chronos_2_forecasting_colab_33a2f53_colab-cli-t4.ipynb), SHA-256 `4febd967d8df031f7ba1dd724019239247cdf81caa5dbb093b85fefc541039e2` (executed notebook)
  - [`chronos_2_forecasting_colab_33a2f53_colab-cli-t4_exec.log`](execution-evidence/2026-10-03/chronos_2_forecasting_colab_33a2f53_colab-cli-t4_exec.log), SHA-256 `0ea22d29804eb29887bf79b2f8678107ecdb305ea8f45fdd99890aba9b92c960`
  - [`chronos_2_forecasting_colab_33a2f53_colab-cli-t4_run_summary.json`](execution-evidence/2026-10-03/chronos_2_forecasting_colab_33a2f53_colab-cli-t4_run_summary.json), SHA-256 `44069ef1d9af635affe4b9225c8e6dd08ea7203f4a98b774bfe06a62c956d49d`
- **Executor:** Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4, through the workspace
  `colab-cli-serial-test-suite` (`colab new --gpu T4`, `colab exec -f`, `colab stop`). The notebook was downloaded
  from GitHub at `33a2f53c695589969fc028f093569943a80200e2` and its git blob `607ba0e5818d62bcc7d60e62305a53647c7f7e5e`
  checked before the session was created. Code cells ran in order in one kernel; this is not a browser `Run all`, the CLI
  records no execution counts, and order is evidenced by the `Executing cell k/21` lines in `exec.log`. The executed
  notebook's 21 code-cell sources equal the commit's.
- **Path:** default settings only (`USE_BYOD = False`, `PREDICTION_LENGTH = 12`, `HORIZONS = "12, 24, 48"`,
  `FIXED_CONTEXT = 48`, `RUN_COVARIATE_DEMO = False`, `FORECAST_FUTURE = False`); clean runtime, empty model cache.
- **Outcome:** **one pass, no restart, 0 errors** — 21/21 code cells, 235.7 s wall (session start to stop). The seven
  carried module cells print nothing by design; every other cell produced output.
- **Runtime:** kernel Python 3.13.15; isolated environment Python 3.12.12 with 54 locked packages (built in 53 s), torch
  2.14.0+cu130, transformers 4.57.6, chronos-forecasting 2.3.1, numpy 2.5.3, pandas 3.0.5; CUDA available.
- **Observed stages:** `NOTEBOOK_SOURCE.repository_revision` `f9e605e` equals `metadata.dimer.generated_from.revision`
  (module SHA-256 `39e18d89…`); `amazon/chronos-2` at `95a9710e2596287d08352589f42634fa5abdf0a7` fetched (README.md,
  config.json, model.safetensors; 477,931,570 bytes), 3 files verified, loaded on `cuda:0` from the local snapshot;
  synthetic sample SHA-256 `eff96b1a…c7f7` (96 rows), 84 history rows, holdout 12; `effective_context_length` 84,
  `effective_prediction_length` 12, q0.1/q0.5/q0.9 present.
- **Metrics printed:** Chronos-2 MAE 0.33015 / RMSE 0.34603 / interval coverage 1.0; last-value MAE 5.91665 / RMSE
  6.69292; seasonal-naive 6.0 / 6.0; pinball q0.1 0.13765, q0.5 0.16508, q0.9 0.03652. Mode C: targets `target` and
  `target_aux`, largest |aux − (0.5 × target + 10)| 0.0. Section 11 at fixed context 48: MAE 0.269 / 0.569 / 2.694 at
  12 / 24 / 48 steps (last-value 6.569 / 4.668 / 7.153). These equal the local CPU verification above.
- **Outputs written:** 9 files in `outputs/` — the input manifest, the evaluation report, the SVG and the six exports
  named in procedure step 5.
- **Not exercised:** BYOD (positive and negative), Mode D (`RUN_COVARIATE_DEMO`), Section 13 (`FORECAST_FUTURE`), the
  form and upload widgets (the CLI renders no forms). Status remains **Candidate**.
### Colab CLI execution of `2251ad3` (blob `d6949e43`) — 2026-10-25

- **Files** (copies of the CLI's output in `execution-evidence/2026-10-25/`, local run directory redacted to `<local-run-dir>`; the executed
  notebook was checked against `run_summary.json`'s `executed_sha256` before any edit):
  - [`chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default.ipynb`](execution-evidence/2026-10-25/chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default.ipynb), SHA-256 captured `8bcd331da40043040f14231ce9bfd4ac2bd91b513025d0c62efcfb26a2b14cf4` (committed unchanged, no local path)
  - [`chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default_exec.log`](execution-evidence/2026-10-25/chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default_exec.log), SHA-256 captured `68ab28e1d7f6faab540d2b79cea8c6765cbb30f70d01b6282cebcca9c90b5bb5`, committed `c0a902e2f3e48c51d11986a59fab6025b2991ab6aa4144b6e664aa18091b2545` (2 local-path replacements)
  - [`chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default_run_summary.json`](execution-evidence/2026-10-25/chronos_2_forecasting_colab_2251ad3_colab-cli-t4_default_run_summary.json), SHA-256 captured `985c260e7b86657b3709a27995d6a1991d9d7f63083ff4441b30e60390d1bcc5` (committed unchanged, no local path)
- **Executor:** Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-chronos-2251ad3-e5c0`), PR #29 head
  `2251ad3e4fc76c598c3efaf02b22d2da3d6449d6`; the notebook fetched at that commit with git blob
  `d6949e43265f608a43722be717a21ade1faeba08` checked before the session was created; input notebook unchanged. Not a browser `Run all`;
  order is evidenced by the `Executing cell k/21` lines in `exec.log`.
- **Path:** default settings only (`USE_BYOD = False`, `PREDICTION_LENGTH = 12`, `HORIZONS = "12, 24, 48"`, `FIXED_CONTEXT = 48`,
  `RUN_COVARIATE_DEMO = False`, `FORECAST_FUTURE = False`).
- **Outcome:** **one pass, no restart, 0 errors** — 21/21 code cells, 106.5 s wall, verdict PASS.
- **Observed stages:** `NOTEBOOK_SOURCE.repository_revision` `0064a13`; `amazon/chronos-2` at `95a9710e2596287d08352589f42634fa5abdf0a7`
  fetched (3 files, 477,931,570 bytes) and loaded on `cuda:0` from the local snapshot; runtime Python 3.12.12, chronos-forecasting 2.3.1,
  torch 2.14.0, transformers 4.57.6; synthetic sample SHA-256 `eff96b1a…c7f7`, 84 history rows, holdout 12; input manifest `accepted`
  with the probe `rejected`; Mode C largest |aux median − (0.5 × target median + 10)| 0.0.
- **Metrics printed:** Chronos-2 MAE 0.33015 / RMSE 0.34603 / interval coverage 1.0; last-value MAE 5.91665 / RMSE 6.69292;
  seasonal-naive 6.0 / 6.0; verdict `sample-sanity`. Section 11 at fixed context 48: MAE 0.269 / 0.569 / 2.694 at 12 / 24 / 48 steps
  (last-value 6.569 / 4.668 / 7.153), coverage 1.0. These equal the `33a2f53` run and the numbers the notebook's prose quotes; the
  optional covariate demo was not run.

