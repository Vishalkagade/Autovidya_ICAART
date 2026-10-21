# AutoVidya: supplementary material

Code and records for the paper *AutoVidya: Auditable Cross-Domain Architectural
Synthesis with LLM Research Agents*. Anonymised for double-blind review.

The folder holds the harness, the adapter, the protocol text and the records of
the eleven experiments reported in the paper. Every number in the paper can be
traced to a file here.

## Map from the paper to the files

| Paper | Files |
|---|---|
| Protocol text, the agent's system prompt (Section 4) | `program.md`, `adapters/yolo26n_visdrone_scratch/program.md` |
| Frozen core: verdict logic, statistical tests, schemas (Sections 3.5 and 4) | `core/adapter.py` (adapter interface), `core/discipline/` (rules 1, 5, 6 and 7 of Section 3.2), `core/schemas/` |
| Adapter, mechanism modules, controls, sites (Sections 4 and 5) | `adapters/yolo26n_visdrone_scratch/` |
| Resumable pipeline, health check, dry run and smoke test (Section 4) | `scripts/pipeline.sh`, `scripts/pipeline_local.sh`, `scripts/watchdog.sh`, `scripts/smoke_test.py` |
| Frozen evaluation set, 2,158 images (Section 5.1) | `visdrone_manifest.json` (sha256 of the locked lists), `setup/create_visdrone_lists.py` (renders them) |
| Experiment records, one per experiment (Tables 3 and 4, Section 6) | `trajectory/experiments/exp000.json` to `exp011.json` |
| Calibration, noise floor and baseline diagnosis (rule 1, Section 5.1) | `trajectory/profiles/calibration.json`, `trajectory/profiles/baseline.json` |
| Scoreboard, cost log, insights (Section 3.5) | `trajectory/index.json`, `trajectory/cost_log.csv`, `trajectory/insights.md`, `trajectory/inherited_v5_scientific.md` |
| Preregistration, tournaments, pre-training checks, per-image tests, controls, sealed seeds (Sections 3.2 and 3.3) | `trajectory/scratch/expNNN/prereg.json`, `tournament.md`, `driver.py`, `classify.py`, `state/*.json` |
| Pascal VOC check (Section 5.4) | `trajectory/scratch/confirm_voc/` |
| Learning curves and training settings of every run | `runs_visdrone/*/results.csv`, `runs_visdrone/*/args.yaml`, `runs_voc/*/` |
| Commit per experiment with the verdict in the message (Section 3.5) | `COMMITS.txt` |

`exp000` is the baseline calibration. `exp001` to `exp011` are the eleven
experiments of Table 3.

## How a verdict is derived again

Each experiment folder has a `classify.py`. It reads the state files of that
experiment and of the baseline, runs the checks of `core/discipline/`, and
writes the experiment record. For example:

```bash
python trajectory/scratch/exp011/classify.py --help
```

`scripts/smoke_test.py` checks that the core, the adapter and the schemas
agree with the verdict vocabulary of `program.md`.

## What was removed for review

- Absolute paths and identifiers. Placeholders: `<REPO>` is this folder,
  `<DATASET_ROOT>` is the VisDrone and VOC data root, `<CLUSTER_DATASET_ROOT>`
  and `<CLUSTER_PATH>` are the cluster paths of the predecessor trajectory,
  `<AUTHOR>`, `<EMAIL>` and `<INSTITUTION>` replace author details.
- Model weights (about 740 MB). The training settings and curves of every run
  are kept in `runs_visdrone/` and `runs_voc/`.
- Training logs and the rendered dataset lists. The lists are reproduced by
  `setup/create_visdrone_lists.py` from a VisDrone copy, and their sha256
  fingerprints in `visdrone_manifest.json` let a reader check the result.
- Work after the eleven experiments (refinement of the Winner), which the
  paper does not report.

## Requirements

Python 3.12, PyTorch and the Ultralytics package that provides YOLO26. All
runs in the paper used one NVIDIA RTX 4090. `trajectory/cost_log.csv` gives
the GPU hours of every stage. The log ends with the Pascal VOC check and sums
to the 125 GPU hours stated in the paper.
