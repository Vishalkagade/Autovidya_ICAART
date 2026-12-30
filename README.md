# AutoVidya: supplementary material

Code and records for the paper *AutoVidya: Auditable Cross-Domain Architectural
Synthesis with LLM Research Agents*, ICAART 2027.

Vishal Kagade, Annika Stiehl, Christoph Saad and Stefan Geisselsoeder,
Ansbach University of Applied Sciences, Ansbach, Germany.

The folder holds the harness, the adapter, the protocol text and the records of
the eleven experiments reported in the paper. Every number in the paper can be
traced to a file here.

## What is where

**The protocol, code and text**

| In the paper | In this folder |
|---|---|
| The protocol text that drives the agent (Section 4) | `program.md`, with the model-specific part in `adapters/yolo26n_visdrone_scratch/program.md` |
| The core, frozen for the whole trajectory. Adapter interface, the checks of Section 3.2, record schemas (Sections 3.5 and 4) | `core/adapter.py`, `core/discipline/`, `core/schemas/` |
| The adapter for YOLO26n on VisDrone. Model build, mechanism modules, controls, insertion sites (Sections 4 and 5) | `adapters/yolo26n_visdrone_scratch/` |
| Resumable pipeline, health check, dry run, smoke test (Section 4) | `scripts/` |
| The frozen evaluation set of 2,158 images, as sha256 fingerprints of the locked lists, and the script that renders the lists (Section 5.1) | `visdrone_manifest.json`, `setup/create_visdrone_lists.py` |

In `core/discipline/`, `p0_baseline_diagnostic.py` is rule 1, `p9_matched_control.py` is
rule 5, `p10_stats_gate.py` is rule 6 and `p11_replication.py` is rule 7.

**The records of the case study**

| In the paper | In this folder |
|---|---|
| One record per experiment, exp000 (the baseline) to exp011 (Tables 2 and 3, Section 6) | `trajectory/experiments/` |
| Calibration, noise floor and baseline diagnosis (rule 1, Section 5.1) | `trajectory/profiles/` |
| Scoreboard, cost log and insights (Section 3.5) | `trajectory/index.json`, `trajectory/cost_log.csv`, `trajectory/insights.md`, `trajectory/inherited_v5_scientific.md` |
| For each experiment, the preregistration, the tournament, the driver, the classify script and the state file of every check (Sections 3.2 and 3.3) | `trajectory/scratch/expNNN/` |
| The Pascal VOC check, passed (Section 5.4) | `trajectory/scratch/confirm_voc/` |
| The SKU-110K check, not passed (Section 5.4). `bandgate` is experiment 011 and `mech` is the full stride-4 level of experiment 001 | `trajectory/scratch/confirm_sku/` |
| Training curves and settings of every run | `runs_visdrone/`, `runs_voc/` |
| One commit per experiment, with the verdict in the message (Section 3.5) | `COMMITS.txt` |

## How a verdict is derived again

Each experiment folder has a `classify.py`. It reads the state files of that
experiment and of the baseline, runs the checks of `core/discipline/`, and
writes the experiment record. For example:

```bash
python trajectory/scratch/exp011/classify.py --help
```

`scripts/smoke_test.py` checks that the core, the adapter and the schemas
agree with the verdict vocabulary of `program.md`.

## What is not included

- Absolute paths and identifiers. Placeholders: `<REPO>` is this folder,
  `<DATASET_ROOT>` is the root of the VisDrone, VOC and SKU-110K data, `<CLUSTER_DATASET_ROOT>`
  and `<CLUSTER_PATH>` are the cluster paths of the predecessor trajectory,
  `<AUTHOR>`, `<EMAIL>` and `<INSTITUTION>` replace author details.
- Model weights (about 740 MB). The training settings and curves of every run
  are kept in `runs_visdrone/` and `runs_voc/`.
- Training logs and the rendered dataset lists. The lists are reproduced by
  `setup/create_visdrone_lists.py` from a VisDrone copy, and their sha256
  fingerprints in `visdrone_manifest.json` let a reader check the result.

## Requirements

Python 3.12, PyTorch and the Ultralytics package that provides YOLO26. All
runs in the paper used one NVIDIA RTX 4090. `trajectory/cost_log.csv` gives
the GPU hours of every stage. The
baseline and the eleven experiments used 98 GPU hours (Table 2). The other rows are
the baseline on the sealed seeds (`exp000`) and the checks on Pascal VOC and SKU-110K. The
three stages of experiment 006 appear twice in the log and count once.
