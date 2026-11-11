# ICS-DER: reference-robust evaluation of technique and mitigation recommendations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24127121.svg)](https://doi.org/10.5281/zenodo.24127121)

Archived release v1.0: https://doi.org/10.5281/zenodo.24127121 (all versions: https://doi.org/10.5281/zenodo.24127120).

Code, frozen rules, reference mappings and saved per-run outputs for the article

> **Reliability of Technique and Mitigation Recommendations from Industrial Network Anomalies:
> A Reference-Robust Evaluation on Two Laboratory Datasets** (submitted to the *Journal of Cybersecurity and Privacy*, MDPI).

The archive covers only the evaluated **anomaly → recommendation** branch: a per-capture-point autoencoder
calibrated on local normal traffic, frozen evidence rules over reconstruction residuals (v1), frozen MITRE
ATT&CK for ICS 19.2 retrieval, and the retrospective evaluation (four reference mappings, P≤5 / P@5 / nDCG@5,
reference intervals, ranking stability index, Lemma 1 check, ten-seed and 99th-percentile reruns).
It contains no data from any industrial partner's infrastructure; all inputs are public laboratory datasets.

## Contents

| Path | What |
|---|---|
| `src/icsder/` | Pipeline: flow generator (`flowgen.py`, equivalent to ICSFlowGenerator), CIC labelling (`label_cic.py`), loaders/features (`exp04_cross_dataset.py`, `context.py`), detector (`detectors.py`), rules and retrieval (`exp05_unknown_attacks.py`, `recommend.py`), main experiment (`exp05c_autoencoder_explain.py`), detector context (`exp06_detector_baselines.py`), revision analyses (`jcp_task1.py`, `jcp_task2.py`, `jcp_task2_analyze.py`), table printer (`tables.py`) |
| `kb/` | `evidence_rules_v1.yaml` (frozen rules, Table 1; `v0` = before the two documented changes), `class_mapping.yaml` (original mapping), `attack_ics.json` (knowledge base built from the frozen STIX 19.2) |
| `results/revision/all_mappings.csv` | All four reference mappings (original, alternative, lenient, direction-aware), Table 2 |
| `manuscript_checks/` | Scripts that produced the revision tables from the saved outputs |
| `results/` | Saved per-run outputs and every CSV cited in the article (`*.csv.gz` = compressed) |
| `scripts/` | `fetch_attack_stix.sh` (frozen ATT&CK download + SHA-256 check), `unpack_outputs.py` |
| `tests/` | Metric/Lemma 1/regression tests; `test_flowgen_equivalence.py` compares `flowgen.py` with the upstream tool |

CSV files cited in the text: `results/revision/all_mappings.csv`, `results/minor_revision/leave_class_out.csv`,
`results/revision/rule_sensitivity.csv`, `results/round3/classifier_output_distribution.csv`,
`results/revision/rank_metrics_macro.csv`, `results/minor_revision/frozen_subtechnique_verification.csv`.

## Installation

Python 3.13 (tested with 3.13.0 on macOS arm64).

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -p "test_metrics.py"
```

## Reproduce each table from the saved outputs (no data download, no model fitting)

```sh
.venv/bin/python -m src.icsder.tables 4      # any of 1-13
.venv/bin/python -m src.icsder.tables all
```

| Table | Source in `results/` |
|---|---|
| 1 Frozen rules | `kb/evidence_rules_v1.yaml` |
| 2 Reference mappings | `revision/all_mappings.csv` |
| 3 Detection context | `tables/exp06_detector_baselines_runs.csv` |
| 4 Original-reference agreement | `revision/rank_metrics_macro.csv` |
| 5 Class support | `revision/rank_metrics_alerts.csv.gz`, `revision/episode_coverage.csv` |
| 6 Episode coverage | `revision/episode_coverage.csv` |
| 7 Reference sensitivity | `jcp_revision/task1_extended.csv` |
| 8 Paired effects | `minor_revision/hierarchical_effects.csv` |
| 9 False alerts | `revision/false_alert_diagnostics.csv` |
| 10 One-second window | `minor_revision/window_1s_macro.csv`, `round3/window_common_classes.csv` |
| 11 Reference intervals | `jcp_revision/task1_table11.csv` |
| 12 Ranking stability index | `jcp_revision/task1_rsi.csv` |
| 13 Ten seeds / 99th percentile | `jcp_revision/task2_reruns.csv` |

Recompute Tables 7, 11, 12 from the saved per-alert lists (seconds): `.venv/bin/python -m src.icsder.jcp_task1`.
Recompute Table 13 from the archived rerun outputs: `.venv/bin/python -m src.icsder.jcp_task2_analyze`.

## Full recomputation from the public datasets

1. **Data** (not redistributed here):
   - CIC Modbus 2023 — https://www.unb.ca/cic/datasets/modbus-2023.html (download form). Extract to
     `data/raw/cicmodbus2023/Modbus Dataset/`.
   - ICS-Flow — labelled flows `input/Dataset.csv` from https://github.com/AlirezaDehlaghi/ICSFlow
     (paper: https://doi.org/10.1109/ACCESS.2023.3320928), copied to `data/raw/icsflow/ICSFlow_Dataset.csv`.
   - MITRE ATT&CK for ICS 19.2 — `scripts/fetch_attack_stix.sh` (verifies SHA-256), then
     `.venv/bin/python -m src.icsder.build_kb` (rebuilds `kb/attack_ics.json`).
2. **Flows and labels**: `.venv/bin/python -m src.icsder.convert_cic`, then
   ```sh
   .venv/bin/python -c "from src.icsder.label_cic import run; [run(s, a) for s, a in [('cic_external','185.175.0.7'),('cic_scada','185.175.0.3'),('cic_ied','185.175.0.5')]]"
   ```
3. **Main experiment (seeds 0–2, 95th percentile)**: `.venv/bin/python -m src.icsder.exp05c_autoencoder_explain`
   → `results/tables/exp05c_autoencoder_alerts.csv`. Detector context (Table 3): `-m src.icsder.exp06_detector_baselines`.
4. **Revision analyses** (from the repository root, after `python scripts/unpack_outputs.py`):
   `manuscript_checks/revision/analyze.py`, `diagnostics.py`, `block_sensitivity.py`; `manuscript_checks/minor_revision/analyze.py`,
   `window_sensitivity.py` (needs all IED captures); `manuscript_checks/round3/analyze.py`.
5. **Extended comparisons and reruns**: `-m src.icsder.jcp_task1`; `-m src.icsder.jcp_task2 --seeds 0-9` (≈5 min on an
   M3 laptop; condition A = 95th, B = 99th percentile; only the score threshold differs); `-m src.icsder.jcp_task2_analyze`.
   Control: condition A, seeds 0–2 reproduces all 128,660 held-out alert rows of step 3 exactly.

The flow-generator equivalence test needs the upstream tool and a sample capture:
`git clone https://github.com/AlirezaDehlaghi/ICSFlow tools/ICSFlow` and any CIC PCAP excerpt as argument.

## Notes

- The label-informed target-majority diagnostic uses the most frequent original-reference technique among held-out
  attack flows: **T0814 for IED** (108 of 362 flows) and T0830 for ICS-Flow. The source-constant list uses T0806.
- Reference mappings are author hypotheses grounded in dataset descriptions and MITRE definitions; they are not
  independent expert labels. Scores measure agreement with these references, not remediation effectiveness.
- The historical CSV field `precision_at_5` denotes variable-list precision P≤5; fixed P@5 divides by five.

## Licence and attribution

Code and saved outputs: MIT (see `LICENSE`). MITRE ATT&CK® content © The MITRE Corporation, used under the ATT&CK
Terms of Use; the datasets remain under their providers' terms and must be cited as listed above.
Please cite the article and this archive (`CITATION.cff`).
