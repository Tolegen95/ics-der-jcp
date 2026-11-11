"""Experiment 05b: are the exp05 conclusions robust to the (author-defined) class -> technique mapping?

Re-scores the saved per-alert outputs of exp05 under alternative, equally defensible mappings
for the debatable classes (medium confidence in kb/class_mapping.yaml, or classes whose dataset
description supports two techniques):
  original    - kb/class_mapping.yaml
  alternative - every debatable class mapped to its alternative technique instead
  lenient     - either the original or the alternative technique counts
Run: .venv/bin/python -m src.icsder.exp05b_mapping_sensitivity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .recommend import NOT_EFFECTIVE, KnowledgeBase

T = PROJECT_ROOT / "results" / "tables"

# class -> alternative primary technique, with the reason it is defensible
ALTERNATIVES = {
    "cicmodbus2023": {
        "recon": ["T0846"],                 # discovery of devices rather than of points/tags
        "length_manipulation": ["T1692.001"],  # crafted (unauthorized) command message instead of DoS
        "payload_injection": ["T0814"],     # malformed payload as a request the device cannot handle
        "frame_stacking": ["T0814"],        # idem
        "delay_response": ["T0814"],        # loss of availability of the reporting function
        "brute_force_write": ["T1692.001"],  # the writes are unauthorized command messages
    },
    "icsflow": {
        "port-scan": ["T0888"],             # learning device role from exposed services
        "mitm": ["T0831"],                  # the injected values manipulate control
        "replay": ["T1692.002"],            # replayed traffic includes reporting messages
    },
}
DATASET = {"CIC (unknown to model)": "cicmodbus2023", "ICS-Flow (unknown to model)": "icsflow"}
METHODS = ["evidence(SHAP+rules)", "hybrid (3 evidence + 2 generic)", "cross-dataset classifier",
           "generic top-5", "random"]


def ref_mitigations(kb: KnowledgeBase, techniques: list[str]) -> set[str]:
    out = set()
    for t in techniques:
        out |= set(kb.attack["techniques"][t]["mitigations"])
    return out - NOT_EFFECTIVE


def main() -> None:
    frames = []
    for filename, detector, method in (("exp05_unknown_attacks_alerts.csv", "IF", "evidence(SHAP+rules)"),
                                       ("exp05c_autoencoder_alerts.csv", "AE", "AE + error attribution + rules")):
        a = pd.read_csv(T / filename, keep_default_na=False)
        a = a[a.method.isin([method, "hybrid (3 evidence + 2 generic)", "cross-dataset classifier", "generic top-5", "random"])]
        frames.append(a.assign(detector=detector))
    a = pd.concat(frames, ignore_index=True)
    kbs = {d: KnowledgeBase(d) for d in DATASET.values()}
    rows = []
    for scenario in ("original", "alternative", "lenient", "direction_aware"):
        tech_hit, prec = [], []
        for tgt, point, cls, pred, rec in zip(a.target, a.point, a.true_class, a.pred_techniques, a.recommended):
            ds = DATASET[tgt]
            orig = kbs[ds].mapping[cls]["primary"]
            alt = ALTERNATIVES[ds].get(cls, orig)
            directional = ["T1692.002"] if point == "cic_ied" and cls in {"payload_injection", "frame_stacking"} else orig
            truth = {"original": orig, "alternative": alt, "lenient": sorted(set(orig) | set(alt)),
                     "direction_aware": directional}[scenario]
            refs = [ref_mitigations(kbs[ds], t) for t in (orig, alt)] if scenario == "lenient" else [ref_mitigations(kbs[ds], truth)]
            predicted = set(pred.split("|")) - {""}
            recommended = set(rec.split("|")) - {""}
            tech_hit.append(float(bool(predicted & set(truth))))
            prec.append(max(len(recommended & ref) / len(recommended) if recommended else 0.0 for ref in refs))
        b = a.assign(technique_hit=tech_hit, precision_at_5=prec)
        keys = ["detector", "role", "target", "method"]
        macro = b.groupby(keys + ["seed", "true_class"])[["technique_hit", "precision_at_5"]].mean() \
            .groupby(keys + ["seed"]).mean().groupby(keys).agg(["mean", "std"])
        macro.columns = [f"{m}_{stat}" for m, stat in macro.columns]
        macro["mapping"] = scenario
        rows.append(macro.reset_index())
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(T / "exp05b_mapping_sensitivity.csv", index=False)
    print(res[res.role == "held-out"].round(3).to_string(index=False))
    print("Alternative references are author-defined sensitivity checks, not independent expert validation.")


if __name__ == "__main__":
    main()
