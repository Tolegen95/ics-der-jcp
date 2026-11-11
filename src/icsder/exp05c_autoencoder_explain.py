"""Experiment 05c: unknown-attack recommendations with the autoencoder first tier.

exp06 showed the autoencoder is the strongest site-calibrated detector. Its anomaly score is
the mean of per-feature squared reconstruction errors, so the per-feature error is an exact
additive attribution of the score (no sampling, unlike Kernel SHAP). This experiment repeats
exp05 with: detector = autoencoder (per capture point, threshold = baseline 95th percentile),
evidence = per-feature reconstruction error, rules = kb/evidence_rules_v1.yaml (frozen).
Run: .venv/bin/python -m src.icsder.exp05c_autoencoder_explain
"""

from __future__ import annotations

import time
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import QuantileTransformer

from .data import PROJECT_ROOT
from .exp04_cross_dataset import load_cic_frame, load_icsflow_frame
from .exp05_unknown_attacks import (DEV_POINTS, FPR_BUDGET, K, features, infer_technique, mitigations_for,
                                    set_scores)
from .detectors import AE
from .recommend import NOT_EFFECTIVE, KnowledgeBase

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "results" / "tables"
SEEDS = [0, 1, 2]


def run_target(name, tgt, src, kb_t, kb_s, with_modbus, seed) -> tuple[list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    X = features(tgt, with_modbus)
    cols = list(X.columns)
    prior = Counter(m for t in kb_t.attack["techniques"].values() for m in t["mitigations"])
    generic = [m for m, _ in prior.most_common() if m not in NOT_EFFECTIVE][:K]
    all_m = sorted(set(kb_t.attack["mitigations"]) - NOT_EFFECTIVE)
    Xs = features(src, False)
    shared = [c for c in Xs.columns if c in X.columns]
    src_lab = src[src["split"] == "test"]
    src_lab = pd.concat([src_lab[src_lab["label"] != "Normal"],
                         src_lab[src_lab["label"] == "Normal"].sample(
                             min(60_000, int((src_lab["label"] == "Normal").sum())), random_state=seed)])
    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=seed,
                         verbose=-1).fit(Xs.loc[src_lab.index, shared], src_lab["label"])

    rows, det_rows = [], []
    points = tgt["scenario"] if "scenario" in tgt else pd.Series("icsflow", index=tgt.index)
    for point in points.unique():
        base = tgt[(points == point) & (tgt["split"] == "target_normal_train")]
        test = tgt[(points == point) & (tgt["split"] == "test")]
        if base.empty or test.empty:
            continue
        qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(X.loc[base.index])
        Xb, Xt = qt.transform(X.loc[base.index]), qt.transform(X.loc[test.index])
        ae = AE(seed).fit(Xb)
        thr = np.quantile(ae.score(Xb), 1 - FPR_BUDGET)
        err_t = (ae.m.predict(Xt) - Xt) ** 2
        alert_mask = err_t.mean(axis=1) > thr
        y = (test["label"] != "Normal").to_numpy()
        det_rows.append({"target": name, "seed": seed, "point": point, "attacks": int(y.sum()),
                         "attack_alerts": int((alert_mask & y).sum()),
                         "false_alerts": int((alert_mask & ~y).sum()), "normal": int((~y).sum())})
        sel = np.where(alert_mask & y)[0]
        lo = X.loc[base.index].quantile(0.05).to_numpy()
        hi = X.loc[base.index].quantile(0.95).to_numpy()
        pred_src = clf.predict(X.loc[test.index[sel], shared]) if len(sel) else []
        t0 = time.perf_counter()
        for j, i in enumerate(sel):
            idx = test.index[i]
            row = test.loc[idx]
            true_cls = row["label"]
            top = np.argsort(-err_t[i])[:8]
            evidence_details = {
                "top_feature_values": json.dumps({cols[k]: float(X.loc[idx].iloc[k]) for k in top}),
                "score_contributions": json.dumps({cols[k]: float(err_t[i, k] / len(cols)) for k in top}),
                "anomaly_score": float(err_t[i].mean()), "baseline_threshold": float(thr),
                "flow_start": float(row["start"]),
                "s_host": str(row.get("sIPs", "")), "r_host": str(row.get("rIPs", "")),
                "protocol": str(row["protocol"]),
            }
            true_t = kb_t.mapping[true_cls]["primary"]
            ref = kb_t.reference_mitigations(true_cls)
            tid, _ = infer_technique(err_t[i], X.loc[idx].to_numpy(), lo, hi, cols, "v1")
            ev = mitigations_for(kb_t, [tid], prior) if tid else generic
            src_cls = pred_src[j]
            src_t = kb_s.mapping[src_cls]["primary"] if src_cls in kb_s.mapping else []
            cr = mitigations_for(kb_t, src_t, prior) if src_t else generic
            spec = mitigations_for(kb_t, [tid], prior)[:3] if tid else []
            hyb = spec + [m for m in generic if m not in spec][:K - len(spec)]
            rnd = list(rng.choice(all_m, size=K, replace=False))
            for method, rec, tech in (("AE + error attribution + rules", ev, [tid] if tid else []),
                                      ("hybrid (3 evidence + 2 generic)", hyb, [tid] if tid else []),
                                      ("cross-dataset classifier", cr, src_t),
                                      ("generic top-5", generic, []), ("random", rnd, [])):
                p, r, jac = set_scores(set(rec), ref)
                rows.append({"target": name, "seed": seed, "point": point, "alert_id": int(idx), **evidence_details,
                             "role": "dev" if point in DEV_POINTS else "held-out", "true_class": true_cls,
                             "method": method, "technique_hit": float(bool(set(tech) & set(true_t))),
                             "precision_at_5": p, "recall": r, "jaccard": jac,
                             "pred_techniques": "|".join(tech), "recommended": "|".join(rec)})
        det_rows[-1]["explain_recommend_ms_per_alert"] = (time.perf_counter() - t0) / max(len(sel), 1) * 1000
    return rows, det_rows


def main() -> None:
    ics = load_icsflow_frame()
    cic = load_cic_frame(np.random.default_rng(0), baseline="same_capture")
    kb_i, kb_c = KnowledgeBase("icsflow"), KnowledgeBase("cicmodbus2023")
    rows, det = [], []
    for seed in SEEDS:
        for args in (("CIC (unknown to model)", cic, ics, kb_c, kb_i, True),
                     ("ICS-Flow (unknown to model)", ics, cic, kb_i, kb_c, False)):
            r, d = run_target(*args, seed)
            rows += r
            det += d
        print(f"seed {seed} done", flush=True)
    res, det = pd.DataFrame(rows), pd.DataFrame(det)
    res.to_csv(OUT / "exp05c_autoencoder_alerts.csv", index=False)
    det.to_csv(OUT / "exp05c_autoencoder_detection.csv", index=False)
    g = det.groupby(["target", "seed"])[["attacks", "attack_alerts", "false_alerts", "normal"]].sum()
    g["detection_rate"] = g["attack_alerts"] / g["attacks"]
    g["fpr"] = g["false_alerts"] / g["normal"]
    print("DETECTION (threshold = baseline 95th pct):\n", g.groupby("target")[["detection_rate", "fpr"]].mean().round(3))
    m = ["technique_hit", "precision_at_5", "recall", "jaccard"]
    macro = res.groupby(["role", "target", "method", "seed", "true_class"])[m].mean().groupby(
        ["role", "target", "method", "seed"]).mean()
    out = macro.groupby(["role", "target", "method"]).agg(["mean", "std"]).round(3)
    out.to_csv(OUT / "exp05c_autoencoder_summary_macro.csv")
    print("\nMACRO by role:\n", macro.groupby(["role", "target", "method"]).mean().round(3).to_string())
    print("\nms per alert (explain + recommend):", det["explain_recommend_ms_per_alert"].mean().round(3))


if __name__ == "__main__":
    main()
