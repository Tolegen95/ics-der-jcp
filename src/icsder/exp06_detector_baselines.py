"""Experiment 06: anomaly-detector baselines for the site-calibrated first tier.

Each detector is trained only on the normal baseline of its own capture point (as in exp04,
variant C, same_capture) and scored on the later test period. Features: ICSFlow flow features
+ host context. The source dataset plays no role (no attack labels are used for training).
Detectors: Isolation Forest, autoencoder (MLP), One-Class SVM, Local Outlier Factor.
Run: .venv/bin/python -m src.icsder.exp06_detector_baselines
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import OneClassSVM

from .data import PROJECT_ROOT
from .detectors import AE
from .exp04_cross_dataset import base_features, context_columns, load_cic_frame, load_icsflow_frame

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "results" / "tables"
SEEDS = [0, 1, 2]
MAX_FIT = {"OCSVM": 5000, "LOF": 20000}  # kernel / neighbour methods scale poorly with n


def detectors(seed):
    return {
        "IsolationForest": (lambda: IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1),
                            lambda m, X: -m.score_samples(X)),
        "Autoencoder": (lambda: AE(seed), lambda m, X: m.score(X)),
        "OCSVM": (lambda: OneClassSVM(kernel="rbf", nu=0.01, gamma="scale"), lambda m, X: -m.score_samples(X)),
        "LOF": (lambda: LocalOutlierFactor(n_neighbors=35, novelty=True), lambda m, X: -m.score_samples(X)),
    }


def metrics(scores, y, train_scores) -> dict:
    thr = np.quantile(train_scores, 0.99)  # deployable threshold from baseline only
    pred = scores > thr
    r = {"auc": roc_auc_score(y, scores), "pr_auc": average_precision_score(y, scores),
         "fpr_at_baseline_thr": float(pred[~y].mean()), "dr_at_baseline_thr": float(pred[y].mean())}
    for b in (0.01, 0.05):
        t = np.quantile(scores[~y], 1 - b)
        r[f"tpr_at_fpr{int(b * 100)}"] = float((scores[y] > t).mean())
    return r


def run(name: str, df: pd.DataFrame, seed: int) -> list[dict]:
    X = pd.concat([base_features(df), context_columns(df)], axis=1)
    points = df["scenario"] if "scenario" in df else pd.Series("icsflow", index=df.index)
    rows = []
    for det, (make, score) in detectors(seed).items():
        all_s, all_y, fit_t, inf_t, n_inf = [], [], 0.0, 0.0, 0
        for p in points.unique():
            base = df[(points == p) & (df["split"] == "target_normal_train")]
            test = df[(points == p) & (df["split"] == "test")]
            if base.empty or test.empty:
                continue
            qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(X.loc[base.index])
            Xb, Xt = qt.transform(X.loc[base.index]), qt.transform(X.loc[test.index])
            if det in MAX_FIT and len(Xb) > MAX_FIT[det]:
                Xb = Xb[np.random.default_rng(seed).choice(len(Xb), MAX_FIT[det], replace=False)]
            t0 = time.perf_counter()
            m = make().fit(Xb)
            fit_t += time.perf_counter() - t0
            sb = score(m, Xb)
            t0 = time.perf_counter()
            st = score(m, Xt)
            inf_t += time.perf_counter() - t0
            n_inf += len(Xt)
            # per-point normalisation: 0 at the point's baseline 99th percentile, so points are comparable
            q99, sd = np.quantile(sb, 0.99), sb.std() + 1e-12
            all_s.append((st - q99) / sd)
            all_y.append((test["family"] != "normal").to_numpy())
        s, y = np.concatenate(all_s), np.concatenate(all_y)
        r = metrics(s, y, np.array([0.0]))  # threshold 0 == each point's baseline 99th percentile
        r.update({"dataset": name, "detector": det, "seed": seed, "fit_s": fit_t,
                  "us_per_flow": inf_t / max(n_inf, 1) * 1e6})
        rows.append(r)
        print(f"{name:9s} seed={seed} {det:15s} AUC={r['auc']:.3f} PR-AUC={r['pr_auc']:.3f} "
              f"TPR@1%={r['tpr_at_fpr1']:.3f} TPR@5%={r['tpr_at_fpr5']:.3f} "
              f"FPR@thr={r['fpr_at_baseline_thr']:.3f} {r['us_per_flow']:.1f}us/flow", flush=True)
    return rows


def main() -> None:
    ics = load_icsflow_frame()
    cic = load_cic_frame(np.random.default_rng(0), baseline="same_capture")
    rows = []
    for seed in SEEDS:
        rows += run("CIC", cic, seed)
        rows += run("ICS-Flow", ics, seed)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "exp06_detector_baselines_runs.csv", index=False)
    cols = ["auc", "pr_auc", "tpr_at_fpr1", "tpr_at_fpr5", "fpr_at_baseline_thr", "dr_at_baseline_thr",
            "fit_s", "us_per_flow"]
    summ = res.groupby(["dataset", "detector"])[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(OUT / "exp06_detector_baselines_summary.csv")
    print("\nMEAN:\n", res.groupby(["dataset", "detector"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
