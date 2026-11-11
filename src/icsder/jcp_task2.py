"""JCP revision, Task 2: rerun of the anomaly -> recommendation pipeline, seeds 0-9, two thresholds.

Condition A: recommendation threshold = 95th percentile of training-normal scores (as in the article).
Condition B: 99th percentile. ONLY the score threshold differs: raw-feature boundaries (5th/95th), top-8
residuals, frozen v1 rules, retrieval, references, LightGBM comparator (same hyper-parameters,
random_state = seed) are unchanged. Logic replicates src/icsder/exp05c_autoencoder_explain.run_target;
the model of a seed is fitted once and both thresholds are applied to the same scores. Random lists are
drawn with np.random.default_rng(seed) per target in exp05c order, separately for each condition.
Control: condition A, seeds 0-2 must reproduce the saved exp05c held-out outputs exactly.
Run: .venv/bin/python -m src.icsder.jcp_task2 [--seeds 0-9]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from .data import PROJECT_ROOT, episode_groups
from .detectors import AE
from .exp04_cross_dataset import load_cic_frame, load_icsflow_frame
from .exp05_unknown_attacks import DEV_POINTS, K, features, infer_technique, mitigations_for
from .recommend import NOT_EFFECTIVE, KnowledgeBase

OUT = PROJECT_ROOT / "results" / "jcp_revision" / "task2"
CONDITIONS = {"A": 0.95, "B": 0.99}
AE_M, HYB, CL, GEN, RND = ("AE + error attribution + rules", "hybrid (3 evidence + 2 generic)",
                           "cross-dataset classifier", "generic top-5", "random")
HELD_OUT = {"CIC (unknown to model)": "cic_ied", "ICS-Flow (unknown to model)": "icsflow"}


def run_target(name, tgt, src, kb_t, kb_s, with_modbus, seed):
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

    points = tgt["scenario"] if "scenario" in tgt else pd.Series("icsflow", index=tgt.index)
    fitted = []  # per point: everything both conditions need
    for point in points.unique():
        base = tgt[(points == point) & (tgt["split"] == "target_normal_train")]
        test = tgt[(points == point) & (tgt["split"] == "test")]
        if base.empty or test.empty:
            continue
        qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(X.loc[base.index])
        Xb, Xt = qt.transform(X.loc[base.index]), qt.transform(X.loc[test.index])
        ae = AE(seed).fit(Xb)
        base_scores = ae.score(Xb)
        thr = {c: np.quantile(base_scores, q) for c, q in CONDITIONS.items()}
        err_t = (ae.m.predict(Xt) - Xt) ** 2
        score = err_t.mean(axis=1)
        y = (test["label"] != "Normal").to_numpy()
        lo = X.loc[base.index].quantile(0.05).to_numpy()
        hi = X.loc[base.index].quantile(0.95).to_numpy()
        cand = np.where(score > min(thr.values()))[0]  # alerts of the lowest threshold; others are subsets
        tid = {}
        for i in cand:
            tid[i], _ = infer_technique(err_t[i], X.loc[test.index[i]].to_numpy(), lo, hi, cols, "v1")
        att_cand = cand[y[cand]]
        pred_src = dict(zip(att_cand, clf.predict(X.loc[test.index[att_cand], shared]))) if len(att_cand) else {}
        fitted.append(dict(point=point, test=test, score=score, y=y, thr=thr, tid=tid, pred_src=pred_src))

    out = {}
    for cond in CONDITIONS:
        rng = np.random.default_rng(seed)
        rows, det = [], []
        for f in fitted:
            test, y, alert = f["test"], f["y"], f["score"] > f["thr"][cond]
            normal_alert = np.where(alert & ~y)[0]
            det.append({"target": name, "seed": seed, "condition": cond, "point": f["point"],
                        "threshold": float(f["thr"][cond]), "attacks": int(y.sum()), "attack_alerts": int((alert & y).sum()),
                        "normal": int((~y).sum()), "false_alerts": int(len(normal_alert)),
                        "specific_false_alerts": int(sum(f["tid"][i] is not None for i in normal_alert)),
                        "auc": float(roc_auc_score(y, f["score"])) if 0 < y.sum() < len(y) else float("nan"),
                        "span_hours": float((test["end"].max() - test["start"].min()) / 3600),
                        "missed_classes": "|".join(sorted(set(test.loc[y, "label"]) - set(test.loc[alert & y, "label"])))})
            for i in np.where(alert & y)[0]:
                idx = test.index[i]
                true_cls = test.loc[idx, "label"]
                t = f["tid"][i]
                ev = mitigations_for(kb_t, [t], prior) if t else generic
                src_cls = f["pred_src"][i]
                src_t = kb_s.mapping[src_cls]["primary"] if src_cls in kb_s.mapping else []
                cr = mitigations_for(kb_t, src_t, prior) if src_t else generic
                spec = mitigations_for(kb_t, [t], prior)[:3] if t else []
                hyb = spec + [m for m in generic if m not in spec][:K - len(spec)]
                rnd = list(rng.choice(all_m, size=K, replace=False))
                for method, rec, tech in ((AE_M, ev, [t] if t else []), (HYB, hyb, [t] if t else []),
                                          (CL, cr, src_t), (GEN, generic, []), (RND, rnd, [])):
                    rows.append({"target": name, "seed": seed, "condition": cond, "point": f["point"],
                                 "alert_id": int(idx), "role": "dev" if f["point"] in DEV_POINTS else "held-out",
                                 "true_class": true_cls, "method": method,
                                 "pred_techniques": "|".join(tech), "recommended": "|".join(rec)})
        out[cond] = (rows, det)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    a = ap.parse_args()
    lo_s, hi_s = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo_s, hi_s + 1))
    OUT.mkdir(parents=True, exist_ok=True)
    ics = load_icsflow_frame()
    cic = load_cic_frame(np.random.default_rng(0), baseline="same_capture")
    kb_i, kb_c = KnowledgeBase("icsflow"), KnowledgeBase("cicmodbus2023")
    # episode groups exactly as in the coverage analysis (per CIC capture point on the loaded frame)
    ep = {"ICS-Flow (unknown to model)": pd.Series(episode_groups(ics), index=ics.index)}
    cic_ep = pd.Series("", index=cic.index, dtype=object)
    for _, g in cic.groupby("scenario"):
        cic_ep.loc[g.index] = episode_groups(g)
    ep["CIC (unknown to model)"] = cic_ep
    for seed in seeds:
        t0 = time.time()
        for args in (("CIC (unknown to model)", cic, ics, kb_c, kb_i, True),
                     ("ICS-Flow (unknown to model)", ics, cic, kb_i, kb_c, False)):
            res = run_target(*args, seed)
            for cond, (rows, det) in res.items():
                r = pd.DataFrame(rows)
                r = r[r["role"] == "held-out"]
                r["episode_group"] = r["alert_id"].map(ep[args[0]])
                r.to_csv(OUT / f"alerts_{cond}_seed{seed}_{args[0][:3]}.csv", index=False)
                pd.DataFrame(det).to_csv(OUT / f"detection_{cond}_seed{seed}_{args[0][:3]}.csv", index=False)
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    # fixed held-out attack episode groups (denominator of coverage), shared across seeds
    groups = []
    for target, point in HELD_OUT.items():
        frame = cic if target.startswith("CIC") else ics
        held = frame[(frame["split"] == "test") & ((frame["scenario"] == point) if "scenario" in frame else True)]
        att = held[held["label"] != "Normal"]
        for (cls, g), sub in att.groupby([att["label"], ep[target].loc[att.index]]):
            groups.append({"target": target, "class": cls, "episode_group": g, "flows": len(sub),
                           "alert_ids": json.dumps([int(x) for x in sub.index])})
    pd.DataFrame(groups).to_csv(OUT / "attack_episode_groups.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
