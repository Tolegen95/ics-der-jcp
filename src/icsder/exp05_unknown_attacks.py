"""Experiment 05: recommendations for alerts of UNKNOWN attacks (no usable class label).

Setting (from exp04): on a new site the class-aware model does not transfer; the working
detector is an Isolation Forest calibrated on the site's own normal baseline (per capture
point). Its alerts carry no attack class. ICS-DER then:
  1. explains each alert with SHAP (TreeExplainer on the Isolation Forest);
  2. infers the ATT&CK for ICS technique from the evidence (kb/evidence_rules.yaml);
  3. recommends the official MITRE mitigations of that technique (+ IEC 62443 / NIST controls).
Compared against: (a) a generic top-5 list (mitigations covering most ICS techniques),
(b) the class predicted by a classifier trained on the OTHER dataset, (c) random mitigations.
Ground truth: technique and reference mitigations of the alert's TRUE class (kb/class_mapping.yaml).
Run: .venv/bin/python -m src.icsder.exp05_unknown_attacks
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pandas as pd
import shap
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest

from .data import PROJECT_ROOT
from .exp04_cross_dataset import base_features, context_columns, load_cic_frame, load_icsflow_frame
from .recommend import NOT_EFFECTIVE, KnowledgeBase

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "results" / "tables"
# v0 = rules as first written; v1 = after two changes made while inspecting CIC brute-force alerts
# (equal write-priority boost, mb_exceptions in T0806). Rule DEVELOPMENT data: cic_scada + cic_external
# (all brute-force traffic); HELD-OUT data never used to design rules: cic_ied and ICS-Flow.
RULES = {v: yaml.safe_load((PROJECT_ROOT / "kb" / f"evidence_rules_{v}.yaml").read_text()) for v in ("v0", "v1")}
WRITE_PRIORITY = {"v0": False, "v1": True}
DEV_POINTS = {"cic_scada", "cic_external"}
MB_COLS = ["mb_requests", "mb_responses", "mb_reads", "mb_writes", "mb_readwrites", "mb_exceptions",
           "mb_malformed", "mb_stacked_pkts"]
TOP_FEATURES = 8
K = 5
FPR_BUDGET = 0.05
MAX_ALERTS_PER_POINT = 3000
SEEDS = [0, 1, 2]


def features(df: pd.DataFrame, with_modbus: bool) -> pd.DataFrame:
    X = pd.concat([base_features(df), context_columns(df)], axis=1)
    if with_modbus:
        X = pd.concat([X, df[MB_COLS].astype(float).fillna(0.0)], axis=1)
    return X


def infer_technique(contrib: np.ndarray, values: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                    columns: list[str], version: str = "v1") -> tuple[str | None, dict]:
    """Score techniques by the anomaly-SHAP mass of matching, deviating top features."""
    order = np.argsort(-contrib)[:TOP_FEATURES]
    scores: Counter = Counter()
    for k in order:
        if contrib[k] <= 0:
            continue
        name = columns[k]
        direction = "high" if values[k] > hi[k] else "low" if values[k] < lo[k] else None
        if direction is None:
            continue
        for tid, rule in RULES[version].items():
            if rule["features"].get(name) == direction:
                scores[tid] += contrib[k]
    if not scores:
        return None, {}
    # Write commands are the more specific evidence: a write flood is primarily a write attack
    # (T0806 / T1692.001), its volume (T0814) is a side effect.
    write_ev = any(columns[k] in ("mb_writes", "mb_readwrites") and contrib[k] > 0 and values[k] > hi[k]
                   for k in order)
    if write_ev and WRITE_PRIORITY[version]:
        boost = max(scores.values())  # same boost for both write techniques
        for t in ("T0806", "T1692.001"):
            if t in scores:
                scores[t] += boost
    return scores.most_common(1)[0][0], dict(scores)


def mitigations_for(kb: KnowledgeBase, techniques: list[str], prior: Counter) -> list[str]:
    ms = set()
    for t in techniques:
        ms |= set(kb.attack["techniques"][t]["mitigations"])
    ms -= NOT_EFFECTIVE
    return sorted(ms, key=lambda m: (-prior[m], m))[:K]


def set_scores(rec: set, ref: set) -> tuple[float, float, float]:
    if not rec or not ref:
        return 0.0, 0.0, 0.0
    i = len(rec & ref)
    return i / len(rec), i / len(ref), i / len(rec | ref)


def run_target(name: str, tgt: pd.DataFrame, src: pd.DataFrame, kb_t: KnowledgeBase, kb_s: KnowledgeBase,
               src_dataset: str, with_modbus: bool, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    X = features(tgt, with_modbus)
    cols = list(X.columns)
    prior = Counter(m for t in kb_t.attack["techniques"].values() for m in t["mitigations"])
    generic = [m for m, _ in prior.most_common() if m not in NOT_EFFECTIVE][:K]
    all_m = sorted(set(kb_t.attack["mitigations"]) - NOT_EFFECTIVE)

    # cross-dataset classifier (path b): trained on the other dataset's classes
    Xs = features(src, False)
    shared = [c for c in Xs.columns if c in X.columns]
    src_lab = src[src["split"] == "test"]
    src_lab = pd.concat([src_lab[src_lab["label"] != "Normal"],
                         src_lab[src_lab["label"] == "Normal"].sample(min(60_000, (src_lab["label"] == "Normal").sum()),
                                                                     random_state=seed)])
    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=seed,
                         verbose=-1).fit(Xs.loc[src_lab.index, shared], src_lab["label"])

    rows = []
    points = tgt["scenario"] if "scenario" in tgt else pd.Series("icsflow", index=tgt.index)
    for point in points.unique():
        base = tgt[(points == point) & (tgt["split"] == "target_normal_train")]
        test = tgt[(points == point) & (tgt["split"] == "test")]
        if base.empty or test.empty:
            continue
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X.loc[base.index])
        thr = np.quantile(-iso.score_samples(X.loc[base.index]), 1 - FPR_BUDGET)
        alert = test[-iso.score_samples(X.loc[test.index]) > thr]
        attacks = alert[alert["label"] != "Normal"]
        if attacks.empty:
            continue
        if len(attacks) > MAX_ALERTS_PER_POINT:
            attacks = attacks.sample(MAX_ALERTS_PER_POINT, random_state=seed)
        lo = X.loc[base.index].quantile(0.05).to_numpy()
        hi = X.loc[base.index].quantile(0.95).to_numpy()
        sv = shap.TreeExplainer(iso).shap_values(X.loc[attacks.index])
        contrib = -np.asarray(sv)  # IF output is higher for normal points -> negate for "anomaly"
        pred_src = clf.predict(X.loc[attacks.index, shared])
        for j, (idx, row) in enumerate(attacks.iterrows()):
            true_cls = row["label"]
            true_t = kb_t.mapping[true_cls]["primary"]
            ref = kb_t.reference_mitigations(true_cls)
            tid0, _ = infer_technique(contrib[j], X.loc[idx].to_numpy(), lo, hi, cols, "v0")
            tid, _ = infer_technique(contrib[j], X.loc[idx].to_numpy(), lo, hi, cols, "v1")
            ev0 = mitigations_for(kb_t, [tid0], prior) if tid0 else generic
            ev = mitigations_for(kb_t, [tid], prior) if tid else generic
            src_cls = pred_src[j]
            src_t = kb_s.mapping[src_cls]["primary"] if src_cls in kb_s.mapping else []
            cr = mitigations_for(kb_t, src_t, prior) if src_t else generic
            rnd = list(rng.choice(all_m, size=K, replace=False))
            spec = mitigations_for(kb_t, [tid], prior)[:3] if tid else []
            hyb = spec + [m for m in generic if m not in spec][:K - len(spec)]
            for method, rec, tech in (("evidence(SHAP+rules)", ev, [tid] if tid else []),
                                      ("evidence v0 (rules before tuning)", ev0, [tid0] if tid0 else []),
                                      ("cross-dataset classifier", cr, src_t),
                                      ("hybrid (3 evidence + 2 generic)", hyb, [tid] if tid else []),
                                      ("generic top-5", generic, []), ("random", rnd, [])):
                p, r, jac = set_scores(set(rec), ref)
                rows.append({"target": name, "seed": seed, "point": point, "alert_id": int(idx),
                             "role": "dev" if point in DEV_POINTS else "held-out",
                             "true_class": true_cls, "family": row["family"], "method": method,
                             "technique_hit": float(bool(set(tech) & set(true_t))),
                             "unmapped": float(method.startswith("evidence") and not tech),
                             "precision_at_5": p, "recall": r, "jaccard": jac,
                             "pred_techniques": "|".join(tech), "recommended": "|".join(rec)})
    return rows


def main() -> None:
    ics = load_icsflow_frame()
    cic = load_cic_frame(np.random.default_rng(0), baseline="same_capture")
    kb_i, kb_c = KnowledgeBase("icsflow"), KnowledgeBase("cicmodbus2023")
    rows = []
    for seed in SEEDS:
        rows += run_target("CIC (unknown to model)", cic, ics, kb_c, kb_i, "icsflow", True, seed)
        rows += run_target("ICS-Flow (unknown to model)", ics, cic, kb_i, kb_c, "cicmodbus2023", False, seed)
        print(f"seed {seed} done: {len(rows)} rows", flush=True)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "exp05_unknown_attacks_alerts.csv", index=False)
    m = ["technique_hit", "precision_at_5", "recall", "jaccard", "unmapped"]
    per_seed = res.groupby(["target", "method", "seed"])[m].mean()
    summary = per_seed.groupby(["target", "method"]).agg(["mean", "std"]).round(3)
    summary.to_csv(OUT / "exp05_unknown_attacks_summary.csv")
    print("PER-ALERT (micro):\n", per_seed.groupby(["target", "method"]).mean().round(3).to_string())
    macro = res.groupby(["target", "method", "seed", "true_class"])[m].mean().groupby(
        ["target", "method", "seed"]).mean()
    macro_s = macro.groupby(["target", "method"]).agg(["mean", "std"]).round(3)
    macro_s.to_csv(OUT / "exp05_unknown_attacks_summary_macro.csv")
    print("\nPER-CLASS (macro):\n", macro.groupby(["target", "method"]).mean().round(3).to_string())
    role = res.groupby(["role", "target", "method", "seed", "true_class"])[m].mean().groupby(
        ["role", "target", "method", "seed"]).mean().groupby(["role", "target", "method"]).mean().round(3)
    role.to_csv(OUT / "exp05_unknown_attacks_dev_vs_heldout.csv")
    print("\nDEV vs HELD-OUT (macro):\n", role.to_string())
    fam = res[res["method"].isin(["evidence(SHAP+rules)", "generic top-5", "hybrid (3 evidence + 2 generic)"])] \
        .pivot_table(index=["target", "true_class"], columns="method", values="precision_at_5").round(3)
    fam["technique_hit(evidence)"] = res[res["method"] == "evidence(SHAP+rules)"].groupby(
        ["target", "true_class"])["technique_hit"].mean().round(3)
    fam.to_csv(OUT / "exp05_unknown_attacks_by_class.csv")
    print("\nPrecision@5 by true class:\n", fam.to_string())


if __name__ == "__main__":
    main()
