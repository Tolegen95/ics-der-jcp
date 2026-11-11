"""Experiment 04: cross-dataset generalisation ICS-Flow <-> CIC Modbus 2023.

Both datasets are in the ICSFlowGenerator feature space (src/icsder/flowgen.py is
verified equivalent), labels are mapped to shared ATT&CK-based families (kb/families.yaml).

Directions: icsflow -> cic and cic -> icsflow. Variants:
  A  supervised, source data only;
  B  supervised, source data + unlabelled NORMAL traffic of the target site
     (realistic: a site can record normal operation, but has no labelled attacks);
  C  anomaly detectors (Isolation Forest / autoencoder), trained on local target normal;
  D  B and C combined (max of the two attack scores).
Target normal used for training (B, C, D) and target normal used for testing are disjoint
(default CIC same_capture: early attack-free local normal vs. later capture period;
ICS-Flow: first 40 min vs. the rest; optional benign_capture is a separate comparison).
Run: .venv/bin/python -m src.icsder.exp04_cross_dataset
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from .context import add_context_features
from .data import ID_COLUMNS, LABEL_COLUMNS, PROJECT_ROOT, load_icsflow
from .detectors import AE

warnings.filterwarnings("ignore")
PROC = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "results" / "tables"
FAMILIES = yaml.safe_load((PROJECT_ROOT / "kb" / "families.yaml").read_text())
PROTOCOLS = ["IPV4-TCP", "ARP", "IPV4-ICMP", "IPV4-UDP", "IPV6"]
SEEDS = [0, 1, 2]
N_NORMAL_TRAIN = 60_000      # cap on normal flows per source/target-normal training set
N_NORMAL_TEST = 100_000      # cap on target normal flows used for FPR


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 47 numeric ICSFlow features + fixed protocol one-hot (OTHER for anything else)."""
    drop = set(ID_COLUMNS + LABEL_COLUMNS) | {"label", "group", "episode", "n_episodes", "scenario", "sPorts",
                                              "rPorts", "protocol", "family", "split"}
    num = df[[c for c in df.columns if c not in drop and not c.startswith(("mb_", "ctx_"))]]
    num = num.apply(pd.to_numeric, errors="coerce").astype(float).fillna(0.0)
    for p in PROTOCOLS:
        num[f"proto_{p}"] = (df["protocol"] == p).astype(float).to_numpy()
    num["proto_OTHER"] = (~df["protocol"].isin(PROTOCOLS)).astype(float).to_numpy()
    return num


def _ctx(df: pd.DataFrame) -> pd.DataFrame:
    """Context features on the FULL time-sorted capture (before any sampling)."""
    df = df.sort_values("start").reset_index(drop=True)
    return pd.concat([df, add_context_features(df)], axis=1)


def load_icsflow_frame() -> pd.DataFrame:
    df = _ctx(load_icsflow("NST_M_Label"))
    df["family"] = df["label"].map(lambda c: "normal" if c == "Normal" else FAMILIES["icsflow"][c])
    t = df["start"] - df["start"].min()
    df["split"] = np.where((df["label"] == "Normal") & (t < 40 * 60), "target_normal_train", "test")
    return df


def load_cic_frame(rng: np.random.Generator, baseline: str = "same_capture") -> pd.DataFrame:
    """CIC flows with split labels.

    baseline="benign_capture": target-normal training data from the separate benign capture
        (different capture point than the attack captures).
    baseline="same_capture": per capture point, attack-free flows (>= 5 min from any logged
        episode) in the first 25 % of the timeline; everything after the cut is test data.
    """
    parts = []
    for scen in ("cic_external", "cic_scada", "cic_ied"):
        d = _ctx(pd.read_parquet(PROC / f"{scen}_labelled.parquet"))
        d["scenario"] = scen
        if baseline == "same_capture":
            eps = pd.read_csv(PROC / f"{scen}_episodes.csv")
            s = d["start"].to_numpy()
            near = np.zeros(len(d), bool)
            for st, en in zip(eps["start"], eps["end"]):
                near |= (s >= st - 300) & (s <= en + 300)
            cut = s.min() + 0.25 * (s.max() - s.min())
            d["split"] = np.where(s >= cut, "test", np.where(~near & (d["label"] == "Normal"), "target_normal_train", "unused"))
        else:
            d["split"] = "test"
        parts.append(d)
    att = pd.concat(parts, ignore_index=True)
    att = att[att["split"] != "unused"]
    test = att[att["split"] == "test"]
    normal_test = test[test["label"] == "Normal"]
    normal_test = normal_test.sample(min(N_NORMAL_TEST, len(normal_test)), random_state=0)
    frames = [test[test["label"] != "Normal"], normal_test]
    if baseline == "same_capture":
        tn = att[att["split"] == "target_normal_train"]
        for _, g in tn.groupby("scenario"):
            frames.append(g.sample(min(N_NORMAL_TRAIN // 3, len(g)), random_state=0))
    else:
        benign = _ctx(pd.read_parquet(PROC / "cic_benign.parquet"))
        benign["scenario"] = "cic_benign"
        benign = benign.sample(min(N_NORMAL_TRAIN, len(benign)), random_state=0)
        benign["label"] = "Normal"
        frames.append(benign.assign(split="target_normal_train"))
    df = pd.concat(frames, ignore_index=True).sort_values("start").reset_index(drop=True)
    df["family"] = df["label"].map(lambda c: "normal" if c == "Normal" else FAMILIES["cicmodbus2023"][c])
    return df


def context_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in df.columns if c.startswith("ctx_")]]


def source_train(df: pd.DataFrame, rng) -> pd.DataFrame:
    """All labelled source flows used for training (normal capped)."""
    pool = df[df["split"] == "test"]  # the source's 'test' part is its full labelled set
    normal = pool[pool["family"] == "normal"]
    normal = normal.sample(min(N_NORMAL_TRAIN, len(normal)), random_state=int(rng.integers(1e9)))
    return pd.concat([pool[pool["family"] != "normal"], normal])


def evaluate(scores: np.ndarray, test: pd.DataFrame, threshold: float) -> dict:
    """Metrics at the deployable threshold and at fixed false-alarm budgets (1 %, 5 %).

    The deployable threshold comes from training data only (0.5 / baseline 99th percentile).
    TPR@FPR uses the score quantile of the target normal test flows (operating-point analysis).
    """
    y = (test["family"] != "normal").to_numpy()
    fam = test["family"].to_numpy()
    pred = scores >= threshold
    res = {"auc": roc_auc_score(y, scores), "pr_auc": average_precision_score(y, scores),
           "fpr": float(pred[~y].mean()), "detection_rate": float(pred[y].mean())}
    for f in sorted(set(fam[y])):
        res[f"dr_{f}"] = float(pred[fam == f].mean())
    for budget in (0.01, 0.05):
        thr = np.quantile(scores[~y], 1 - budget)
        hit = scores > thr
        tag = f"{int(budget * 100)}"
        res[f"tpr_at_fpr{tag}"] = float(hit[y].mean())
        for f in sorted(set(fam[y])):
            res[f"tpr{tag}_{f}"] = float(hit[fam == f].mean())
    return res


def run_direction(src: pd.DataFrame, tgt: pd.DataFrame, feats_src, feats_tgt, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    tr = source_train(src, rng)
    tn = tgt[tgt["split"] == "target_normal_train"]
    test = tgt[tgt["split"] == "test"]
    Xs, ys = feats_src.loc[tr.index], (tr["family"] != "normal").astype(int).to_numpy()
    Xtn = feats_tgt.loc[tn.index]
    Xt = feats_tgt.loc[test.index]
    rows = []

    def clf(X, y):
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced",
                           random_state=seed, verbose=-1)
        return m.fit(X, y)

    # A: source only
    pa = clf(Xs, ys).predict_proba(Xt)[:, 1]
    rows.append({"variant": "A_source_only", **evaluate(pa, test, 0.5)})
    # B: source + target normal
    XB = pd.concat([Xs, Xtn])
    yB = np.concatenate([ys, np.zeros(len(Xtn), dtype=int)])
    pb = clf(XB, yB).predict_proba(Xt)[:, 1]
    rows.append({"variant": "B_source+target_normal", **evaluate(pb, test, 0.5)})
    # C: isolation forest per capture point, trained on that point's normal baseline;
    #    threshold = 99th percentile of its training scores (1 % expected false alarms)
    pc = np.zeros(len(test))
    groups_t = tgt["scenario"] if "scenario" in tgt else pd.Series("all", index=tgt.index)
    for g in groups_t.loc[test.index].unique():
        tn_g = tn[groups_t.loc[tn.index] == g]
        if len(tn_g) == 0:  # no baseline for this capture point: fall back to all target normal
            tn_g = tn
        te_mask = (groups_t.loc[test.index] == g).to_numpy()
        Xn = feats_tgt.loc[tn_g.index]
        qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(Xn)
        iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(qt.transform(Xn))
        s_tr = -iso.score_samples(qt.transform(Xn))
        s_te = -iso.score_samples(qt.transform(Xt[te_mask]))
        thr = np.quantile(s_tr, 0.99)
        pc[te_mask] = (s_te - thr) / (s_tr.std() + 1e-9) / 4 + 0.5   # 0.5 at the threshold
    rows.append({"variant": "C_anomaly_target_normal", **evaluate(pc, test, 0.5)})
    # C_AE: autoencoder per capture point on the same baseline (first tier of the final architecture)
    pae = np.zeros(len(test))
    for g in groups_t.loc[test.index].unique():
        tn_g = tn[groups_t.loc[tn.index] == g]
        if len(tn_g) == 0:
            tn_g = tn
        te_mask = (groups_t.loc[test.index] == g).to_numpy()
        qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(feats_tgt.loc[tn_g.index])
        Xn, Xg = qt.transform(feats_tgt.loc[tn_g.index]), qt.transform(Xt[te_mask])
        ae = AE(seed).fit(Xn)
        s_tr, s_te = ae.score(Xn), ae.score(Xg)
        thr = np.quantile(s_tr, 0.99)
        pae[te_mask] = (s_te - thr) / (s_tr.std() + 1e-12) / 4 + 0.5
    rows.append({"variant": "C_autoencoder_target_normal", **evaluate(pae, test, 0.5)})
    # D: combine B and C
    rows.append({"variant": "D_B+C", **evaluate(np.maximum(pb, pc), test, 0.5)})
    return rows


def main(baseline: str = "same_capture") -> None:
    ics = load_icsflow_frame()
    cic = load_cic_frame(np.random.default_rng(0), baseline=baseline)
    print("CIC splits:", cic.groupby(["split", "scenario"]).size().to_dict(), flush=True)
    results = []
    for use_ctx in (False, True):
        fi, fc = base_features(ics), base_features(cic)
        if use_ctx:
            fi = pd.concat([fi, context_columns(ics)], axis=1)
            fc = pd.concat([fc, context_columns(cic)], axis=1)
        tag = "flow+context" if use_ctx else "flow"
        for seed in SEEDS:
            for name, (s, t, fs, ft) in {"icsflow->cic": (ics, cic, fi, fc), "cic->icsflow": (cic, ics, fc, fi)}.items():
                for r in run_direction(s, t, fs, ft, seed):
                    results.append({"features": tag, "direction": name, "seed": seed, **r})
                    print(f"{tag:12s} {name:13s} seed={seed} {r['variant']:24s} AUC={r['auc']:.3f} "
                          f"DR={r['detection_rate']:.3f} FPR={r['fpr']:.4f} TPR@1%={r['tpr_at_fpr1']:.3f} "
                          f"TPR@5%={r['tpr_at_fpr5']:.3f}", flush=True)
    res = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"exp04_{baseline}_runs.csv", index=False)
    cols = [c for c in res.columns if c in ("auc", "pr_auc", "fpr", "detection_rate")
            or c.startswith(("dr_", "tpr"))]
    summary = res.groupby(["features", "direction", "variant"])[cols].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT / f"exp04_{baseline}_summary.csv")
    print("\nMEAN:\n", res.groupby(["features", "direction", "variant"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "same_capture")
