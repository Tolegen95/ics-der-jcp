"""JCP revision, Task 1: extended comparisons on SAVED outputs (no refitting).

Targets: CIC compromised-IED (held-out) and ICS-Flow; seeds as saved (0-2); 95th-percentile alerts.
Methods: AE rules, source classifier, generic top-5, hybrid, random (all saved lists), source constant
(T0806, no held-out labels), target majority* (T0815 IED / T0830 ICS-Flow, label-informed diagnostic).
References: original, alternative, lenient, direction-aware (Table 2).
Metrics exactly as Section 3.7: P<=5 = |R∩G|/L, P@5 = |R∩G|/5, empty list = 0; nDCG@5 with ideal DCG over
min(5, |G|) relevant items; technique agreement = predicted set ∩ reference set non-empty.
Lenient: techniques = union(original, alternative); P<=5, P@5 and nDCG@5 = max(original, alternative) per evaluation.
Aggregation: mean over flows within (class, seed) -> equal weight per class with alerts -> mean over seeds.
Run: .venv/bin/python -m src.icsder.jcp_task1 [--alerts PATH] [--out DIR]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from .data import PROJECT_ROOT
from .exp05b_mapping_sensitivity import ALTERNATIVES, ref_mitigations
from .recommend import KnowledgeBase

AE, CL, GEN, HYB, RND = ("AE + error attribution + rules", "cross-dataset classifier", "generic top-5",
                         "hybrid (3 evidence + 2 generic)", "random")
CONST, MAJ = "source constant", "target majority*"
SHORT = {AE: "AE rules", CL: "Source classifier", GEN: "Generic", HYB: "Hybrid", RND: "Random",
         CONST: "Source constant", MAJ: "Target majority*"}
METHOD_SETS = {3: [AE, CL, GEN], 6: [AE, CL, GEN, HYB, RND, CONST], 7: [AE, CL, GEN, HYB, RND, CONST, MAJ]}
NO_TECHNIQUE = {GEN, RND}
REFERENCES = ["original", "alternative", "lenient", "direction_aware"]
TARGET_SHORT = {"CIC (unknown to model)": "IED", "ICS-Flow (unknown to model)": "ICS"}
SOURCE_CONSTANT = "T0806"                                   # selected on source/development flows (Section 3.6)
TARGET_MAJORITY = {"IED": "T0814", "ICS": "T0830"}  # label-informed: most frequent original technique among held-out attack flows (IED: T0814, 108 of 362 flows)
DIRECTION_CLASSES = {"payload_injection", "frame_stacking"}  # IED only -> T1692.002


def dataset_of(target: str) -> str:
    return "cicmodbus2023" if target.startswith("CIC") else "icsflow"


def retrieval(kb: KnowledgeBase, techniques: list[str], prior: Counter) -> list[str]:
    """Frozen retrieval: deduplicated, M0816 excluded, ranked by #linked techniques then id, <= 5 items."""
    return sorted(ref_mitigations(kb, techniques), key=lambda m: (-prior[m], m))[:5]


def reference_techniques(ds: str, point: str, cls: str, kb: KnowledgeBase) -> dict[str, list[str]]:
    orig = kb.mapping[cls]["primary"]
    alt = ALTERNATIVES[ds].get(cls, orig)
    direction = ["T1692.002"] if point == "cic_ied" and cls in DIRECTION_CLASSES else orig
    return {"original": orig, "alternative": alt, "lenient": sorted(set(orig) | set(alt)),
            "direction_aware": direction}


def list_scores(rec: list[str], ref: set[str]) -> dict[str, float]:
    hits = [int(m in ref) for m in rec]
    ideal = sum(1 / math.log2(j + 2) for j in range(min(5, len(ref))))
    return {"p_le5": sum(hits) / len(rec) if rec else 0.0,
            "p_at5": sum(hits) / 5,
            "ndcg5": sum(h / math.log2(j + 2) for j, h in enumerate(hits)) / ideal if ideal else 0.0}


def add_constant_lists(a: pd.DataFrame, kbs: dict, priors: dict) -> pd.DataFrame:
    ae = a[a["method"] == AE]
    extra = []
    for row in ae.itertuples():
        tgt = TARGET_SHORT[row.target]
        for method, tid in ((CONST, SOURCE_CONSTANT), (MAJ, TARGET_MAJORITY[tgt])):
            rec = retrieval(kbs[row.target], [tid], priors[row.target])
            extra.append({"target": row.target, "seed": row.seed, "point": row.point, "alert_id": row.alert_id,
                          "true_class": row.true_class, "method": method, "pred_techniques": tid,
                          "recommended": "|".join(rec)})
    return pd.concat([a, pd.DataFrame(extra)], ignore_index=True)


def score_alerts(a: pd.DataFrame) -> pd.DataFrame:
    kbs = {t: KnowledgeBase(dataset_of(t)) for t in a["target"].unique()}
    priors = {t: Counter(m for x in kb.attack["techniques"].values() for m in x["mitigations"]) for t, kb in kbs.items()}
    a = add_constant_lists(a, kbs, priors)
    rows = []
    for z in a.itertuples():
        kb, ds = kbs[z.target], dataset_of(z.target)
        refs = reference_techniques(ds, z.point, z.true_class, kb)
        rec = [m for m in str(z.recommended).split("|") if m]
        pred = set(str(z.pred_techniques).split("|")) - {"", "nan"}
        per_ref = {}
        for name in ("original", "alternative", "direction_aware"):
            per_ref[name] = list_scores(rec, ref_mitigations(kb, refs[name]))
        per_ref["lenient"] = {k: max(per_ref["original"][k], per_ref["alternative"][k]) for k in per_ref["original"]}
        for name in REFERENCES:
            rows.append({"target": TARGET_SHORT[z.target], "seed": int(z.seed), "alert_id": int(z.alert_id),
                         "class": z.true_class, "method": z.method, "reference": name, "list_len": len(rec),
                         "technique": int(bool(pred & set(refs[name]))), **per_ref[name]})
    return pd.DataFrame(rows)


def macro(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["technique", "p_le5", "p_at5", "ndcg5", "list_len"]
    per_seed = scored.groupby(["target", "method", "reference", "seed", "class"])[cols].mean() \
        .groupby(["target", "method", "reference", "seed"]).mean()
    return per_seed, per_seed.groupby(["target", "method", "reference"]).agg(["mean", "std"])


def reversed_pairs(names, x, y):
    out = []
    for i, j in itertools.combinations(range(len(names)), 2):
        if (x[i] - x[j]) * (y[i] - y[j]) < 0:
            hi, lo = (i, j) if x[i] > x[j] else (j, i)
            out.append((names[hi], names[lo]))
    return out


def rsi_rows(mean: pd.DataFrame, target: str) -> list[dict]:
    rows = []
    for k, methods in METHOD_SETS.items():
        def vec(ref, metric):
            return np.array([mean.loc[(target, m, ref), (metric, "mean")] for m in methods])

        names = [SHORT[m] for m in methods]
        base = vec("original", "p_le5")
        dims = {"reference": {r: vec(r, "p_le5") for r in REFERENCES[1:]},
                "precision": {"P@5 (original)": vec("original", "p_at5")}}
        for dim, conds in dims.items():
            taus = {c: kendalltau(base, v, variant="b").statistic for c, v in conds.items()}
            worst = min(taus, key=lambda c: taus[c])
            rev = reversed_pairs(names, base, conds[worst])
            rows.append({"target": target, "method_set": k, "dimension": dim, "rsi": taus[worst],
                         "worst_condition": worst, "reversed_pairs": len(rev), "total_pairs": len(methods) * (len(methods) - 1) // 2,
                         "reversed_with_ae": sum("AE rules" in p for p in rev),
                         "pairs_list": "; ".join(f"{a}>{b} under original P<=5 reverses" for a, b in rev),
                         "all_conditions_tau": json.dumps({c: round(float(t), 6) for c, t in taus.items()})})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", default=str(PROJECT_ROOT / "results" / "tables" / "exp05c_autoencoder_alerts.csv"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "jcp_revision"))
    ap.add_argument("--tag", default="task1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    usecols = ["target", "seed", "point", "alert_id", "role", "true_class", "method", "pred_techniques", "recommended"]
    alerts = Path(args.alerts)
    if not alerts.exists() and alerts.with_name(alerts.name + ".gz").exists():
        alerts = alerts.with_name(alerts.name + ".gz")  # archived compressed copy
    a = pd.read_csv(alerts, usecols=usecols, keep_default_na=False)
    a = a[(a["role"] == "held-out") & a["method"].isin([AE, CL, GEN, HYB, RND])].drop(columns="role")
    scored = score_alerts(a)
    per_seed, m = macro(scored)
    per_seed.to_csv(out / f"{args.tag}_per_seed.csv")
    ext = []
    for (tgt, method, ref), row in m.iterrows():
        ext.append({"target": tgt, "method": SHORT[method], "reference": ref,
                    "technique": "n/a" if method in NO_TECHNIQUE else row[("technique", "mean")],
                    "p_le5": row[("p_le5", "mean")], "p_at5": row[("p_at5", "mean")], "ndcg5": row[("ndcg5", "mean")],
                    "technique_sd": "n/a" if method in NO_TECHNIQUE else row[("technique", "std")],
                    "p_le5_sd": row[("p_le5", "std")], "p_at5_sd": row[("p_at5", "std")], "ndcg5_sd": row[("ndcg5", "std")]})
    ext = pd.DataFrame(ext)
    ext[["target", "method", "reference", "technique", "p_le5", "p_at5", "ndcg5"]].to_csv(
        out / f"{args.tag}_extended.csv", index=False)
    ext.to_csv(out / f"{args.tag}_extended_with_sd.csv", index=False)
    # Table 11: [min, max] over the four references
    t11 = []
    for (tgt, method), g in ext.groupby(["target", "method"], sort=False):
        tech = "n/a" if method in {SHORT[x] for x in NO_TECHNIQUE} else [g["technique"].astype(float).min(), g["technique"].astype(float).max()]
        t11.append({"target": tgt, "method": method,
                    "technique_min": "n/a" if tech == "n/a" else tech[0], "technique_max": "n/a" if tech == "n/a" else tech[1],
                    "p_le5_min": g["p_le5"].min(), "p_le5_max": g["p_le5"].max(),
                    "p_le5_argmin": g.loc[g["p_le5"].idxmin(), "reference"], "p_le5_argmax": g.loc[g["p_le5"].idxmax(), "reference"]})
    pd.DataFrame(t11).to_csv(out / f"{args.tag}_table11.csv", index=False)
    rsi = pd.DataFrame([r for t in ext["target"].unique() for r in rsi_rows(m, t)])
    rsi.to_csv(out / f"{args.tag}_rsi.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(ext[["target", "method", "reference", "technique", "p_le5", "p_at5", "ndcg5"]].round(3).to_string(index=False))
    print(pd.DataFrame(t11).round(3).to_string(index=False))
    print(rsi.drop(columns="all_conditions_tau").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
