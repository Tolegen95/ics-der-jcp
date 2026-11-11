"""Print any table of the article from the saved outputs in results/ (no model fitting).

Usage:  python -m src.icsder.tables 4        (one table)
        python -m src.icsder.tables all      (all tables)
Tables 1-2 come from kb/; 3-10 from results/{tables,revision,minor_revision,round3}; 11-12 from
results/jcp_revision/task1_*; 13 from results/jcp_revision/task2_reruns.csv. Compressed outputs (*.csv.gz)
are read directly.
"""

from __future__ import annotations

import sys

import pandas as pd
import yaml

from .data import PROJECT_ROOT

R = PROJECT_ROOT / "results"
AE, CL, GEN, HYB, RND = ("AE + error attribution + rules", "cross-dataset classifier", "generic top-5",
                         "hybrid (3 evidence + 2 generic)", "random")
TGT = {"CIC (unknown to model)": "IED", "ICS-Flow (unknown to model)": "ICS"}


def read(rel: str, **kw) -> pd.DataFrame:
    p = R / rel
    return pd.read_csv(p if p.exists() else p.with_name(p.name + ".gz"), **kw)


def pm(s: pd.Series, d: int = 3) -> str:
    return f"{s.mean():.{d}f} ± {s.std():.{d}f}"


def t1():
    rules = yaml.safe_load((PROJECT_ROOT / "kb" / "evidence_rules_v1.yaml").read_text())
    rows = [{"Technique": t, "High": ", ".join(k for k, v in r["features"].items() if v == "high"),
             "Low": ", ".join(k for k, v in r["features"].items() if v == "low")} for t, r in rules.items()]
    return pd.DataFrame(rows)


def t2():
    return read("revision/all_mappings.csv").drop(columns="evidence")


def t3():
    r = read("tables/exp06_detector_baselines_runs.csv")
    r = r[r["detector"] == "Autoencoder"]
    return r.groupby("dataset").agg(roc_auc=("auc", lambda s: pm(s, 4)),
                                    baseline_threshold_fpr=("fpr_at_baseline_thr", lambda s: pm(s, 4))).reset_index()


def t4():
    m = read("revision/rank_metrics_macro.csv", header=[0, 1], index_col=[0, 1]).xs("mean", axis=1, level=1)
    m = m[["technique", "p_variable", "p_fixed", "ndcg5"]].rename(columns={"p_variable": "P<=5", "p_fixed": "P@5", "ndcg5": "nDCG@5"})
    m.index = m.index.set_levels([m.index.levels[0].map(TGT), m.index.levels[1]])
    return m.round(3)


def t5():
    cov = read("revision/episode_coverage.csv")
    support = cov[cov["seed"] == 0].groupby(["target", "class"])["flow_n"].sum().rename("test_n")
    al = read("revision/rank_metrics_alerts.csv")
    al = al[al["method"] == AE]
    alert_n = al.groupby(["target", "seed", "class"]).size().unstack("seed").reindex(support.index).fillna(0)
    cls = al.groupby(["target", "class", "seed"])[["technique", "p_variable"]].mean().groupby(["target", "class"])
    out = pd.DataFrame({"test_n": support,
                        "alert_n": alert_n.apply(lambda r: f"{r.mean():.1f} ± {r.std():.1f}", axis=1),
                        "technique": cls["technique"].agg(lambda s: pm(s)),
                        "P<=5": cls["p_variable"].agg(lambda s: pm(s))}).fillna("n/a")
    out.index = out.index.set_levels([out.index.levels[0].map(TGT), out.index.levels[1]])
    return out


def t6():
    c = read("revision/episode_coverage.csv")
    g = c.groupby(["target", "seed"]).agg(groups=("episode", "size"), detected=("detected_episode", "sum"),
                                          relevant=("relevant_episode", "sum")).reset_index()
    g["det_pct"], g["rel_pct"] = 100 * g["detected"] / g["groups"], 100 * g["relevant"] / g["groups"]
    out = g.groupby("target").agg(groups=("groups", "first"), detected_n=("detected", lambda s: pm(s, 1)),
                                  detected_pct=("det_pct", lambda s: pm(s, 1)), relevant_n=("relevant", lambda s: pm(s, 1)),
                                  relevant_pct=("rel_pct", lambda s: pm(s, 1)))
    out.index = out.index.map(TGT)
    return out


def t7():
    e = pd.read_csv(R / "jcp_revision/task1_extended.csv")
    p = e[e["method"].isin(["AE rules", "Source classifier", "Generic"])]
    tech = p.pivot_table(index=["target", "reference"], columns="method", values="technique", aggfunc="first")
    prec = p.pivot_table(index=["target", "reference"], columns="method", values="p_le5")
    out = pd.DataFrame({"AE tech": tech["AE rules"], "CL tech": tech["Source classifier"],
                        "AE P<=5": prec["AE rules"], "CL P<=5": prec["Source classifier"], "Generic P<=5": prec["Generic"]})
    return out.apply(pd.to_numeric).round(3)


def t8():
    h = read("minor_revision/hierarchical_effects.csv")
    h = h[(h["comparator"] == GEN) & h["metric"].isin(["p_variable", "p_fixed"])].copy()
    h["G"] = h["generator"].map({AE: "AE", CL: "CL"})
    h["ci"] = h.apply(lambda r: f"[{r['low']:+.3f}, {r['high']:+.3f}]", axis=1)
    out = h.pivot_table(index=["target", "G", "metric"], columns="design", values="ci", aggfunc="first")
    # Delta = seed-macro contrast (as in the article), i.e. the point of the seeds x episodes design
    d = h[h["design"] == "seeds x episodes fixed classes"].set_index(["target", "G", "metric"])["difference"].round(3)
    out.insert(0, "delta", d)
    out.index = out.index.set_levels([out.index.levels[0].map(TGT), out.index.levels[1], out.index.levels[2]])
    return out


def t9():
    f = read("revision/false_alert_diagnostics.csv")
    f["fpr_pct"] = 100 * f["false_alerts"] / f["normal_flows"]
    f["specific_pct"] = 100 * f["specific_fraction"]
    out = f.groupby("target").agg(false_alerts=("false_alerts", lambda s: pm(s, 1)), fpr_pct=("fpr_pct", lambda s: pm(s, 2)),
                                  specific_pct=("specific_pct", lambda s: pm(s, 1)),
                                  per_span_hour=("false_alerts_per_span_hour", lambda s: pm(s, 1)))
    out.index = out.index.map(TGT)
    return out


def t10():
    """Rows '0.5 s' and '1.0 s' use the classes with alerts in each window; '1.0 s*' the common six-class set."""
    m = read("minor_revision/window_1s_macro.csv", header=[0, 1], index_col=0).xs("mean", axis=1, level=1)
    avail = m[["technique_hit", "precision_at_5", "p_fixed"]].copy()
    avail.index = pd.MultiIndex.from_product([["1.0 s"], avail.index])
    half = read("revision/rank_metrics_macro.csv", header=[0, 1], index_col=[0, 1]).xs("mean", axis=1, level=1)
    half = half.loc["CIC (unknown to model)"].rename(columns={"technique": "technique_hit", "p_variable": "precision_at_5"})
    half = half.loc[[AE, CL, GEN], ["technique_hit", "precision_at_5", "p_fixed"]]
    half.index = pd.MultiIndex.from_product([["0.5 s"], half.index])
    w = read("round3/window_common_classes.csv")
    w = w[(w["window"] == "1.0 s") & w["metric"].isin(["technique_hit", "precision_at_5", "p_fixed"])]
    common = w.pivot_table(index="method", columns="metric", values="mean")
    common.index = pd.MultiIndex.from_product([["1.0 s*"], common.index])
    out = pd.concat([half, avail.loc[avail.index.get_level_values(1).isin([AE, CL, GEN])], common])
    return out.rename(columns={"technique_hit": "technique", "precision_at_5": "P<=5", "p_fixed": "P@5"}).round(3)


def t11():
    return pd.read_csv(R / "jcp_revision/task1_table11.csv").round(3)


def t12():
    r = pd.read_csv(R / "jcp_revision/task1_rsi.csv")
    return r[["target", "method_set", "dimension", "rsi", "worst_condition", "reversed_pairs", "total_pairs",
              "reversed_with_ae"]].round(3)


def t13():
    r = pd.read_csv(R / "jcp_revision/task2_reruns.csv")
    keep = ["AE_technique", "AE_p_le5", "AE_p_at5", "normal_flow_fpr", "RSI6_precision", "RSI6_reference",
            "detected_attack_flows", "false_alerts_per_span_hour"]
    r = r[r["metric"].isin(keep)].copy()
    r["value"] = r.apply(lambda x: f"{float(x['mean']):.3f}" + (f" ± {float(x['sd']):.3f}" if str(x["sd"]) not in ("", "nan") else ""), axis=1)
    return r.pivot_table(index=["target", "condition", "seeds"], columns="metric", values="value", aggfunc="first")[keep]


TABLES = {1: t1, 2: t2, 3: t3, 4: t4, 5: t5, 6: t6, 7: t7, 8: t8, 9: t9, 10: t10, 11: t11, 12: t12, 13: t13}


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 80)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for n in (TABLES if which == "all" else [int(which)]):
        print(f"\n=== Table {n} ===")
        print(TABLES[n]().to_string())


if __name__ == "__main__":
    main()
