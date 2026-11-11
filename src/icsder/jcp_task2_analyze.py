"""JCP revision, Task 2 analysis: endpoints of the rerun under conditions A (95th) and B (99th).

Seed sets: 0-2 (control: condition A must reproduce Tables 4, 7, 9 and Task 1) and 0-9.
Scoring and RSI reuse src/icsder/jcp_task1 (same metric definitions, Section 3.7).
Run after jcp_task2: .venv/bin/python -m src.icsder.jcp_task2_analyze
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .jcp_task1 import AE, CL, GEN, SHORT, TARGET_SHORT, macro, rsi_rows, score_alerts

D = PROJECT_ROOT / "results" / "jcp_revision"
T2 = D / "task2"
HELD_OUT_POINT = {"IED": "cic_ied", "ICS": "icsflow"}
SEED_SETS = {"0-2": [0, 1, 2], "0-9": list(range(10))}


def load(kind: str, cond: str) -> pd.DataFrame:
    """Per-seed files written by jcp_task2; falls back to the archived combined file (seeds 0-9)."""
    files = sorted(glob.glob(str(T2 / f"{kind}_{cond}_seed[0-9]_*.csv")))
    if not files:
        files = sorted(glob.glob(str(T2 / f"{kind}_{cond}_seeds0-9.csv*")))
    return pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)


def ms(x: pd.Series) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def main() -> None:
    groups = pd.read_csv(T2 / "attack_episode_groups.csv")
    groups["target"] = groups["target"].map(TARGET_SHORT)
    rows, per_seed_rows, lemma_rows, rsi_all = [], [], [], []
    for cond in ("A", "B"):
        alerts_all = load("alerts", cond)
        det_all = load("detection", cond)
        det_all["target"] = det_all["target"].map(TARGET_SHORT)
        det_all = det_all[det_all.apply(lambda r: r["point"] == HELD_OUT_POINT[r["target"]], axis=1)]
        scored_all = score_alerts(alerts_all.drop(columns=["condition", "role", "episode_group"]))
        for sset, seeds in SEED_SETS.items():
            sc = scored_all[scored_all["seed"].isin(seeds)]
            per_seed, m = macro(sc)
            for tgt in ("IED", "ICS"):
                def add(metric, values):
                    mean, sd = ms(pd.Series(values))
                    rows.append({"target": tgt, "condition": cond, "seeds": sset, "metric": metric, "mean": mean, "sd": sd})
                    for s, v in zip(seeds, values):
                        per_seed_rows.append({"target": tgt, "condition": cond, "seeds": sset, "metric": metric, "seed": s, "value": v})

                ps = per_seed.loc[tgt]
                for method, label, metrics in ((AE, "AE", ["technique", "p_le5", "p_at5", "ndcg5"]),
                                               (CL, "CL", ["technique", "p_le5", "p_at5"]), (GEN, "Generic", ["p_le5", "p_at5"])):
                    for metric in metrics:
                        add(f"{label}_{metric}", [ps.loc[(method, "original", s), metric] for s in seeds])
                det = det_all[(det_all["target"] == tgt) & det_all["seed"].isin(seeds)].sort_values("seed")
                add("detected_attack_flows", det["attack_alerts"].tolist())
                add("total_attack_flows", det["attacks"].tolist())
                add("false_alerts", det["false_alerts"].tolist())
                add("normal_flow_fpr", (det["false_alerts"] / det["normal"]).tolist())
                add("specific_share", (det["specific_false_alerts"] / det["false_alerts"].clip(lower=1)).tolist())
                add("false_alerts_per_span_hour", (det["false_alerts"] / det["span_hours"]).tolist())
                add("roc_auc", det["auc"].tolist())
                missed = sorted({c for v in det["missed_classes"] for c in str(v).split("|") if c and c != "nan"})
                rows.append({"target": tgt, "condition": cond, "seeds": sset, "metric": "classes_without_alerts_any_seed",
                             "mean": "|".join(missed) or "none", "sd": ""})
                # episode coverage (all held-out attack episode groups in the denominator)
                g = groups[groups["target"] == tgt]
                ae_rows = sc[(sc["target"] == tgt) & (sc["method"] == AE) & (sc["reference"] == "original")]
                cov_det, cov_rel = [], []
                for s in seeds:
                    a_s = ae_rows[ae_rows["seed"] == s]
                    alerted = set(a_s["alert_id"])
                    relevant = set(a_s.loc[a_s["p_le5"] > 0, "alert_id"])
                    ids = g["alert_ids"].map(json.loads)
                    cov_det.append(float(np.mean([any(i in alerted for i in x) for x in ids])))
                    cov_rel.append(float(np.mean([any(i in relevant for i in x) for x in ids])))
                add("episodes_detected_share", cov_det)
                add("episodes_relevant_share", cov_rel)
                rows.append({"target": tgt, "condition": cond, "seeds": sset, "metric": "episode_groups",
                             "mean": len(g), "sd": ""})
                # RSI (6 methods) over references and precision conventions + reversed pairs
                for r in rsi_rows(m, tgt):
                    r.update({"condition": cond, "seeds": sset})
                    rsi_all.append(r)
                    if r["method_set"] == 6:
                        rows.append({"target": tgt, "condition": cond, "seeds": sset,
                                     "metric": f"RSI6_{r['dimension']}", "mean": r["rsi"], "sd": ""})
                        rows.append({"target": tgt, "condition": cond, "seeds": sset,
                                     "metric": f"RSI6_{r['dimension']}_reversed_total_withAE",
                                     "mean": f"{r['reversed_pairs']}/{r['total_pairs']}; {r['reversed_with_ae']}/5 with AE "
                                             f"({r['worst_condition']})", "sd": ""})
                # Lemma 1 condition: does P<=5(Generic) lie in (P@5(m), P<=5(m))?
                gen = m.loc[(tgt, GEN, "original"), ("p_le5", "mean")]
                for method in (AE, CL):
                    pl, pa = m.loc[(tgt, method, "original"), ("p_le5", "mean")], m.loc[(tgt, method, "original"), ("p_at5", "mean")]
                    inside = pa < gen < pl
                    observed = (pl > gen) and (pa < m.loc[(tgt, GEN, "original"), ("p_at5", "mean")])
                    lemma_rows.append({"target": tgt, "condition": cond, "seeds": sset, "method": SHORT[method],
                                       "p_at5": pa, "p_le5": pl, "generic_p_le5": gen, "condition_holds": inside,
                                       "reversal_observed": observed, "consistent": inside == observed})
    res = pd.DataFrame(rows)
    res.to_csv(D / "task2_reruns.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(D / "task2_reruns_per_seed.csv", index=False)
    pd.DataFrame(rsi_all).to_csv(D / "task2_rsi.csv", index=False)
    pd.DataFrame(lemma_rows).to_csv(D / "task2_lemma1.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 70)
    show = res.copy()
    show["mean"] = show["mean"].map(lambda v: round(v, 4) if isinstance(v, float) else v)
    show["sd"] = show["sd"].map(lambda v: round(v, 4) if isinstance(v, float) else v)
    print(show.to_string(index=False))
    print(pd.DataFrame(lemma_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
