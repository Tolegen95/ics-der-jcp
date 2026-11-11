"""Label CIC Modbus 2023 flows from the attack-tool logs.

1. Log messages are normalised to 9 attack classes.
2. Events of the same (class, target) closer than GAP_S are merged into episodes.
3. A flow is labelled with class C if it connects the scenario's attacker and the
   episode's target (any target if the log has none) and overlaps the episode window
   [first event - PAD_S, last event + PAD_S]. Other flows are Normal. This is the
   equivalent of ICS-Flow's NST strategy: attacker traffic, not every flow in the window.

The compromised HMI/IED also exchanges legitimate traffic, so attacker identity alone
is not enough; the time window and the target are both required.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_RAW, PROJECT_ROOT

BASE = DATA_RAW / "cicmodbus2023" / "Modbus Dataset" / "attack"
GAP_S = 5.0
PAD_S = 0.5

LOG_DIRS = {
    "cic_external": BASE / "external",
    "cic_scada": BASE / "compromised-scada",
    "cic_ied": BASE / "compromised-ied",
}

PATTERNS = [  # order matters
    (r"recon", "recon"),
    (r"query flood", "query_flooding"),
    (r"length manipulation", "length_manipulation"),
    (r"payload injection", "payload_injection"),
    (r"stacked modbus frames|frame stacking", "frame_stacking"),
    (r"brute force", "brute_force_write"),
    (r"baseline replay", "baseline_replay"),   # compromised IED replays baseline responses to the HMI
    (r"replay", "replay"),                     # attacker replays captured requests to the IEDs
    (r"delay", "delay_response"),
    (r"false data injection", "false_data_injection"),
]


def normalise(msg: str) -> str | None:
    m = str(msg).lower()
    for pat, cls in PATTERNS:
        if re.search(pat, m):
            return cls
    return None


def read_logs(scenario: str) -> pd.DataFrame:
    files = sorted(p for p in LOG_DIRS[scenario].rglob("*.csv") if "original" not in p.name)
    frames = []
    for f in files:
        d = pd.read_csv(f, dtype=str)
        d["file"] = f.name
        frames.append(d)
    log = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(log["Timestamp"], format="mixed")
    log["t"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()  # logs are UTC, like pcap epoch
    log["cls"] = log["Attack"].map(normalise)
    log["target"] = log["TargetIP"] if "TargetIP" in log else None
    unknown = log["cls"].isna().sum()
    if unknown:
        print(f"[{scenario}] {unknown} log rows with unknown attack text, e.g. "
              f"{log.loc[log.cls.isna(), 'Attack'].head(3).tolist()}")
    return log.dropna(subset=["cls"]).sort_values("t").reset_index(drop=True)


def episodes(log: pd.DataFrame) -> pd.DataFrame:
    rows = []
    log = log.assign(target=log["target"].fillna("*"))
    for (cls, tgt), g in log.groupby(["cls", "target"]):
        t = g["t"].to_numpy()
        cut = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_S)])
        for e in np.unique(cut):
            tt = t[cut == e]
            rows.append({"cls": cls, "target": tgt, "start": tt.min() - PAD_S, "end": tt.max() + PAD_S,
                         "events": len(tt)})
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def label(flows: pd.DataFrame, eps: pd.DataFrame, attacker: str) -> pd.DataFrame:
    """Label flows; when a flow overlaps several episodes the SHORTEST (most specific) one wins.

    Long background attacks (hours of brute-force writes) run concurrently with short ones
    (replay, frame stacking); 'first in time wins' would hide the short attacks.
    `n_episodes` records how many episodes overlapped the flow (label ambiguity).
    """
    flows = flows.copy()
    labels = np.full(len(flows), "Normal", dtype=object)
    episode = np.full(len(flows), -1)
    n_eps = np.zeros(len(flows), dtype=int)
    s_ip, r_ip = flows["sIPs"].fillna("").to_numpy(), flows["rIPs"].fillna("").to_numpy()
    involves_attacker = (s_ip == attacker) | (r_ip == attacker)
    peer = np.where(s_ip == attacker, r_ip, s_ip)
    fs, fe = flows["start"].to_numpy(), flows["end"].to_numpy()
    order = (eps["end"] - eps["start"]).sort_values(kind="stable").index
    for i in order:
        ep = eps.loc[i]
        hit = involves_attacker & (fs <= ep["end"]) & (fe >= ep["start"])
        if ep["target"] != "*":
            hit &= peer == ep["target"]
        n_eps += hit
        free = hit & (labels == "Normal")
        labels[free] = ep["cls"]
        episode[free] = i
    flows["label"], flows["episode"], flows["n_episodes"] = labels, episode, n_eps
    return flows


# Days whose attack log is unusable: compromised-scada 03-21 log was saved by Excel without date/hour
# (03-21-2023-1-original.csv), yet the capture shows ~59k coil writes that day -> unlabelable, excluded.
EXCLUDE_DAYS = {"cic_scada": {"2023-03-21"}}


def run(scenario: str, attacker: str) -> pd.DataFrame:
    flows = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / f"{scenario}.parquet")
    day = pd.to_datetime(flows["start"], unit="s").dt.strftime("%Y-%m-%d")
    excluded = day.isin(EXCLUDE_DAYS.get(scenario, set()))
    if excluded.any():
        print(f"[{scenario}] excluded {int(excluded.sum()):,} flows on unlabelable days")
    flows = flows[~excluded].reset_index(drop=True)
    eps = episodes(read_logs(scenario))
    out = label(flows, eps, attacker)
    out.to_parquet(PROJECT_ROOT / "data" / "processed" / f"{scenario}_labelled.parquet", index=False)
    eps.to_csv(PROJECT_ROOT / "data" / "processed" / f"{scenario}_episodes.csv", index=False)
    return out
