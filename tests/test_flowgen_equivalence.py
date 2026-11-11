"""Check that src.icsder.flowgen reproduces the original ICSFlowGenerator features.

Runs the original scapy implementation (tools/ICSFlow/src, AgentExtractor) and ours on
the same pcap and compares every shared feature of every flow.
Run: .venv/bin/python tests/test_flowgen_equivalence.py SAMPLE.pcap
"""

from __future__ import annotations

import math
import queue
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "ICSFlow" / "src"))

from AgentExtractor import AgentExtractor  # noqa: E402  (original tool)
from Enums import FlowGeneratorActions  # noqa: E402

from src.icsder.flowgen import convert  # noqa: E402

import utils.transport
import utils.session
FEATURES = ["duration", "sPackets", "rPackets", "sBytesSum", "rBytesSum", "sBytesMax", "rBytesMax",
            "sBytesMin", "rBytesMin", "sBytesAvg", "rBytesAvg", "sLoad", "rLoad", "sPayloadSum",
            "rPayloadSum", "sPayloadMax", "rPayloadMax", "sPayloadMin", "rPayloadMin", "sPayloadAvg",
            "rPayloadAvg", "sInterPacketAvg", "rInterPacketAvg", "sttl", "rttl", "sAckRate", "rAckRate",
            "sUrgRate", "rUrgRate", "sFinRate", "rFinRate", "sPshRate", "rPshRate", "sSynRate", "rSynRate",
            "sRstRate", "rRstRate", "sWinTCP", "rWinTCP", "sFragmentRate", "rFragmentRate", "sAckDelayMax",
            "rAckDelayMax", "sAckDelayMin", "rAckDelayMin", "sAckDelayAvg", "rAckDelayAvg"]


def original(pcap: str, interval: float) -> pd.DataFrame:
    out = queue.Queue()
    AgentExtractor(FlowGeneratorActions.CONVERT, pcap, interval, out).extract()
    rows = []
    while not out.empty():
        fl = out.get()
        fl.compute_parameters()
        rows.append(dict(fl.parameters))
    return pd.DataFrame(rows)


def num(v):
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def main() -> None:
    pcap, interval = sys.argv[1], 0.5
    a = original(pcap, interval)
    b = pd.DataFrame(list(convert([pcap], interval, progress=0)))
    print(f"flows: original={len(a)} ours={len(b)}")
    key = ["sAddress", "rAddress", "start"]
    a["start"] = a["start"].astype(float).round(6)
    b["start"] = b["start"].astype(float).round(6)
    m = a.merge(b, on=key, suffixes=("_o", "_n"), how="outer", indicator=True)
    print(m["_merge"].value_counts().to_dict())
    if len(a) != len(b) or (m["_merge"] != "both").any() or len(m) != len(a):
        raise AssertionError("Flow counts/keys differ from the reference generator")
    both = m[m["_merge"] == "both"]
    bad = {}
    for f in FEATURES:
        diff = 0
        for x, y in zip(both[f + "_o"], both[f + "_n"]):
            x, y = num(x), num(y)
            if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-6 * max(1, abs(x))):
                diff += 1
        if diff:
            bad[f] = diff
    print("features with mismatches:", bad or "none")
    if bad:
        f = next(iter(bad))
        sub = both[[*key, "protocol_o", f + "_o", f + "_n"]]
        print(sub[sub[f + "_o"].map(num) != sub[f + "_n"].map(num)].head(8).to_string())
        raise AssertionError(f"Reference feature mismatches: {bad}")


if __name__ == "__main__":
    main()
