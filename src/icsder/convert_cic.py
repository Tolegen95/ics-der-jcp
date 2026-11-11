"""Convert CIC Modbus 2023 captures to ICSFlow-compatible flows (one parquet per scenario).
Run: .venv/bin/python -m src.icsder.convert_cic
"""

from __future__ import annotations

import re
import time
import argparse

from .data import DATA_RAW, PROJECT_ROOT
from .flowgen import convert_to_parquet

BASE = DATA_RAW / "cicmodbus2023" / "Modbus Dataset"
OUT = PROJECT_ROOT / "data" / "processed"

SCENARIOS = {
    # name: (folder with a capture that sees the attack traffic, description)
    "cic_external": (BASE / "attack/external/network-wide", "network-wide bridge capture"),
    "cic_scada": (BASE / "attack/compromised-scada/substation-wide-capture", "substation-wide capture"),
    "cic_ied": (BASE / "attack/compromised-ied/trust-scada-hmi/trust-scada-network-captures",
                "capture at the targeted (trusted) SCADA HMI"),
    "cic_benign": (BASE / "benign/network-wide-pcap-capture/network-wide", "network-wide bridge capture"),
}


def _part(p) -> int:
    m = re.search(r"-(\d+)\.pcap", p.name)
    return int(m.group(1)) if m else 0


def _first_ts(path) -> float:
    import struct
    with open(path, "rb") as fh:
        head = fh.read(24 + 16)
    endian = "<" if head[:4] in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    sec, frac = struct.unpack(endian + "II", head[24:32])
    return sec + frac / 1e6


def main(force: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (folder, desc) in SCENARIOS.items():
        out = OUT / f"{name}.parquet"
        if out.exists() and not force:
            print(f"skip {name} (exists)")
            continue
        # order by first packet time: part numbers are not chronological (e.g. substation-0 is the last day)
        files = sorted(folder.glob("*.pcap*"), key=lambda f: (_first_ts(f), _part(f)))
        if not files:
            raise FileNotFoundError(f"No PCAP files for {name}: {folder}")
        t0 = time.time()
        print(f"== {name}: {len(files)} files ({desc})", flush=True)
        tmp = out.with_suffix(".partial")
        n = convert_to_parquet([str(f) for f in files], tmp, 0.5, extra={"scenario": name})
        tmp.rename(out)
        print(f"   {n:,} flows in {time.time() - t0:.0f}s -> {out.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerate existing flows atomically from raw PCAP")
    main(parser.parse_args().force)
