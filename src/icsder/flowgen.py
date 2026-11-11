"""Fast re-implementation of ICSFlowGenerator (Dehlaghi-Ghadim et al., 2023) on dpkt.

Produces the same flow definition and the same 56 statistical features as the
original scapy tool (validated against it in `tests/test_flowgen_equivalence.py`),
so flows from ICS-Flow and from other pcaps (CIC Modbus 2023, own captures) share
one feature space. Adds Modbus/TCP fields (prefix `mb_`) used for explanations,
recommendations and posture indicators; these are not part of the ICS-Flow schema.

Flow definition (as in ICSFlowGenerator, use_port=False): key = (min(a, b), max(a, b),
protocol) with a/b the IP addresses (MAC for non-IP frames); a flow is closed
`interval` seconds after its first packet.

CLI: .venv/bin/python -m src.icsder.flowgen OUT.parquet PCAP [PCAP ...] [--interval 0.5]
"""

from __future__ import annotations

import argparse
import socket
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import dpkt
import pandas as pd

ETH_IP, ETH_ARP, ETH_IP6 = 0x0800, 0x0806, 0x86DD
MODBUS_PORT = 502
MB_READ = {1, 2, 3, 4}
MB_WRITE = {5, 6, 15, 16, 22}
MB_READWRITE = {23}
# UDP ports scapy decodes into protocol layers (DNS, mDNS, LLMNR, DHCP, NTP, NetBIOS, SNMP, ISAKMP, syslog, SSDP)
SCAPY_UDP_DISSECTED = {53, 5353, 5355, 67, 68, 546, 547, 123, 137, 138, 161, 162, 500, 4500, 514, 1900}


def _mac(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


def _r(x: float, n: int = 3) -> float:
    return round(x, n)


class _Pkt:
    __slots__ = ("t", "src", "dst", "smac", "dmac", "sip", "dip", "sport", "dport", "length", "payload",
                 "is_ip", "is_tcp", "ttl", "flags", "window", "seq", "ack", "frag", "mb")

    def __init__(self):
        self.sip = self.dip = self.sport = self.dport = None
        self.is_ip = self.is_tcp = False
        self.ttl = self.flags = self.window = self.seq = self.ack = 0
        self.frag = False
        self.mb = None


def _modbus(payload: bytes):
    """Parse one or more stacked Modbus/TCP ADUs. Returns list of (function_code, unit_id, mbap_len)."""
    out, i = [], 0
    while len(payload) - i >= 8:
        proto = int.from_bytes(payload[i + 2:i + 4], "big")
        length = int.from_bytes(payload[i + 4:i + 6], "big")
        if proto != 0 or length < 2:
            out.append(("bad", None, length))
            break
        out.append((payload[i + 7], payload[i + 6], length))
        i += 6 + length
    if 0 < len(payload) - i < 8 and out:
        out.append(("bad", None, len(payload) - i))
    return out


def parse(buf: bytes, t: float) -> tuple[_Pkt, tuple] | None:
    try:
        eth = dpkt.ethernet.Ethernet(buf)
    except (dpkt.UnpackError, dpkt.NeedData):
        return None
    p = _Pkt()
    p.t, p.length = t, len(buf)
    p.smac, p.dmac = _mac(eth.src), _mac(eth.dst)
    etype = eth.type
    if etype == ETH_IP and isinstance(eth.data, dpkt.ip.IP):
        ip = eth.data
        p.is_ip = True
        p.sip, p.dip = socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst)
        p.ttl = ip.ttl
        p.frag = bool(ip.off & dpkt.ip.IP_MF) or (ip.off & dpkt.ip.IP_OFFMASK) != 0
        if ip.p == dpkt.ip.IP_PROTO_TCP and isinstance(ip.data, dpkt.tcp.TCP):
            tcp = ip.data
            p.is_tcp = True
            proto = "IPV4-TCP"
            p.sport, p.dport = tcp.sport, tcp.dport
            p.flags, p.window, p.seq, p.ack = tcp.flags, tcp.win, tcp.seq, tcp.ack
            # scapy keeps Ethernet padding inside the TCP layer: segment = frame - eth - ip header
            seg_len = len(buf) - 14 - ip.hl * 4
            p.payload = seg_len - tcp.off * 4
            data = bytes(tcp.data)
            if data and MODBUS_PORT in (tcp.sport, tcp.dport):
                p.mb = (tcp.dport == MODBUS_PORT, _modbus(data))
        elif ip.p == dpkt.ip.IP_PROTO_UDP and isinstance(ip.data, dpkt.udp.UDP):
            proto = "IPV4-UDP"
            p.sport, p.dport = ip.data.sport, ip.data.dport
            # ICSFlowGenerator counts only undissected (Raw) UDP payload; scapy dissects these ports
            p.payload = 0 if {p.sport, p.dport} & SCAPY_UDP_DISSECTED else len(ip.data.data)
        elif ip.p == dpkt.ip.IP_PROTO_ICMP:
            proto, p.payload = "IPV4-ICMP", 0
        else:
            proto = f"IPV4-{ip.p}"
            p.payload = len(buf) - 14 - ip.hl * 4 - 8
        p.src, p.dst = p.sip, p.dip
    elif etype == ETH_IP6 and isinstance(eth.data, dpkt.ip6.IP6):
        ip6 = eth.data
        p.is_ip = True
        p.sip, p.dip = socket.inet_ntop(socket.AF_INET6, ip6.src), socket.inet_ntop(socket.AF_INET6, ip6.dst)
        p.ttl = ip6.hlim
        proto, p.payload = "IPV6", 0
        p.src, p.dst = p.sip, p.dip
    elif etype == ETH_ARP:
        proto, p.payload = "ARP", 0
        p.src, p.dst = p.smac, p.dmac
    else:
        proto, p.payload = f"ETH-{etype:#06x}", len(buf) - 14
        p.src, p.dst = p.smac, p.dmac
    key = (min(p.src, p.dst), max(p.src, p.dst), proto)
    return p, key


class _Flow:
    __slots__ = ("key", "src", "dst", "proto", "sen", "rec", "acc_s", "acc_r", "d_s", "d_r",
                 "smacs", "dmacs", "sips", "dips", "sports", "dports")

    def __init__(self, key):
        self.key = key
        self.src, self.dst, self.proto = key
        self.sen, self.rec = [], []
        self.acc_s, self.acc_r, self.d_s, self.d_r = {}, {}, [], []
        self.smacs, self.dmacs, self.sips, self.dips, self.sports, self.dports = set(), set(), set(), set(), set(), set()

    def add(self, p: _Pkt):
        forward = p.src == self.src
        (self.sen if forward else self.rec).append(p)
        if p.is_tcp:
            if forward:
                self.acc_s[p.ack] = p.t
                if p.seq in self.acc_r:
                    self.d_s.append(p.t - self.acc_r[p.seq])
            else:
                self.acc_r[p.ack] = p.t
                if p.seq in self.acc_s:
                    self.d_r.append(p.t - self.acc_s[p.seq])
        a, b = (p, True) if forward else (p, False)
        if b:
            self.smacs.add(a.smac); self.dmacs.add(a.dmac)
            if a.is_ip:
                self.sips.add(a.sip); self.dips.add(a.dip)
                if a.sport is not None:
                    self.sports.add(str(a.sport)); self.dports.add(str(a.dport))
        else:
            self.smacs.add(a.dmac); self.dmacs.add(a.smac)
            if a.is_ip:
                self.sips.add(a.dip); self.dips.add(a.sip)
                if a.sport is not None:
                    self.sports.add(str(a.dport)); self.dports.add(str(a.sport))

    def row(self, ref_time: float) -> dict:
        if not self.sen:  # only received packets: swap directions (as in ICSFlowGenerator)
            self.src, self.dst = self.dst, self.src
            self.sen, self.rec = self.rec, self.sen
            self.d_s, self.d_r = self.d_r, self.d_s
            self.smacs, self.dmacs = self.dmacs, self.smacs
            self.sips, self.dips = self.dips, self.sips
            self.sports, self.dports = self.dports, self.sports
        start = min(x[0].t for x in (self.sen, self.rec) if x)
        end = max(x[-1].t for x in (self.sen, self.rec) if x)
        window = end - start + 0.000001
        r = {"sAddress": self.src, "rAddress": self.dst,
             "sMACs": "|".join(self.smacs), "rMACs": "|".join(self.dmacs),
             "sIPs": "|".join(self.sips), "rIPs": "|".join(self.dips),
             "sPorts": "|".join(sorted(self.sports)), "rPorts": "|".join(sorted(self.dports)),
             "protocol": self.proto,
             "startDate": str(datetime.utcfromtimestamp(start)), "endDate": str(datetime.utcfromtimestamp(end)),
             "start": _r(start, 6), "end": _r(end, 6),
             "startOffset": _r(start - ref_time, 6), "endOffset": _r(end - ref_time, 6),
             "duration": _r(window, 6)}
        for pre, pk, dl in (("s", self.sen, self.d_s), ("r", self.rec, self.d_r)):
            n = len(pk)
            lens = [x.length for x in pk]
            pays = [x.payload for x in pk]
            r[f"{pre}Packets"] = n
            r[f"{pre}BytesSum"] = sum(lens)
            r[f"{pre}BytesMax"] = _r(max(lens)) if n else None
            r[f"{pre}BytesMin"] = min(lens) if n else None
            r[f"{pre}BytesAvg"] = _r(_r(sum(lens) / n)) if n else None
            r[f"{pre}Load"] = _r(sum(lens) * 8 / window)
            r[f"{pre}PayloadSum"] = sum(pays)
            r[f"{pre}PayloadMax"] = _r(max(pays)) if n else None
            r[f"{pre}PayloadMin"] = min(pays) if n else None
            r[f"{pre}PayloadAvg"] = _r(sum(pays) / n) if n else None
            r[f"{pre}InterPacketAvg"] = (pk[-1].t - pk[0].t) / (n - 1) if n > 1 else None
            tcp = n > 0 and pk[0].is_tcp
            r[f"{pre}ttl"] = _r(sum(x.ttl for x in pk) / n) if tcp and pk[0].is_ip else None
            for name, bit in (("Ack", dpkt.tcp.TH_ACK), ("Urg", dpkt.tcp.TH_URG), ("Fin", dpkt.tcp.TH_FIN),
                              ("Psh", dpkt.tcp.TH_PUSH), ("Syn", dpkt.tcp.TH_SYN), ("Rst", dpkt.tcp.TH_RST)):
                r[f"{pre}{name}Rate"] = _r(sum(1 for x in pk if x.flags & bit) / n) if tcp else None
            r[f"{pre}WinTCP"] = _r(sum(x.window for x in pk) / n) if tcp else None
            r[f"{pre}FragmentRate"] = sum(int(x.frag) for x in pk) / n if n and pk[0].is_ip else None
            r[f"{pre}AckDelayMax"] = _r(max(dl)) if dl else None
            r[f"{pre}AckDelayMin"] = _r(min(dl)) if dl else None
            r[f"{pre}AckDelayAvg"] = _r(sum(dl) / len(dl), 6) if dl else None
        r.update(self._modbus_features())
        return r

    def _modbus_features(self) -> dict:
        req = rsp = reads = writes = rw = exc = bad = stacked = 0
        bad_req = bad_rsp = stacked_req = stacked_rsp = 0
        fcs = set()
        for p in self.sen + self.rec:
            if p.mb is None:
                continue
            is_req, frames = p.mb
            if len(frames) > 1:
                stacked += 1
                stacked_req += int(is_req)
                stacked_rsp += int(not is_req)
            for fc, _, _ in frames:
                if fc == "bad":
                    bad += 1
                    bad_req += int(is_req)
                    bad_rsp += int(not is_req)
                    continue
                fcs.add(fc)
                if is_req:
                    req += 1
                    reads += fc in MB_READ
                    writes += fc in MB_WRITE
                    rw += fc in MB_READWRITE
                else:
                    rsp += 1
                    exc += fc >= 0x80
        return {"mb_requests": req, "mb_responses": rsp, "mb_reads": reads, "mb_writes": writes,
                "mb_readwrites": rw, "mb_exceptions": exc, "mb_malformed": bad, "mb_stacked_pkts": stacked,
                "mb_malformed_requests": bad_req, "mb_malformed_responses": bad_rsp,
                "mb_stacked_request_pkts": stacked_req, "mb_stacked_response_pkts": stacked_rsp,
                "mb_function_codes": "|".join(str(x) for x in sorted(fcs))}


def iter_pcap(path: str):
    with open(path, "rb") as f:
        try:
            reader = dpkt.pcap.Reader(f)
        except ValueError:
            f.seek(0)
            reader = dpkt.pcapng.Reader(f)
        for ts, buf in reader:
            yield float(ts), buf


def convert(paths: list[str], interval: float = 0.5, progress: int = 1_000_000):
    """Yield flow rows for packets of `paths` (processed in the given order)."""
    open_flows: "OrderedDict[tuple, tuple[float, _Flow]]" = OrderedDict()
    ref_time = None
    n = 0
    last_t = None
    for path in paths:
        for t, buf in iter_pcap(path):
            if ref_time is None:
                ref_time = t
            if last_t is not None and t < last_t - interval:
                # time went backwards (captures out of order): close everything open
                for _, (_, fl) in open_flows.items():
                    yield fl.row(ref_time)
                open_flows.clear()
            last_t = t if last_t is None else max(last_t, t) if t >= last_t - interval else t
            while open_flows:
                k, (t0, fl) = next(iter(open_flows.items()))
                if t0 + interval < t:
                    open_flows.popitem(last=False)
                    yield fl.row(ref_time)
                else:
                    break
            parsed = parse(buf, t)
            n += 1
            if progress and n % progress == 0:
                print(f"  {n:,} packets", file=sys.stderr)
            if parsed is None:
                continue
            p, key = parsed
            if key not in open_flows:
                open_flows[key] = (t, _Flow(key))
            open_flows[key][1].add(p)
    for _, (_, fl) in open_flows.items():
        yield fl.row(ref_time)


STRING_COLUMNS = ["sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs", "sPorts", "rPorts", "protocol",
                  "startDate", "endDate", "mb_function_codes"]


def _typed(rows: list[dict], extra: dict | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c in STRING_COLUMNS:
            df[c] = df[c].astype("string")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for k, v in (extra or {}).items():
        df[k] = pd.Series([v] * len(df), dtype="string")
    return df


def convert_to_parquet(paths: list[str], out: str | Path, interval: float = 0.5, chunk: int = 200_000,
                       extra: dict | None = None, progress: int = 5_000_000) -> int:
    """Stream flows to a parquet file in chunks (memory stays bounded for large captures)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer, schema, buf, total = None, None, [], 0

    def flush():
        nonlocal writer, schema, buf, total
        if not buf:
            return
        table = pa.Table.from_pandas(_typed(buf, extra), preserve_index=False)
        if writer is None:
            schema = table.schema
            writer = pq.ParquetWriter(str(out), schema)
        else:
            table = table.select(schema.names).cast(schema)
        writer.write_table(table)
        total += len(buf)
        buf = []

    for row in convert(paths, interval, progress=progress):
        buf.append(row)
        if len(buf) >= chunk:
            flush()
    flush()
    if writer is not None:
        writer.close()
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pcaps", nargs="+")
    ap.add_argument("--interval", type=float, default=0.5)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = convert_to_parquet(a.pcaps, a.out, a.interval)
    print(f"{n:,} flows -> {a.out}")


if __name__ == "__main__":
    main()
