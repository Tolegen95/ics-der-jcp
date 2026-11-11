"""Causal host-context features for flows.

A single ARP request looks the same whether it belongs to an IP scan or to background
traffic; what differs is how many hosts the source probes within a short window.
Every feature below uses only flows that started *before* the current flow, so the
features can be computed online.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

WINDOWS_S = (5.0, 30.0)


def _source_stats(t: np.ndarray, key: np.ndarray, other: np.ndarray, is_arp: np.ndarray, window: float):
    """For each row: #flows, #distinct `other`, #ARP flows of the same `key` in [t - window, t)."""
    n = len(t)
    count = np.zeros(n)
    uniq = np.zeros(n)
    arp = np.zeros(n)
    hist: dict = defaultdict(deque)        # key -> deque of (t, other, is_arp)
    seen: dict = defaultdict(lambda: defaultdict(int))
    i = 0
    while i < n:
        j = i + 1
        while j < n and t[j] == t[i]:
            j += 1
        # Equal-start flows must not enter one another's strictly prior history.
        for k_i in range(i, j):
            k = key[k_i]
            q, s = hist[k], seen[k]
            while q and q[0][0] < t[k_i] - window:
                _, o, _ = q.popleft()
                s[o] -= 1
                if s[o] == 0:
                    del s[o]
            count[k_i] = len(q)
            uniq[k_i] = len(s)
            arp[k_i] = sum(1 for _, _, a in q if a) if q else 0
        for k_i in range(i, j):
            k = key[k_i]
            hist[k].append((t[k_i], other[k_i], is_arp[k_i]))
            seen[k][other[k_i]] += 1
        i = j
    return count, uniq, arp


def host_ids(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One id per host for both IP and ARP flows.

    ARP flows carry only MAC addresses, so each MAC is mapped to the IP it uses in IP
    flows; MACs never seen with an IP (e.g. broadcast) keep the MAC as their id.
    """
    mac_to_ip: dict[str, str] = {}
    for mac_col, ip_col in (("sMACs", "sIPs"), ("rMACs", "rIPs")):
        pairs = df[[mac_col, ip_col]].dropna().astype(str)
        pairs = pairs[(pairs[mac_col] != "") & (pairs[ip_col] != "")
                      & ~pairs[mac_col].str.contains(r"[|/]") & ~pairs[ip_col].str.contains(r"[|/]")]
        for mac, ip in pairs.drop_duplicates().itertuples(index=False):
            mac_to_ip.setdefault(mac, ip)

    def resolve(ip_col: str, mac_col: str) -> np.ndarray:
        ip = df[ip_col]
        mac = df[mac_col].astype(str)
        valid_ip = ip.notna() & ip.astype(str).ne("")
        return np.where(valid_ip, ip.astype(str), mac.map(lambda m: mac_to_ip.get(m, m)))

    return resolve("sIPs", "sMACs"), resolve("rIPs", "rMACs")


def add_context_features(df: pd.DataFrame, windows=WINDOWS_S) -> pd.DataFrame:
    """Return a frame of context features aligned with ``df`` (which must be sorted by `start`)."""
    t = df["start"].to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Context requires finite, nondecreasing start timestamps")
    # The inventory resolver host_ids() sees the whole frame. For model inputs,
    # resolve ARP identities using only bindings learned from earlier flows.
    src, dst = causal_host_ids(df)
    is_arp = (df["protocol"].astype(str) == "ARP").to_numpy()
    out = {}
    for w in windows:
        tag = f"{int(w)}s"
        c, u, a = _source_stats(t, src, dst, is_arp, w)
        out[f"ctx_src_flows_{tag}"] = c
        out[f"ctx_src_uniq_dst_{tag}"] = u
        out[f"ctx_src_arp_{tag}"] = a
        c, u, _ = _source_stats(t, dst, src, is_arp, w)
        out[f"ctx_dst_flows_{tag}"] = c
        out[f"ctx_dst_uniq_src_{tag}"] = u
    return pd.DataFrame(out, index=df.index)


def causal_host_ids(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    known: dict[str, str] = {}
    src, dst = [], []
    times = df["start"].to_numpy()
    columns = df[["sIPs", "rIPs", "sMACs", "rMACs"]].itertuples(index=False, name=None)
    pending, previous = [], None
    for t, (sip, rip, smac, rmac) in zip(times, columns):
        if previous is not None and t != previous:
            for mac, ip in pending:
                known.setdefault(mac, ip)
            pending = []
        for ip, mac, out in ((sip, smac, src), (rip, rmac, dst)):
            ip = str(ip) if pd.notna(ip) and str(ip) else None
            mac = str(mac) if pd.notna(mac) else ""
            out.append(ip if ip is not None else known.get(mac, mac))
            if ip and mac and not any(c in ip + mac for c in "|/"):
                pending.append((mac, ip))
        previous = t
    return np.asarray(src, dtype=object), np.asarray(dst, dtype=object)
