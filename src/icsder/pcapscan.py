"""Fast pcap header scan: packet count and time range without parsing payloads."""
import struct
import sys


def scan(path: str):
    with open(path, "rb") as f:
        gh = f.read(24)
        magic = gh[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            endian, nano = "<", magic == b"\x4d\x3c\xb2\xa1"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            endian, nano = ">", magic == b"\xa1\xb2\x3c\x4d"
        else:
            return None
        n, first, last = 0, None, None
        while True:
            h = f.read(16)
            if len(h) < 16:
                break
            sec, frac, incl, _ = struct.unpack(endian + "IIII", h)
            t = sec + frac / (1e9 if nano else 1e6)
            first = t if first is None else first
            last = t
            n += 1
            f.seek(incl, 1)
    return n, first, last


if __name__ == "__main__":
    import datetime as dt
    for p in sys.argv[1:]:
        r = scan(p)
        if r is None:
            print("NOT PCAP", p)
            continue
        n, a, b = r
        fmt = lambda x: dt.datetime.utcfromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S") if x else "-"
        print(f"{n:9d} pkts  {fmt(a)} -> {fmt(b)} UTC  {p}")
