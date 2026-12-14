"""Which came first inside a 1-minute candle: its low or its high? Answered from Dukascopy ticks.

Used only for "unclear" candles (stop and target both inside one M1 bar, or a fill bar that also
reaches the target). Hourly tick files are downloaded on demand and reduced to one flag per minute,
cached as JSON under data/cache/ticks/. Prices differ from HFM by cents, so only the ORDER of the
extremes is used, never the tick prices.
"""
import json
import lzma
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from core.clock import NY, SERVER_MINUS_NY

URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/{h:02d}h_ticks.bi5"
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "ticks"
_mem: dict[str, dict | None] = {}


def _ssl_context():
    """certifi's CA bundle: Windows' store can't verify some Dukascopy edge servers."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def server_to_utc(t) -> pd.Timestamp:
    ny = pd.Timestamp(t) - SERVER_MINUS_NY
    return ny.tz_localize(NY, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)


def _hour_key(utc_hour: pd.Timestamp) -> str:
    return f"{utc_hour:%Y-%m-%d_%H}"


def _path(key: str) -> Path:
    return CACHE / key[:4] / f"{key}.json"


def decode_ticks(blob: bytes) -> pd.DataFrame:
    """Dukascopy tick file -> ms offset, ask, bid (scaled ints are kept; only order matters)."""
    if not blob:
        return pd.DataFrame(columns=["ms", "ask", "bid"])
    a = np.frombuffer(lzma.decompress(blob), dtype=np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"),
                                                               ("av", ">f4"), ("bv", ">f4")]))
    return pd.DataFrame({"ms": a["ms"].astype(np.int64), "ask": a["ask"].astype(np.int64),
                         "bid": a["bid"].astype(np.int64)})


def minute_flags(ticks: pd.DataFrame) -> dict:
    """{minute_of_hour: 1 if the bid low came before the bid high, 0 if after}; minutes with < 2 ticks left out."""
    out = {}
    if ticks.empty:
        return out
    for m, g in ticks.groupby(ticks["ms"] // 60_000):
        if len(g) < 2 or g["bid"].min() == g["bid"].max():
            continue
        out[str(int(m))] = int(g["ms"].iloc[int(np.argmin(g["bid"].to_numpy()))] <
                               g["ms"].iloc[int(np.argmax(g["bid"].to_numpy()))])
    return out


def _download(utc_hour: pd.Timestamp, symbol: str = "XAUUSD", delay: float = 0.3) -> bytes | None:
    """Raw hourly tick file; b"" for no data (404); None on network failure."""
    url = URL.format(sym=symbol, y=utc_hour.year, m=utc_hour.month - 1, d=utc_hour.day, h=utc_hour.hour)
    for attempt in range(5):
        time.sleep(delay)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            time.sleep(min(30, 3 * 2 ** attempt))
        except Exception:  # noqa: BLE001
            time.sleep(min(30, 2 ** attempt))
    return None


def _atomic_write(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{time.time_ns()}.part")
    tmp.write_bytes(data)
    tmp.replace(p)


def fetch_hour(utc_hour: pd.Timestamp, symbol: str = "XAUUSD", delay: float = 0.3) -> dict | None:
    key = _hour_key(utc_hour)
    p = _path(key)
    if p.exists():
        return json.loads(p.read_text())
    raw = _raw_path(key)
    blob = raw.read_bytes() if raw.exists() else _download(utc_hour, symbol, delay)
    if blob is None:
        return None                        # network failure: not cached, caller falls back
    flags = minute_flags(decode_ticks(blob))
    _atomic_write(p, json.dumps(flags).encode())
    return flags


# ------------------------------------------------------------------ slow mode: full tick path
RAW = CACHE.parent / "ticks_raw"
_paths: dict[str, dict | None] = {}


def _raw_path(key: str) -> Path:
    return RAW / key[:4] / f"{key}.bi5"


def fetch_raw(utc_hour: pd.Timestamp) -> bytes | None:
    key = _hour_key(utc_hour)
    p = _raw_path(key)
    if p.exists():
        return p.read_bytes()
    blob = _download(utc_hour)
    if blob is not None:
        _atomic_write(p, blob)
    return blob


def prefetch_raw(start, end, workers: int = 8) -> dict:
    """Download every hourly tick file between two server times (weekends skipped by Dukascopy 404s)."""
    from concurrent.futures import ThreadPoolExecutor
    hours = pd.date_range(server_to_utc(start).floor("h"), server_to_utc(end).ceil("h"), freq="h")
    hours = [h for h in hours if h.weekday() != 5 and not _raw_path(_hour_key(h)).exists()]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(fetch_raw, hours))
    return {"hours": len(hours), "failed": sum(r is None for r in res)}


def turning_points(x: np.ndarray) -> np.ndarray:
    """Keep first, last and every local extreme: straight legs between them are monotone."""
    if len(x) <= 2:
        return x
    x = x[np.concatenate([[True], np.diff(x) != 0])]          # drop repeats
    if len(x) <= 2:
        return x
    d = np.sign(np.diff(x))
    keep = np.concatenate([[True], d[1:] != d[:-1], [True]])
    return x[keep]


def minute_points(bar_open_server, o: float, h: float, l: float, c: float, fetch: bool = False) -> list[float] | None:
    """Tick path of one M1 bar, mapped onto the HFM bar: Dukascopy bid ticks rescaled so their low/high equal
    the bar's low/high (order and shape from ticks, levels from HFM), framed by the bar's open and close."""
    utc = server_to_utc(bar_open_server)
    key = _hour_key(utc.floor("h"))
    if key not in _paths:
        p = _raw_path(key)
        blob = p.read_bytes() if p.exists() else (fetch_raw(utc.floor("h")) if fetch else None)
        if not blob:
            _paths[key] = None if blob is None and not p.exists() else {}
        else:
            t = decode_ticks(blob)
            _paths[key] = {int(m): g["bid"].to_numpy(dtype=float) for m, g in t.groupby(t["ms"] // 60_000)}
        if len(_paths) > 64:                                   # keep memory small: drop the oldest hour
            _paths.pop(next(iter(_paths)))
    hour = _paths.get(key)
    x = hour.get(utc.minute) if hour else None
    if x is None or len(x) < 2 or x.max() == x.min() or h == l:
        return None
    mapped = l + (x - x.min()) * (h - l) / (x.max() - x.min())
    return [o] + turning_points(mapped).tolist() + [c]


def low_first(bar_open_server, fetch: bool = True) -> bool | None:
    """True if the M1 bar (server-time open) made its low before its high; None if unknown."""
    utc = server_to_utc(bar_open_server)
    hour = utc.floor("h")
    key = _hour_key(hour)
    if key not in _mem:
        p = _path(key)
        if p.exists():
            _mem[key] = json.loads(p.read_text())
        elif fetch:
            _mem[key] = fetch_hour(hour)
        else:
            return None
    flags = _mem[key]
    if not flags:
        return None
    v = flags.get(str(utc.minute))
    return None if v is None else bool(v)


def hours_for(bar_opens) -> list[pd.Timestamp]:
    return sorted({server_to_utc(t).floor("h") for t in bar_opens})


def prefetch(bar_opens, workers: int = 6) -> dict:
    """Download every hour the given server-time M1 bars fall in (parallel, cached)."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [h for h in hours_for(bar_opens) if not _path(_hour_key(h)).exists()]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(fetch_hour, todo))
    return {"hours": len(todo), "failed": sum(r is None for r in res)}


def path_points(o: float, h: float, l: float, c: float, lowfirst: bool) -> list[float]:
    """Price path through the candle: open -> first extreme -> second extreme -> close."""
    return [o, l, h, c] if lowfirst else [o, h, l, c]
