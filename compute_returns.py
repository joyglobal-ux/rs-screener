"""Compute split-adjusted price returns (dividends excluded) for every ticker
in universe.json over 1W / 1M / 3M / 6M / 1Y / YTD, and write data.json.

Accuracy notes:
- yfinance "Close" with auto_adjust=False is already SPLIT-adjusted but NOT
  dividend-adjusted (verified: NFLX close is continuous across its 10:1 split).
  That is exactly a *price* return basis, matching how Google/Yahoo headline %
  changes read, so we use Close directly. (auto_adjust=True would fold in
  dividends -> total return, which we do not want.)
- Each period anchors on the latest trading day and looks back to the nearest
  trading day on or before the target calendar date (holiday-safe via asof).
- YTD anchors on the last trading day of the previous calendar year.

KR prices (2026-11-30~): Daum Finance daily rows, refereed by Yahoo — see fetch_kr_daum().
- Target = KRX official close (regular session, 15:30). Naver's chart (= pykrx
  adjusted=True, FDR DataReader) is NOT that: it carries the last after-hours/NXT trade
  (Naver's own 전일대비 is measured from the official close). KRX's data portal now
  needs a login, so pykrx's KRX path is dead.
- Why not Yahoo alone: on GitHub's US runners Yahoo serves the KR daily bar ~a day late
  (11/27 run at 02:20 KST next day: 2 of 1,247 names had the 11/27 bar), and some of
  its split factors are wrong (080720, 011810 off by 3x–100x).
- Why not Daum alone: ~0.1% of Daum rows miss the closing auction (close = last
  continuous trade; the next day's KRX 기준가 and Yahoo both show the real close).
- Method, per ticker, oldest → newest. base(D) = KRX 기준가 (prevClosingPrice, or
  close − changePrice). Normally base(D) == close(D−1). When it isn't, either
    (a) Daum's close(D−1) is wrong → replace it with base(D) (the official close), or
    (b) a corporate action (split, bonus/rights issue, stock dividend, capital
        reduction, spin-off relisting) → multiply every earlier bar by base/close(D−1)
        (= KRX 수정주가; cash dividends never move 기준가, so they stay excluded).
  Yahoo decides which: with r = Yahoo(D−2)/close(D−2) (Yahoo's own adjustment level),
  (a) predicts Yahoo(D−1) = r·base(D), (b) predicts Yahoo(D−1) = r·close(D−1); the
  closer one wins (12 months back: 289 (a) / 112 (b), almost all at distance 0). (a) is
  only allowed for |base/close − 1| ≤ 3% (a missed auction is never bigger; Yahoo
  sometimes rewrites just the eve-of-event bar to the new 기준가, which would fool it).
  No usable Yahoo → ≤ 3% is (a), larger is (b). Halt/relisting rows (prevClosingPrice 0)
  are adjustments except on the resumption day after one was already applied in the
  same halt — see krx_adjust().
  Checked against Naver's adjusted chart (KRX factors) over the whole window for all
  1,247 names: no name off by > 5% on a 20-day rolling median except 900290 before
  2024-10 (we and Yahoo adjust a 2024-10-02 event Naver doesn't). Yahoo alone: 86 names.
- The latest day has no next-day 기준가: if Yahoo already has that bar at the same
  adjustment level, its close wins; otherwise Daum's stands (fixed on the next run).
- Volume = regular-session volume (accTradeVolume; the after-hours total only exists
  from 2026-10-12, so it can't be used consistently), scaled by 1/factor on splits.
- Any ticker Daum can't serve falls back to Yahoo (per ticker, logged).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).parent

# ~720 trading days: 1Y returns + MA200 + deviation, AND a full 2-year daily chart
# with its 200-day line / 30-week line drawn from the first bar (scanner.py reuses
# this download through the OHLCV cache below instead of fetching again).
LOOKBACK_DAYS = 1050
CACHE_DIR = HERE / ".cache"          # gitignored; scanner.py reads ohlcv-<market>.pkl
CHUNK = 100
PERIOD_KEYS = ["1W", "1M", "3M", "6M", "1Y", "YTD"]
SERIES_DAYS = 380  # trailing trading days of close kept for the deviation chart

MARKET_META = {
    "us": {
        "code": "us",
        "label": "US · NYSE / Nasdaq / AMEX",
        "currency": "USD",
        "currencySymbol": "$",
        "minMarketCap": 1_000_000_000,
        "minMarketCapLabel": "$1B",
        "tickerUrl": "https://finance.yahoo.com/quote/{ticker}",
    },
    "kr": {
        "code": "kr",
        "label": "KR · KOSPI + KOSDAQ",
        "currency": "KRW",
        "currencySymbol": "₩",
        "minMarketCap": 100_000_000_000,
        "minMarketCapLabel": "1,000억 원",
        "tickerUrl": "https://finance.naver.com/item/main.naver?code={krxCode}",
    },
}


def paths_for(market: str) -> dict[str, Path]:
    return {
        "universe": HERE / f"universe-{market}.json",
        "ohlcv_cache": CACHE_DIR / f"ohlcv-{market}.pkl",
        "data_json": HERE / f"data-{market}.json",
        "data_js": HERE / f"data-{market}.js",
        "series_js": HERE / f"series-{market}.js",
    }

# RS Score: trend-following tilt on intermediate-term momentum.
# 1W is excluded (short-term mean reversion) and YTD is excluded (variable
# length). 1M is kept small despite short-term reversal, per user choice.
# "1Y" is the 12-month leg. Weights sum to 100.
SCORE_WEIGHTS = {"1M": 10, "3M": 36, "6M": 32, "1Y": 22}
SCORE_REQUIRED = "6M"  # need ~6 months of history to earn a score
SCORE_BASIS = "1M·3M·6M·12M 가중 백분위 (추세추종 틸트 10/36/32/22), 1W·YTD 제외"

# Short-term RS ("단기RS"): what is moving NOW, for the ≤1-month trade bucket.
# 1W is included on purpose here (that is the point of this column); 1M anchors;
# 3M keeps just enough context that a one-week spike alone can't top the list.
# Requires only 1M of history so recent IPOs can rank.
SHORT_WEIGHTS = {"1W": 25, "1M": 50, "3M": 25}
SHORT_REQUIRED = "1M"
SHORT_BASIS = "1W·1M·3M 가중 백분위 (25/50/25) — 지금 움직이는 강도, 단기 되돌림에 민감"


def _composite_score(stocks: list[dict], weights_map: dict[str, int],
                     required: str) -> pd.Series:
    """IBD-style 1-99 composite for one weight set.

    For each scoring period, rank stocks into a 0-100 cross-sectional percentile
    (robust to outliers like a +8000% mover). Take the weighted average of the
    available period percentiles (weights renormalized when a period is missing),
    requiring the `required` period. Finally re-rank that composite into a 1-99
    score so 99 = strongest relative strength.
    """
    df = pd.DataFrame([{p: s["r"].get(p) for p in weights_map} for s in stocks])
    pct = pd.DataFrame({p: df[p].rank(pct=True) * 100.0 for p in weights_map})
    weights = pd.Series({p: float(w) for p, w in weights_map.items()})

    composite = []
    for i in range(len(df)):
        row = pct.iloc[i].dropna()
        if required not in row.index:
            composite.append(float("nan"))
            continue
        w = weights[row.index]
        composite.append(float((row * w).sum() / w.sum()))

    return (pd.Series(composite).rank(pct=True) * 98 + 1).round()


def compute_scores(stocks: list[dict]) -> None:
    """Add 'score' (trend RS) and 'scoreShort' (단기RS) to each stock, in place."""
    if not stocks:
        return
    long_s = _composite_score(stocks, SCORE_WEIGHTS, SCORE_REQUIRED)
    short_s = _composite_score(stocks, SHORT_WEIGHTS, SHORT_REQUIRED)
    for i, s in enumerate(stocks):
        v = long_s.iloc[i]
        s["score"] = int(v) if pd.notna(v) else None
        v = short_s.iloc[i]
        s["scoreShort"] = int(v) if pd.notna(v) else None


def period_targets(last_date: pd.Timestamp) -> dict[str, pd.Timestamp]:
    return {
        "1W": last_date - pd.Timedelta(days=7),
        "1M": last_date - pd.DateOffset(months=1),
        "3M": last_date - pd.DateOffset(months=3),
        "6M": last_date - pd.DateOffset(months=6),
        "1Y": last_date - pd.DateOffset(years=1),
        "YTD": pd.Timestamp(year=last_date.year - 1, month=12, day=31),
    }


def is_halted(close: pd.Series) -> bool:
    """True if the stock was effectively halted (suspended) for much of the
    trailing year — its price stuck at one value across the whole window.

    Such names (e.g. a KOSDAQ suspension that resumes after a capital reduction)
    show a flat line that then jumps once on resumption; the period returns then
    just capture that one structural jump (often == the reverse-split ratio),
    not a real price trend. Threshold is deliberately extreme (one identical
    close on >50% of trailing-year days) so normal low-volatility names are
    never caught — a real stock essentially never repeats one exact price for
    half a year.
    """
    tail = close.tail(252)
    if len(tail) < 60:
        return False
    modal_frac = tail.round(4).value_counts(normalize=True).iloc[0]
    return modal_frac > 0.5


def returns_for(close: pd.Series) -> tuple[dict[str, float | None], float | None, pd.Timestamp | None]:
    close = close.dropna()
    if len(close) < 2:
        return {k: None for k in PERIOD_KEYS}, None, None
    last_date = close.index[-1]
    current = float(close.iloc[-1])
    if is_halted(close):
        # Keep the latest price for display, but null the returns — they would be
        # a halt/capital-reduction artifact, not a real return.
        return {k: None for k in PERIOD_KEYS}, current, last_date
    out: dict[str, float | None] = {}
    for key, target in period_targets(last_date).items():
        past = close.asof(target)
        if pd.isna(past) or past <= 0 or target < close.index[0]:
            out[key] = None
        else:
            out[key] = round((current / float(past) - 1.0) * 100.0, 2)
    return out, current, last_date


def trend_quality_and_accel(close: pd.Series) -> tuple[float | None, float | None]:
    """Return (trend_quality_R2, acceleration).

    - Trend quality = R^2 of log(price) vs time over ~6 months (1.0 = a perfectly
      straight up/down line; low = choppy). Measures *smoothness*, independent of
      how big the move was — complements the RS Score (which captures the level).
    - Acceleration = recent 3M return minus the prior 3M return (months -6..-3),
      in percentage points. Positive = trend speeding up.
    """
    close = close.dropna()
    if len(close) < 2 or is_halted(close):
        return None, None
    last = close.index[-1]

    quality: float | None = None
    w6 = close[close.index >= last - pd.DateOffset(months=6)]
    if len(w6) >= 60:
        y = np.log(w6.to_numpy(dtype=float))
        x = np.arange(len(y), dtype=float)
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot > 0:
            slope, intercept = np.polyfit(x, y, 1)
            ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
            quality = round(1.0 - ss_res / ss_tot, 2)

    accel: float | None = None
    w3 = close[close.index >= last - pd.DateOffset(months=3)]
    seg = close[(close.index >= last - pd.DateOffset(months=6))
                & (close.index <= last - pd.DateOffset(months=3))]
    if len(w3) >= 2 and len(seg) >= 5 and w3.iloc[0] > 0 and seg.iloc[0] > 0:
        recent3 = w3.iloc[-1] / w3.iloc[0] - 1
        prior3 = seg.iloc[-1] / seg.iloc[0] - 1
        accel = round((recent3 - prior3) * 100.0, 1)

    return quality, accel


def deviation_metrics(close: pd.Series) -> dict | None:
    """Disparity (이격도) of the latest close from its moving averages.

    - dev50/dev200 = close/MA(n) − 1 in %. Raw distance above/below the trend.
    - heat (0-100) = percentile of the CURRENT 50D deviation within this stock's
      own trailing ~1y daily 50D-deviation distribution. Normalizing against the
      stock's own history makes it comparable across names — a high-vol leader
      routinely sits +30% above its MA (that's its normal), so raw % alone
      over-flags it; heat asks "is THIS stock unusually stretched for itself?".
    """
    close = close.dropna()
    if len(close) < 50:
        return None
    cur = float(close.iloc[-1])
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    dev50 = round((cur / ma50.iloc[-1] - 1) * 100, 1) if pd.notna(ma50.iloc[-1]) and ma50.iloc[-1] > 0 else None
    dev200 = round((cur / ma200.iloc[-1] - 1) * 100, 1) if pd.notna(ma200.iloc[-1]) and ma200.iloc[-1] > 0 else None

    heat = None
    dev50_hist = (close / ma50 - 1).dropna().tail(252)
    if len(dev50_hist) >= 60 and dev50 is not None:
        heat = int(round((dev50_hist <= dev50_hist.iloc[-1]).mean() * 100))
    return {"dev50": dev50, "dev200": dev200, "heat": heat}


def extract_ticker_frame(data: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame | None:
    """Pull a single ticker's OHLC+actions frame out of a yf.download result."""
    if single:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        if ticker not in data.columns.get_level_values(0):
            return None
        return data[ticker]
    return None


def download_chunk(tickers: list[str], start: str) -> pd.DataFrame:
    return yf.download(
        tickers,
        start=start,
        auto_adjust=False,  # Close stays split-adjusted, dividends excluded
        actions=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )


# ----------------------------------------------------------------------------- KR: Daum (KRX official close)
DAUM_URL = "https://finance.daum.net/api/quote/A{code}/days"
DAUM_HEADERS = {
    "Referer": "https://finance.daum.net/",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
}
DAUM_ROWS = 800        # trading days per request (~3.2y); covers LOOKBACK_DAYS in one call
DAUM_WORKERS = 8
KR_CLOSE_FINAL_KST = (15, 40)   # a same-day bar before this time is still partial
REFEREE_TOL = 0.003             # Yahoo must sit within 0.3% of one hypothesis to decide
AUCTION_MAX_DEV = 0.03          # no-referee fallback: |base/close−1| ≤ 3% = Daum missed the auction
KR_SOURCE = ("KRX 공식 종가(정규장 15:30) · 다음 금융 일봉 + 다음날 KRX 기준가·야후로 교차검증 · "
             "수정주가 = KRX 기준가 방식(분할·무상/유상증자·주식배당·감자·분할재상장 반영, 현금배당 미반영) · 거래량 = 정규장")

_tls = threading.local()


def _daum_session() -> requests.Session:
    s = getattr(_tls, "s", None)
    if s is None:
        s = _tls.s = requests.Session()
        s.headers.update(DAUM_HEADERS)
    return s


def daum_raw_days(code: str, rows: int = DAUM_ROWS) -> pd.DataFrame:
    """Raw (unadjusted) daily rows for one KRX code, oldest first."""
    r = _daum_session().get(DAUM_URL.format(code=code), timeout=20,
                            params={"symbolCode": f"A{code}", "page": 1, "perPage": rows, "pagination": "true"})
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df.index = pd.DatetimeIndex(pd.to_datetime(df["date"].str[:10]), name="Date")
    return df.sort_index()[~df.index.duplicated(keep="last")]


def krx_adjust(raw: pd.DataFrame, yclose: pd.Series | None = None) -> tuple[pd.DataFrame, list, list]:
    """Raw Daum rows → official, split-adjusted OHLCV (KRX 수정주가 convention).

    yclose = Yahoo Close for the same ticker (referee; may be None or lag a day).
    Returns (frame with Open/High/Low/Close/Volume as float64,
             [(event date, factor)], [(date, daum close, official close)] fixes).
    """
    def num(name: str) -> np.ndarray:
        if name not in raw:
            return np.full(len(raw), np.nan)
        return np.array(pd.to_numeric(raw[name], errors="coerce"), dtype=float)   # writable copy

    idx = raw.index
    n = len(raw)
    raw_close = num("tradePrice")
    c = raw_close.copy()
    op, hi, lo, vol = num("openingPrice"), num("highPrice"), num("lowPrice"), num("accTradeVolume")
    pcp, chg = num("prevClosingPrice"), num("changePrice")
    base = np.where(pcp > 0, pcp, raw_close - chg)          # KRX 기준가 for each day
    Y = (yclose.reindex(idx).to_numpy(dtype=float) if yclose is not None else np.full(n, np.nan))

    def fix(j: int, official: float) -> None:
        fixes.append((idx[j].strftime("%Y-%m-%d"), float(c[j]), float(official)))
        c[j] = official
        hi[j] = max(hi[j], official) if hi[j] > 0 else official
        lo[j] = min(lo[j], official) if lo[j] > 0 else official

    events: list[tuple[pd.Timestamp, float]] = []
    fixes: list[tuple[str, float, float]] = []
    halt_event = False     # an adjustment was already applied inside the current trading halt
    for i in range(1, n):
        b, j = base[i], i - 1
        if vol[j] > 0:
            halt_event = False
        if not (b > 0 and c[j] > 0) or abs(b - c[j]) < 0.5:    # integer won: same price
            continue
        if pcp[i] == 0:
            # Daum's halt/relisting rows carry prevClosingPrice 0 (older rows have NaN —
            # those take the normal path below). Naver's adjusted chart applies these
            # base resets as adjustments (38 of 39 cases since 2024-01: 000880 인적분할,
            # 298000 감자, 182400 …) except on the day trading resumes after an adjustment
            # was already applied in the same halt (015590 감자 5/11 → 재상장 5/15:
            # that jump is the relisting auction, a real price move).
            if not (vol[i] > 0 and halt_event):
                events.append((idx[i], b / c[j]))
                halt_event = halt_event or vol[i] == 0
            continue
        if vol[i] == 0 and abs(raw_close[i] - c[j]) < 0.5:
            # Halted row whose price wasn't rolled to the new 기준가 yet (015590 5/11):
            # the action happens here; carry the base as that day's price so the next
            # row (which shows the new price) doesn't count it a second time.
            events.append((idx[i], b / c[j]))
            c[i] = op[i] = hi[i] = lo[i] = b
            halt_event = True
            continue
        verdict = None
        if j >= 1 and Y[j] > 0 and Y[j - 1] > 0 and c[j - 1] > 0:
            r = Y[j - 1] / c[j - 1]                    # Yahoo's adjustment level the day before
            d_err = abs(Y[j] / (b * r) - 1)            # (a) official close(j) was base(i)
            d_evt = abs(Y[j] / (c[j] * r) - 1)         # (b) Daum's close(j) was right → real event
            if min(d_err, d_evt) < REFEREE_TOL:
                verdict = "error" if d_err < d_evt else "event"
        if verdict is None or abs(b / c[j] - 1) > AUCTION_MAX_DEV:
            # A missed closing auction is never > 3% off (571 fixes since 2024: all ≤ 3% but
            # two that Naver's adjusted chart shows were real 권리락 — 217730 −14%, 101360 −5%,
            # where Yahoo had rewritten only the eve-of-event bar to the new 기준가).
            verdict = "error" if abs(b / c[j] - 1) <= AUCTION_MAX_DEV else "event"
        if verdict == "error":
            fix(j, b)
        else:
            events.append((idx[i], b / c[j]))
            halt_event = halt_event or vol[i] == 0

    # Latest bar: no next-day 기준가 yet. If Yahoo has it at the same adjustment level, Yahoo wins.
    L = n - 1
    if L >= 1 and Y[L] > 0 and Y[L - 1] > 0 and c[L - 1] > 0 and c[L] > 0:
        r = Y[L - 1] / c[L - 1]
        y_off = round(Y[L] / r)
        if abs(r - 1) < 1e-4 and abs(y_off - c[L]) >= 0.5 and abs(y_off / c[L] - 1) <= AUCTION_MAX_DEV:
            fix(L, float(y_off))

    mult = np.ones(n)
    for day, f in events:
        mult[idx < day] *= f
    out = pd.DataFrame({
        "Open": op * mult, "High": hi * mult, "Low": lo * mult,
        "Close": c * mult, "Volume": vol / mult,
    }, index=idx).astype("float64")
    # A halted day can carry 0 for O/H/L — show it as a flat bar at the close.
    for col in ("Open", "High", "Low"):
        out[col] = out[col].where(out[col] > 0, out["Close"])
    return (out.dropna(subset=["Close"]),
            [(d.strftime("%Y-%m-%d"), round(float(f), 4)) for d, f in events], fixes)


def fetch_kr_daum(meta: list[dict], start: str) -> tuple[dict[str, pd.DataFrame], list[str], dict]:
    """Official, adjusted OHLCV per universe ticker (Daum rows, Yahoo referee).
    Returns (frames, failed tickers, info)."""
    now_kst = pd.Timestamp.now(tz="Asia/Seoul")
    today = now_kst.tz_localize(None).normalize()
    partial = (now_kst.hour, now_kst.minute) < KR_CLOSE_FINAL_KST
    start_ts = pd.Timestamp(start)

    def one(m: dict):
        code = m.get("krxCode") or m["ticker"].split(".")[0]
        err = "?"
        for attempt in range(3):
            try:
                raw = daum_raw_days(code)
                if partial and len(raw) and raw.index[-1] == today:
                    raw = raw.iloc[:-1]                  # intraday: today's bar is not final yet
                return m["ticker"], raw, None if len(raw) else "empty"
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return m["ticker"], None, err

    t0 = time.time()
    raws: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=DAUM_WORKERS) as ex:
        for i, (t, raw, err) in enumerate(ex.map(one, meta), 1):
            if raw is None or raw.empty:
                errors[t] = err or "empty"
            else:
                raws[t] = raw
            if i % 250 == 0:
                print(f"  daum {i}/{len(meta)} ({time.time()-t0:.0f}s)", file=sys.stderr)
    print(f"  daum: {len(raws)} ok, {len(errors)} failed in {time.time()-t0:.0f}s", file=sys.stderr)
    if errors:
        print(f"  daum failed (first 10): {list(errors.items())[:10]}", file=sys.stderr)

    # Yahoo as referee only (its closes are official; its latest bar may lag, which is fine here).
    t1 = time.time()
    try:
        ref, _ = download_yahoo_frames(list(raws), start, quiet=True)
    except Exception as e:  # noqa: BLE001
        print(f"  yahoo referee unavailable ({e}) → fallback rule only", file=sys.stderr)
        ref = {}
    print(f"  yahoo referee: {len(ref)}/{len(raws)} tickers in {time.time()-t1:.0f}s", file=sys.stderr)

    frames: dict[str, pd.DataFrame] = {}
    cutoff_recent = (today - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    recent_events: list[tuple[str, str, float]] = []
    recent_fixes: list[tuple[str, str, float, float]] = []
    n_fix = n_evt = 0
    for t, raw in raws.items():
        y = ref.get(t)
        # adjust over the full fetched window, THEN trim, so events before `start` still apply
        adj, events, fixes = krx_adjust(raw, y["Close"] if y is not None else None)
        adj = adj[adj.index >= start_ts]
        if adj.empty:
            errors[t] = "no rows in window"
            continue
        frames[t] = adj
        n_fix += sum(1 for d, *_ in fixes if d >= start)
        n_evt += sum(1 for d, _ in events if d >= start)
        recent_events += [(t, d, f) for d, f in events if d >= cutoff_recent]
        recent_fixes += [(t, d, a, b) for d, a, b in fixes if d >= cutoff_recent]
    print(f"  in window: {n_evt} corporate-action adjustments, {n_fix} Daum closes corrected to the official close", file=sys.stderr)
    if recent_events:
        print(f"  adjustments, last 45d: {recent_events}", file=sys.stderr)
    if recent_fixes:
        print(f"  close fixes, last 45d (ticker, date, daum, official): {recent_fixes}", file=sys.stderr)
    failed = [m["ticker"] for m in meta if m["ticker"] not in frames]
    return frames, failed, {"recentEvents": recent_events, "recentFixes": recent_fixes}


def download_yahoo_frames(tickers: list[str], start: str, quiet: bool = False) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Chunked Yahoo OHLCV download (US universe, and the per-ticker KR fallback)."""
    frames: dict[str, pd.DataFrame] = {}
    failed: list[str] = []
    for i in range(0, len(tickers), CHUNK):
        chunk = tickers[i : i + CHUNK]
        single = len(chunk) == 1
        df = None
        for attempt in range(3):
            try:
                df = download_chunk(chunk, start)
                if df is not None and not df.empty:
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  chunk {i//CHUNK} attempt {attempt}: {e}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))
        if df is None or df.empty:
            failed.extend(chunk)
            continue
        for t in chunk:
            sub = extract_ticker_frame(df, t, single)
            if sub is None or "Close" not in sub or sub["Close"].dropna().empty:
                failed.append(t)
                continue
            cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in sub]
            frames[t] = sub[cols].dropna(subset=["Close"]).astype("float64")
        if not quiet:
            print(f"  {min(i+CHUNK, len(tickers))}/{len(tickers)} done", file=sys.stderr)
    return frames, failed


STALE_BAR_DAYS = 7   # no bar for this many calendar days before asOf = delisted/acquired


def roll_universe_forward(meta: list[dict], results: dict, frames: dict[str, pd.DataFrame],
                          as_of: str, min_cap: float) -> tuple[dict, set[str]]:
    """US: bring market caps from an older universe (Nasdaq down, see
    fetch_universe_us.py) to asOf, in place: cap × close(asOf) / close(capAsOf).

    Returns (the payload's "universe" block, tickers to leave out — fell below the cap
    cut, or stopped trading since). With a same-day universe nothing changes.
    """
    sessions = max(frames.values(), key=len).index
    as_of_ts = pd.Timestamp(as_of)

    def session(day: str) -> pd.Timestamp:
        past = sessions[sessions <= pd.Timestamp(day)]
        return past[-1] if len(past) else pd.Timestamp(day)

    below, gone, unscaled = [], [], []
    for m in meta:
        t = m["ticker"]
        if t not in results or "capAsOf" not in m:
            continue
        cap_day = session(m["capAsOf"])
        if cap_day >= as_of_ts:
            continue
        if pd.Timestamp(results[t]["lastDate"]) < as_of_ts - pd.Timedelta(days=STALE_BAR_DAYS):
            gone.append(t)
            continue
        close = frames[t]["Close"].dropna()
        then = close.asof(cap_day)
        if pd.isna(then) or then <= 0:
            unscaled.append(t)
            continue
        m["marketCap"] = round(m["marketCap"] * float(close.asof(as_of_ts)) / float(then))
        if m["marketCap"] < min_cap:
            below.append(t)

    base = max((session(m["capAsOf"]) for m in meta if m.get("source") != "yahoo" and "capAsOf" in m), default=None)
    fallback = base is not None and base < as_of_ts
    info = {
        "source": "Nasdaq screener",
        "asOf": base.strftime("%Y-%m-%d") if base is not None else None,
        "fallback": fallback,
        "addedFromYahoo": sum(1 for m in meta if m.get("source") == "yahoo" and m["ticker"] in results
                              and m["ticker"] not in below and m["ticker"] not in gone),
    }
    if fallback:
        info["note"] = "나스닥 조회 실패로 이전 유니버스 사용 · 시총 = 유니버스 기준일 시총 × 이후 주가 변화 · 신규 종목은 Yahoo 스크리너로 보충"
        print(f"::warning::US universe is from {info['asOf']} (prices {as_of}): caps rolled forward by price, "
              f"{info['addedFromYahoo']} names added from Yahoo", file=sys.stderr)
        print(f"  left out: {len(below)} below the cap cut {below} · {len(gone)} no longer trading {gone}"
              f" · cap not rolled {unscaled}", file=sys.stderr)
    return info, set(below) | set(gone)


def write_outputs(payload: dict, paths: dict[str, Path]) -> None:
    paths["data_json"].write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    # data-<market>.js lets index.html load via <script> (works from file:// too).
    global_name = "SCREENER_DATA_" + payload["market"]["code"].upper()
    paths["data_js"].write_text(
        f"window.{global_name} = " + json.dumps(payload, ensure_ascii=False) + ";",
        encoding="utf-8",
    )


def write_ohlcv_cache(path: Path, market: str, as_of: str | None, ohlcv: dict[str, pd.DataFrame]) -> None:
    """Persist the raw OHLCV bars so scanner.py can scan setups without a second
    download. Pickle (not JSON): ~4k tickers × ~720 bars × 5 cols, read back in <2s."""
    path.parent.mkdir(exist_ok=True)
    pd.to_pickle({"market": market, "asOf": as_of,
                  "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "lookbackDays": LOOKBACK_DAYS, "ohlcv": ohlcv}, path)
    print(f"  {path.name}: {len(ohlcv)} tickers cached", file=sys.stderr)


def _compact_price(v: float) -> float | int | None:
    if pd.isna(v):
        return None
    v = round(float(v), 2)
    return int(v) if v == int(v) else v


def build_series(stocks: list[dict], results: dict) -> tuple[list[str], dict]:
    """Build a compact close-price time series per stock on a shared market
    trading-day axis. Each stock stores {o: offset-into-axis, c: [closes...]}
    so the deviation chart can be drawn client-side (MA/deviation derived there).
    """
    all_dates: set = set()
    for s in stocks:
        all_dates.update(results[s["ticker"]]["sclose"].index)
    axis = sorted(all_dates)[-SERIES_DAYS:]
    if not axis:
        return [], {}
    axis_dates = [d.strftime("%Y-%m-%d") for d in axis]
    series: dict = {}
    for s in stocks:
        sc = results[s["ticker"]]["sclose"]
        sc = sc[sc.index >= axis[0]]
        if len(sc) < 2:
            continue
        o = next((i for i, d in enumerate(axis) if d >= sc.index[0]), None)
        if o is None:
            continue
        reidx = sc.reindex(axis[o:])
        series[s["ticker"]] = {"o": o, "c": [_compact_price(v) for v in reidx.to_numpy()]}
    return axis_dates, series


def write_series(path: Path, market: str, as_of: str, axis_dates: list[str], series: dict) -> None:
    payload = {"asOf": as_of, "dates": axis_dates, "series": series}
    name = "SCREENER_SERIES_" + market.upper()
    path.write_text(
        f"window.{name} = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["us", "kr"], default="us",
                    help="which market universe to process")
    ap.add_argument("--test", action="store_true", help="run a small verification set")
    ap.add_argument("--limit", type=int, default=0, help="cap number of tickers")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute RS scores from existing data file (no download)")
    args = ap.parse_args()

    paths = paths_for(args.market)

    if args.rescore:
        payload = json.loads(paths["data_json"].read_text(encoding="utf-8"))
        compute_scores(payload["stocks"])
        payload["scoreWeights"] = SCORE_WEIGHTS
        payload["scoreBasis"] = SCORE_BASIS
        payload["scoreShortWeights"] = SHORT_WEIGHTS
        payload["scoreShortBasis"] = SHORT_BASIS
        payload["market"] = MARKET_META[args.market]
        payload["minMarketCap"] = MARKET_META[args.market]["minMarketCap"]
        write_outputs(payload, paths)
        print(f"rescored {len(payload['stocks'])} {args.market.upper()} stocks", file=sys.stderr)
        return

    if args.test:
        meta = [
            {"ticker": t, "name": t, "sector": "", "industry": "", "marketCap": 0}
            for t in ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL",
                       "BRK-B", "JPM", "WMT", "AVGO", "LLY"]
        ]
    else:
        meta = json.loads(paths["universe"].read_text(encoding="utf-8"))
    if args.limit:
        meta = meta[: args.limit]

    tickers = [m["ticker"] for m in meta]
    start = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    print(f"computing returns for {len(tickers)} tickers since {start}", file=sys.stderr)

    results: dict[str, dict] = {}
    failed: list[str] = []
    ohlcv: dict[str, pd.DataFrame] = {}   # raw bars, handed to scanner.py via the cache
    source_of: dict[str, str] = {}
    if args.market == "kr" and not args.test:
        frames, daum_failed, _ = fetch_kr_daum(meta, start)
        source_of = {t: "daum" for t in frames}
        if daum_failed:
            # Per-ticker fallback. Yahoo's closes match KRX, but its latest bar can lag a day.
            print(f"  yahoo fallback for {len(daum_failed)} tickers", file=sys.stderr)
            yf_frames, yf_failed = download_yahoo_frames(daum_failed, start)
            frames.update(yf_frames)
            source_of.update({t: "yahoo" for t in yf_frames})
            failed.extend(yf_failed)
    else:
        frames, failed = download_yahoo_frames(tickers, start)

    for t in tickers:
        sub = frames.get(t)
        if sub is None:
            continue
        rets, price, last_date = returns_for(sub["Close"])
        if price is None:
            failed.append(t)
            continue
        clos = sub["Close"].dropna()
        halted = is_halted(clos)
        if not args.test:
            ohlcv[t] = sub
        quality, accel = trend_quality_and_accel(sub["Close"])
        dev = None if halted else deviation_metrics(sub["Close"])
        results[t] = {
            "r": rets,
            "price": round(price, 2),
            "lastDate": last_date.strftime("%Y-%m-%d"),
            "lastVolume": float(sub["Volume"].iloc[-1]) if "Volume" in sub and len(sub) else None,
            "quality": quality,
            "accel": accel,
            "dev": dev,
            "sclose": clos.tail(SERIES_DAYS),  # for the deviation chart
        }

    if args.test:
        print(f"\n{'ticker':8}{'price':>10}  " + "".join(f"{k:>9}" for k in PERIOD_KEYS))
        for t in tickers:
            if t not in results:
                print(f"{t:8}  (no data)")
                continue
            r = results[t]
            cells = "".join(
                (f"{r['r'][k]:>8.1f}%" if r["r"][k] is not None else f"{'n/a':>9}")
                for k in PERIOD_KEYS
            )
            print(f"{t:8}{r['price']:>10.2f}  {cells}")
        print(f"\nfailed: {failed}", file=sys.stderr)
        return

    # Merge metadata + returns into final payload.
    # asOf = the date MOST tickers end on (mode), not the max: Yahoo sometimes has the
    # latest bar for only a few names, and the max would mislabel a stale market as fresh.
    last_dates = pd.Series([v["lastDate"] for v in results.values()])
    daum_share = sum(1 for t in results if source_of.get(t) == "daum") / max(len(results), 1)
    if args.market == "kr" and daum_share < 0.8:
        print(f"::warning::Daum served only {daum_share:.0%} of KR tickers — Yahoo fallback (may lag a day)", file=sys.stderr)
    if args.market == "kr" and daum_share >= 0.8:
        # Daum lists every listed name on every KRX session (a halted name gets a flat,
        # zero-volume row), so the latest Daum date IS the latest KRX trading day.
        daum_last = pd.Series([results[t]["lastDate"] for t in results if source_of.get(t) == "daum"])
        as_of = daum_last.max() if not daum_last.empty else None
    else:
        as_of = last_dates.mode().iloc[0] if not last_dates.empty else None
    if as_of and last_dates.max() != as_of:
        print(f"  note: {(last_dates == last_dates.max()).sum()} tickers end on {last_dates.max()}, most on {as_of} → asOf {as_of}", file=sys.stderr)
    if as_of and (last_dates != as_of).any():
        print(f"  note: {(last_dates != as_of).sum()} tickers have no bar on asOf {as_of}", file=sys.stderr)
    universe_info = None
    if args.market == "us" and as_of:
        universe_info, left_out = roll_universe_forward(meta, results, frames, as_of, MARKET_META["us"]["minMarketCap"])
        for t in left_out:
            results.pop(t, None)
            ohlcv.pop(t, None)
    stocks = []
    for m in meta:
        t = m["ticker"]
        if t not in results:
            continue
        r = results[t]
        stock = {
            "ticker": t,
            "name": m["name"],
            "sector": m["sector"],
            "industry": m["industry"],
            "marketCap": m["marketCap"],
            "price": r["price"],
            "lastDate": r["lastDate"],
            "quality": r["quality"],
            "accel": r["accel"],
            "dev": r["dev"],
            "r": r["r"],
        }
        if args.market == "kr":
            # 거래정지 등: no bar on the KRX trading day, or a zero-volume (halted) bar.
            if r["lastDate"] != as_of or (r["lastVolume"] is not None and r["lastVolume"] <= 0):
                stock["suspended"] = True
            if source_of.get(t) == "yahoo":
                stock["priceSource"] = "yahoo"   # Daum failed for this name (fallback)
        # Carry market-specific identifiers through to the data file so the UI
        # can build proper links (e.g., KR uses Naver, which keys off krxCode).
        for k in ("krxCode", "subMarket"):
            if k in m:
                stock[k] = m[k]
        if "market" in m:  # KOSPI / KOSDAQ tag on KR rows
            stock["subMarket"] = m["market"]
        stocks.append(stock)

    compute_scores(stocks)

    market_meta = MARKET_META[args.market]
    payload = {
        "market": market_meta,
        "asOf": as_of,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "minMarketCap": market_meta["minMarketCap"],
        "returnBasis": "price return, split-adjusted, dividends excluded",
        "priceSource": KR_SOURCE if args.market == "kr" else "Yahoo Finance (Close, auto_adjust=False)",
        "periods": PERIOD_KEYS,
        "scoreWeights": SCORE_WEIGHTS,
        "scoreBasis": SCORE_BASIS,
        "scoreShortWeights": SHORT_WEIGHTS,
        "scoreShortBasis": SHORT_BASIS,
        "signalsBasis": "품질 = 6M 추세 직선성(log가격 R², 1=완벽직선) · 가속 = 최근3M − 직전3M (%p) · "
                         "이격 = 현재가 vs MA50/MA200 (%) · 과열도 = 50D 이격의 자기 1년 분포 내 백분위(0~100)",
        "count": len(stocks),
        **({"universe": universe_info} if universe_info else {}),
        "stocks": stocks,
    }
    write_outputs(payload, paths)
    write_ohlcv_cache(paths["ohlcv_cache"], args.market, as_of, ohlcv)
    axis_dates, series = build_series(stocks, results)
    write_series(paths["series_js"], args.market, as_of, axis_dates, series)
    print(f"  series-{args.market}.js: {len(series)} stocks × ~{len(axis_dates)}d", file=sys.stderr)
    print(
        f"wrote {len(stocks)} {args.market.upper()} stocks to {paths['data_json'].name} (asOf {as_of}); "
        f"failed {len(failed)}",
        file=sys.stderr,
    )
    if failed:
        print(f"failed tickers (first 30): {failed[:30]}", file=sys.stderr)
    if args.market == "kr":
        susp = [s["ticker"] for s in stocks if s.get("suspended")]
        fb = sum(1 for s in stocks if s.get("priceSource") == "yahoo")
        print(f"  KR: suspended/no bar on asOf {len(susp)} {susp[:15]} · yahoo fallback {fb}", file=sys.stderr)


if __name__ == "__main__":
    main()
