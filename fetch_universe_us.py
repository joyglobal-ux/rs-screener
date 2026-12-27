"""Fetch the US-listed equity universe (NYSE/Nasdaq/AMEX) from the Nasdaq
screener API, filter to market cap >= MIN_MARKET_CAP, and write universe.json.

Output rows carry the metadata the screener UI needs (name, sector, industry,
market cap, exchange) plus a Yahoo-compatible ticker for the price step, and
"capAsOf" = the US session whose close the market cap belongs to.

Fallback (2026-12-27~; api.nasdaq.com stopped answering GitHub's runners on 12-17):
when Nasdaq fails, the existing universe-us.json is kept as is — sectors, industries
and caps with their original capAsOf — and only NEW names are added, from Yahoo's
screener (IPOs, names that crossed $1B). compute_returns.py then rolls every older
cap forward by the price change since capAsOf, drops names that fell under $1B or
stopped trading, and writes the universe date into data-us.json ("universe").
Yahoo does not replace the list outright: it mixes in preferreds/closed-end funds, and
its caps use other share counts for some names (KOF 0.13x, IBKR 4x vs Nasdaq).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

MIN_MARKET_CAP = 1_000_000_000  # $1B
MIN_ROWS = 1500                 # fewer kept names than this = broken response, not a universe
OUT = Path(__file__).parent / "universe-us.json"

URL = "https://api.nasdaq.com/api/screener/stocks"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


def to_yahoo_symbol(sym: str) -> str:
    """Nasdaq uses 'BRK/B'; Yahoo uses 'BRK-B'. Drop preferred/when-issued."""
    return sym.strip().upper().replace("/", "-").replace(".", "-")


def parse_market_cap(raw: str) -> float | None:
    raw = (raw or "").replace(",", "").replace("$", "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if v > 0 else None


def fetch_rows() -> list[dict]:
    params = {"tableonly": "false", "limit": "0", "download": "true"}
    last_err = None
    for attempt in range(2):   # it answers in seconds or not at all; there is a fallback
        try:
            r = requests.get(URL, headers=HEADERS, params=params, timeout=12)
            r.raise_for_status()
            payload = r.json()
            rows = payload["data"]["rows"]
            if rows:
                return rows
            last_err = "empty rows"
        except Exception as e:  # noqa: BLE001
            last_err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Nasdaq screener fetch failed: {last_err}")


def last_session_date() -> str:
    """Date of the last completed US session (16:00 ET). Weekends are rolled back;
    holidays aren't — compute_returns.py snaps the date to a real trading day."""
    now = datetime.now(ZoneInfo("America/New_York"))
    d = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


# ---------------------------------------------------------------- Yahoo: new names while Nasdaq is down
YAHOO_EXCHANGES = ("NMS", "NGM", "NCM", "NYQ", "ASE", "BTS")
YAHOO_PAGE = 250
# Yahoo labels → the Nasdaq vocabulary the UI filters and scanner.us_group_of() key off.
YAHOO_SECTOR = {
    "Healthcare": "Health Care", "Financial Services": "Finance",
    "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
    "Communication Services": "Telecommunications",
}
YAHOO_INDUSTRY = [  # (prefix of the Yahoo industry, Nasdaq industry); anything else keeps Yahoo's label
    ("Software", "Computer Software: Prepackaged Software"),
    ("Information Technology Services", "EDP Services"),
    ("Drug Manufacturers", "Biotechnology: Pharmaceutical Preparations"),
    ("Biotechnology", "Biotechnology: Pharmaceutical Preparations"),
    ("Medical Devices", "Medical/Dental Instruments"),
    ("Medical Instruments", "Medical/Dental Instruments"),
    ("Banks", "Major Banks"),
    ("Insurance - Property", "Property-Casualty Insurers"), ("Insurance - Life", "Life Insurance"),
    ("Insurance - Specialty", "Specialty Insurers"),
    ("Asset Management", "Investment Managers"), ("Capital Markets", "Investment Bankers/Brokers/Service"),
    ("REIT", "Real Estate Investment Trusts"),
    ("Oil & Gas E&P", "Oil & Gas Production"), ("Oil & Gas Equipment", "Oilfield Services/Equipment"),
    ("Aerospace", "Aerospace"), ("Auto Parts", "Auto Parts:O.E.M."),
    ("Residential Construction", "Homebuilding"), ("Marine Shipping", "Marine Transportation"),
    ("Gold", "Precious Metals"), ("Silver", "Precious Metals"), ("Other Precious", "Precious Metals"),
    ("Other Industrial Metals", "Metal Mining"), ("Copper", "Metal Mining"), ("Steel", "Steel/Iron Ore"),
    ("Utilities - Renewable", "Power Generation"), ("Utilities - Independent", "Power Generation"),
    ("Utilities - Regulated Electric", "Electric Utilities: Central"),
]


def yahoo_new_names(known: set[str]) -> list[dict]:
    """Common stocks >= MIN_MARKET_CAP on Yahoo's screener that `known` lacks."""
    import yfinance as yf
    from yfinance import EquityQuery as Q

    query = Q("and", [Q("eq", ["region", "us"]), Q("gte", ["intradaymarketcap", MIN_MARKET_CAP]),
                      Q("is-in", ["exchange", *YAHOO_EXCHANGES])])

    def page(offset: int) -> dict:
        return yf.screen(query, size=YAHOO_PAGE, offset=offset, sortField="intradaymarketcap", sortAsc=False)

    first = page(0)
    quotes = list(first["quotes"])
    with ThreadPoolExecutor(4) as ex:
        for p in ex.map(page, range(YAHOO_PAGE, first["total"], YAHOO_PAGE)):
            quotes += p["quotes"]
    if len(quotes) < MIN_ROWS:
        raise RuntimeError(f"Yahoo screener returned only {len(quotes)} names")

    # '-' = preferreds and second share classes, which Nasdaq's list mostly lacks as well.
    cands = {q["symbol"]: q for q in quotes
             if q["symbol"] not in known and "-" not in q["symbol"]
             and (q.get("marketCap") or 0) >= MIN_MARKET_CAP and q.get("currency") == "USD"}

    def info(sym: str) -> dict | None:
        for attempt in range(2):
            try:
                return yf.Ticker(sym).info
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 * (attempt + 1))
        print(f"  yahoo info {sym}: {err} — skipped this run", file=sys.stderr)
        return None

    as_of, out = last_session_date(), []
    with ThreadPoolExecutor(6) as ex:
        infos = list(ex.map(info, cands))
    for (sym, q), i in zip(cands.items(), infos):
        sector, industry = (i or {}).get("sector"), (i or {}).get("industry") or ""
        # Closed-end funds / commodity trusts: no sector, or an asset manager without staff.
        if not sector or (industry.startswith("Asset Management") and not i.get("fullTimeEmployees")):
            continue
        out.append({
            "ticker": sym,
            "nasdaqSymbol": sym,
            "name": q.get("longName") or q.get("shortName") or sym,
            "sector": YAHOO_SECTOR.get(sector, sector),
            "industry": next((n for y, n in YAHOO_INDUSTRY if industry.startswith(y)), industry or "Unknown"),
            "marketCap": float(q["marketCap"]),
            "country": i.get("country") or "",
            "ipoYear": "",
            "capAsOf": as_of,
            "source": "yahoo",
        })
    return out


def write_universe(rows: list[dict]) -> None:
    rows.sort(key=lambda r: r["marketCap"], reverse=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def fall_back(reason: Exception) -> None:
    """Nasdaq is down: keep the last universe so the price refresh goes on."""
    if not OUT.exists():
        raise reason
    prev = json.loads(OUT.read_text(encoding="utf-8"))
    base = max((r.get("capAsOf", "") for r in prev if r.get("source") != "yahoo"), default="") or "unknown"
    print(f"::warning::US universe: {reason} -> using the {base} Nasdaq universe ({len(prev)} names)", file=sys.stderr)
    try:
        new = yahoo_new_names({r["ticker"] for r in prev})
    except Exception as e:  # noqa: BLE001
        print(f"::warning::US universe: Yahoo screener failed too ({e}) -> no new names added", file=sys.stderr)
        return
    if new:
        write_universe(prev + new)
    print(f"  added {len(new)} new names from Yahoo: {[r['ticker'] for r in new]}", file=sys.stderr)


def main() -> None:
    try:
        final = nasdaq_universe()
    except Exception as e:  # noqa: BLE001
        fall_back(e)
        return
    write_universe(final)
    print(f"kept {len(final)} tickers >= ${MIN_MARKET_CAP/1e9:.0f}B -> {OUT.name}", file=sys.stderr)


def nasdaq_universe() -> list[dict]:
    rows = fetch_rows()
    as_of = last_session_date()
    print(f"screener returned {len(rows)} rows", file=sys.stderr)

    out: list[dict] = []
    skipped_no_cap = 0
    for row in rows:
        sym = (row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        # Skip preferred shares / warrants / units / when-issued artifacts.
        if any(ch in sym for ch in ("^", "~")) or sym.endswith((".W", ".U", ".R")):
            continue
        cap = parse_market_cap(row.get("marketCap", ""))
        if cap is None:
            skipped_no_cap += 1
            continue
        if cap < MIN_MARKET_CAP:
            continue
        out.append(
            {
                "ticker": to_yahoo_symbol(sym),
                "nasdaqSymbol": sym,
                "name": (row.get("name") or "").replace(" Common Stock", "").strip(),
                "sector": (row.get("sector") or "").strip() or "Unknown",
                "industry": (row.get("industry") or "").strip() or "Unknown",
                "marketCap": cap,
                "country": (row.get("country") or "").strip(),
                "ipoYear": (row.get("ipoyear") or "").strip(),
                "capAsOf": as_of,
            }
        )

    # De-dup by ticker (screener can repeat dual-listed names), keep larger cap.
    by_ticker: dict[str, dict] = {}
    for r in out:
        prev = by_ticker.get(r["ticker"])
        if prev is None or r["marketCap"] > prev["marketCap"]:
            by_ticker[r["ticker"]] = r
    print(f"skipped {skipped_no_cap} without market cap", file=sys.stderr)
    if len(by_ticker) < MIN_ROWS:
        raise RuntimeError(f"Nasdaq screener kept only {len(by_ticker)} names")
    return list(by_ticker.values())


if __name__ == "__main__":
    main()
