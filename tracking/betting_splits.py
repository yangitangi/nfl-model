"""
Betting splits tracker: % of bets (tickets) vs. % of handle (money) per game,
per sportsbook, per market. The gap between the two says where the bigger
bets are going (money % well above bets % = larger average wagers on that
side).

Sources
  * DraftKings: free public page (dknetwork.draftkings.com), fetched with
    `fetch-dk`. DraftKings only -- the page says it combines all jurisdictions.
  * Circa / BetMGM (or anything else): no free public tables exist (Circa's
    splits sit behind VSiN Pro), so they are entered by hand via `import`
    from a CSV (see `template`).

Storage: outputs/betting_splits.csv, long format, append-only history; the
dashboard shows the latest row per (game, book, market, selection).
  captured_at, game_id, book, market, selection, line, odds, pct_handle, pct_bets
  market: spread | moneyline | total. selection: team abbr, or Over/Under.
  line: that selection's spread line (negative = favorite) or the total; blank for ML.

Usage
  python tracking/betting_splits.py fetch-dk
  python tracking/betting_splits.py template --week 15 --books Circa BetMGM
  python tracking/betting_splits.py import --file my_splits.csv [--book Circa]
  python tracking/betting_splits.py show --week 15
"""

import argparse
import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from data.fetch_data import fetch_schedules  # noqa: E402

SPLITS_PATH = config.OUTPUTS_DIR / "betting_splits.csv"
COLUMNS = ["captured_at", "game_id", "book", "market", "selection", "line", "odds",
           "pct_handle", "pct_bets"]
KEY = ["game_id", "book", "market", "selection"]

DK_URL = "https://dknetwork.draftkings.com/draftkings-sportsbook-betting-splits/"
DK_PARAMS = "?tb_eg=88808&itm_content=NFL&tb_edate=n7days&tb_page={page}"
USER_AGENT = "Mozilla/5.0 (compatible; nfl-model-personal/1.0)"
MAX_PAGES = 6

NICKNAME_TO_ABBR = {
    "49ers": "SF", "Bears": "CHI", "Bengals": "CIN", "Bills": "BUF", "Broncos": "DEN",
    "Browns": "CLE", "Buccaneers": "TB", "Cardinals": "ARI", "Chargers": "LAC",
    "Chiefs": "KC", "Colts": "IND", "Commanders": "WAS", "Cowboys": "DAL",
    "Dolphins": "MIA", "Eagles": "PHI", "Falcons": "ATL", "Giants": "NYG",
    "Jaguars": "JAX", "Jets": "NYJ", "Lions": "DET", "Packers": "GB",
    "Panthers": "CAR", "Patriots": "NE", "Raiders": "LV", "Rams": "LA",
    "Ravens": "BAL", "Saints": "NO", "Seahawks": "SEA", "Steelers": "PIT",
    "Texans": "HOU", "Titans": "TEN", "Vikings": "MIN",
}


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat()


def load_splits() -> pd.DataFrame:
    if not SPLITS_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(SPLITS_PATH)


def _append(new: pd.DataFrame) -> int:
    """Append rows whose values differ from that key's latest stored row, so a
    re-fetch with no movement doesn't bloat the history."""
    if new.empty:
        return 0
    old = load_splits()
    if not old.empty:
        latest = (old.sort_values("captured_at").groupby(KEY, dropna=False).tail(1)
                  .set_index(KEY)[["pct_handle", "pct_bets", "line"]])
        keep = []
        for _, r in new.iterrows():
            k = tuple(r[c] for c in KEY)
            if k in latest.index:
                prev = latest.loc[k]
                same = (_eq(prev["pct_handle"], r["pct_handle"]) and _eq(prev["pct_bets"], r["pct_bets"])
                        and _eq(prev["line"], r["line"]))
                if same:
                    continue
            keep.append(r)
        new = pd.DataFrame(keep, columns=COLUMNS)
    if new.empty:
        return 0
    out = pd.concat([old, new], ignore_index=True)[COLUMNS]
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SPLITS_PATH, index=False)
    return len(new)


def _eq(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) < 1e-9


def _schedule_lookup() -> dict:
    """(away, home) -> list of (gameday, game_id) for unplayed + current-season games."""
    s = fetch_schedules(max_season=config.CURRENT_SEASON)
    s = s[s["season"] == config.CURRENT_SEASON]
    out = {}
    for r in s.itertuples():
        out.setdefault((r.away_team, r.home_team), []).append((r.gameday, r.game_id))
    return out


# ---------------------------------------------------------------------------
# DraftKings page parser
# ---------------------------------------------------------------------------
def _text_lines(chunk: str) -> list[str]:
    chunk = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", chunk, flags=re.S)
    chunk = re.sub(r"<[^>]+>", "\n", chunk)
    return [html.unescape(x).strip() for x in chunk.split("\n") if x.strip()]


def _abbr(name: str):
    return NICKNAME_TO_ABBR.get(name.strip().split(" ")[-1])


def _num(text: str):
    t = text.replace("−", "-").replace("+", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def parse_dk_page(page_html: str) -> list[dict]:
    """One dict per event: {away, home, markets: [(market, selection, line, odds, handle, bets)]}.
    DK's column order is Selection, Odds, HANDLE, BETS (handle first)."""
    events = []
    for chunk in page_html.split('class="tb-se rounded')[1:]:
        h5 = re.search(r"<h5.*?</h5>", chunk, flags=re.S)
        if not h5:
            continue
        title = " ".join(_text_lines(h5.group(0)))
        m = re.match(r"(.+?)\s+@\s+(.+)$", title)
        if not m:
            continue
        away, home = _abbr(m.group(1)), _abbr(m.group(2))
        lines = _text_lines(chunk)
        market, rows = None, []
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.startswith("Line movement") or ln.startswith("Splits movement"):
                break
            if ln in ("Moneyline", "Spread", "Total"):
                market = ln.lower()
                i += 1
                continue
            if market and i + 3 < len(lines) and re.fullmatch(r"[+−-]?\d+", lines[i + 1]) \
                    and lines[i + 2].endswith("%") and lines[i + 3].endswith("%"):
                name, odds = ln, _num(lines[i + 1])
                handle, bets = _num(lines[i + 2].rstrip("%")), _num(lines[i + 3].rstrip("%"))
                line_val = None
                if market == "moneyline":
                    sel = _abbr(name)
                elif market == "spread":
                    mm = re.match(r"(.+?)\s+([+−-]?\d+(?:\.\d+)?)$", name)
                    sel = _abbr(mm.group(1)) if mm else None
                    line_val = _num(mm.group(2)) if mm else None
                else:
                    mm = re.match(r"(Over|Under)\s+(\d+(?:\.\d+)?)$", name)
                    sel = mm.group(1) if mm else None
                    line_val = _num(mm.group(2)) if mm else None
                if sel:
                    rows.append((market, sel, line_val, odds, handle, bets))
                i += 4
                continue
            i += 1
        if away and home and rows:
            events.append({"away": away, "home": home, "rows": rows})
    return events


def fetch_dk() -> None:
    lookup = _schedule_lookup()
    captured = _now()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    all_rows, seen = [], set()
    for page in range(1, MAX_PAGES + 1):
        resp = session.get(DK_URL + DK_PARAMS.format(page=page), timeout=30)
        if resp.status_code != 200:
            print(f"  page {page}: HTTP {resp.status_code}, stopping.")
            break
        events = parse_dk_page(resp.text)
        fresh = [e for e in events if (e["away"], e["home"]) not in seen]
        if not fresh:
            break
        for e in fresh:
            seen.add((e["away"], e["home"]))
            cands = lookup.get((e["away"], e["home"]))
            if not cands:
                print(f"  no schedule match for {e['away']} @ {e['home']}")
                continue
            game_id = sorted(cands)[-1][1] if len(cands) == 1 else _closest_unplayed(cands)
            for market, sel, line_val, odds, handle, bets in e["rows"]:
                all_rows.append({"captured_at": captured, "game_id": game_id, "book": "DraftKings",
                                 "market": market, "selection": sel, "line": line_val, "odds": odds,
                                 "pct_handle": handle, "pct_bets": bets})
        time.sleep(1.0)
    added = _append(pd.DataFrame(all_rows, columns=COLUMNS))
    print(f"DraftKings: parsed {len(seen)} games, {len(all_rows)} rows, {added} new/changed rows stored.")


def _closest_unplayed(cands):
    today = pd.Timestamp.now().normalize()
    future = [c for c in cands if pd.Timestamp(c[0]) >= today - pd.Timedelta(days=1)]
    return sorted(future or cands)[0][1]


# ---------------------------------------------------------------------------
# Manual import (Circa / BetMGM / ...)
# ---------------------------------------------------------------------------
def make_template(week: int, books: list[str]) -> None:
    s = fetch_schedules(max_season=config.CURRENT_SEASON)
    s = s[(s["season"] == config.CURRENT_SEASON) & (s["week"] == week)].sort_values("gameday")
    rows = []
    for g in s.itertuples():
        for book in books:
            for market, sels in (("spread", [g.away_team, g.home_team]),
                                 ("moneyline", [g.away_team, g.home_team]),
                                 ("total", ["Over", "Under"])):
                for sel in sels:
                    rows.append({"game_id": g.game_id, "book": book, "market": market,
                                 "selection": sel, "line": "", "pct_bets": "", "pct_handle": ""})
    out = config.OUTPUTS_DIR / f"splits_template_week{week}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Template ({len(rows)} rows) -> {out}")


def import_csv(path: str, book: str = None) -> None:
    df = pd.read_csv(path)
    if book:
        df["book"] = book
    need = {"game_id", "book", "market", "selection", "pct_bets", "pct_handle"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"CSV missing columns: {sorted(missing)}")
    df = df.dropna(subset=["pct_bets", "pct_handle"]).copy()
    df["market"] = df["market"].str.lower().str.strip()
    for c in ("line", "odds"):
        if c not in df.columns:
            df[c] = pd.NA
    df["captured_at"] = _now()
    added = _append(df[COLUMNS])
    print(f"Imported {len(df)} rows from {path}; {added} new/changed rows stored.")


def show(week: int) -> None:
    s = fetch_schedules(max_season=config.CURRENT_SEASON)
    ids = set(s[(s["season"] == config.CURRENT_SEASON) & (s["week"] == week)]["game_id"])
    d = load_splits()
    d = d[d["game_id"].isin(ids)]
    if d.empty:
        print("No splits stored for that week.")
        return
    latest = d.sort_values("captured_at").groupby(KEY, dropna=False).tail(1).copy()
    latest["gap"] = latest["pct_handle"] - latest["pct_bets"]
    pd.set_option("display.width", 200)
    print(latest.sort_values(["game_id", "book", "market"])[
        ["game_id", "book", "market", "selection", "line", "pct_bets", "pct_handle", "gap"]
    ].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-dk")
    t = sub.add_parser("template")
    t.add_argument("--week", type=int, required=True)
    t.add_argument("--books", nargs="+", default=["Circa", "BetMGM"])
    i = sub.add_parser("import")
    i.add_argument("--file", required=True)
    i.add_argument("--book")
    s = sub.add_parser("show")
    s.add_argument("--week", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "fetch-dk":
        fetch_dk()
    elif a.cmd == "template":
        make_template(a.week, a.books)
    elif a.cmd == "import":
        import_csv(a.file, a.book)
    elif a.cmd == "show":
        show(a.week)


if __name__ == "__main__":
    main()
