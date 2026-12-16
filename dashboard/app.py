"""
dashboard/app.py
-----------------
Streamlit dashboard: Week 1 matchups with Vegas market odds (spread, moneyline,
total) next to the model's own prediction, plus a simple "edge" comparison
between the two. Model validation metrics (held-out season vs. Vegas) are
shown at the top for context.

Run with:
    streamlit run dashboard/app.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
import data.build_features as _build_features_module
from data.fetch_data import fetch_team_logos, fetch_schedules, standardize_team_abbrs
from models.train_model import prepare_data, evaluate
from models.predict import (
    load_model_artifacts as _load_model_artifacts,
    predict as _predict,
    predict_total,
    add_market_edges,
    format_spread,
    format_ml,
)

st.set_page_config(page_title="NFL Game Predictions", page_icon="\U0001F3C8", layout="wide")

# Which week to show is a user-selectable dropdown (see main()), defaulting
# to the "current" week -- computed live as the earliest week with any
# unplayed game, not just "most recent game played" (a single Thursday
# opener shouldn't bump it; NFL weeks span Wed/Thu through Sun/Mon).

# "Notable edge" thresholds — just a display cue, not a betting signal.
# The model currently trails Vegas on the 2025 holdout (see metrics below),
# so a big edge is more likely model error than a real market gap. Treat
# these as a diagnostic view of where the model disagrees with the market,
# not a recommendation.
SPREAD_EDGE_THRESHOLD = 2.0    # points
ML_EDGE_THRESHOLD = 0.05       # 5 percentage points

# Approximate team primary/accent colors, picked for visibility as a border
# accent on a dark card (a few teams' true primary is near-black, so those
# use their brighter secondary color instead — this is a visual cue, not a
# brand-accuracy exercise).
TEAM_COLORS = {
    "ARI": "#97233F", "ATL": "#A71930", "BAL": "#3B2A85", "BUF": "#00338D",
    "CAR": "#0085CA", "CHI": "#C83803", "CIN": "#FB4F14", "CLE": "#FF3C00",
    "DAL": "#3357A6", "DEN": "#FB4F14", "DET": "#0076B6", "GB": "#24693D",
    "HOU": "#A71930", "IND": "#254A97", "JAX": "#00A6B7", "KC": "#E31837",
    "LA": "#2C6FBB", "LAC": "#0080C6", "LV": "#C0C0C0", "MIA": "#00A8B0",
    "MIN": "#6B3FA0", "NE": "#C60C30", "NO": "#D3BC8D", "NYG": "#3E5EA8",
    "NYJ": "#1F7A52", "PHI": "#00676E", "PIT": "#FFB612", "SEA": "#69BE28",
    "SF": "#D2001C", "TB": "#D50A0A", "TEN": "#4B92DB", "WAS": "#8C2A2A",
}

CARD_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top left, #2a3b66 0%, #202c48 55%, #1c2438 100%);
}
.hero-box {
    background: linear-gradient(135deg, #2a3552 0%, #242e48 100%);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 1.3rem 1.6rem 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 1.05rem; font-weight: 700; color: #f2f4f8; margin-bottom: 1rem;
}
.hero-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1rem;
}
@media (max-width: 700px) { .hero-grid { grid-template-columns: repeat(2, 1fr); } }
.hero-stat {
    background: rgba(255,255,255,0.07); border-radius: 12px; padding: 0.85rem 1rem;
}
.hero-label {
    font-size: 0.72rem; color: #8a93a6; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem;
}
.hero-value { font-size: 1.65rem; font-weight: 800; color: #f2f4f8; }
.hero-value.accent { color: #3ac982; }
.hero-caption { font-size: 0.82rem; color: #8a93a6; line-height: 1.5; }
.game-card {
    background: linear-gradient(135deg, #2a3552 0%, #232d46 100%);
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.09);
    padding: 1.25rem 1.5rem 1rem 1.5rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    position: relative;
    overflow: hidden;
}
.game-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(0,0,0,0.38);
}
.game-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 5px;
    background: linear-gradient(90deg, var(--away-color) 0%, var(--away-color) 49%, var(--home-color) 51%, var(--home-color) 100%);
}
.game-meta {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.76rem; color: #8a93a6; text-transform: uppercase; letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}
.div-badge {
    background: rgba(255,255,255,0.11); padding: 2px 10px; border-radius: 999px; font-size: 0.68rem;
}
.matchup-title {
    font-size: 1.6rem; font-weight: 800; margin-bottom: 1.1rem; letter-spacing: -0.01em;
    display: flex; align-items: center;
}
.team-logo {
    width: 26px; height: 26px; object-fit: contain; vertical-align: middle;
    margin: 0 0.3rem 0 0; border-radius: 4px;
}
.team-away { color: var(--away-color); }
.team-home { color: var(--home-color); }
.at-sep { color: #5b6478; font-weight: 400; margin: 0 0.4rem; font-size: 1.1rem; }
.stats-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.3rem;
}
@media (max-width: 900px) { .stats-grid { grid-template-columns: 1fr; } }
.col-title {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; color: #6d7690; margin-bottom: 0.55rem;
}
.stat-line { font-size: 0.9rem; color: #ccd2e0; margin-bottom: 0.32rem; }
.stat-line b { color: #f2f4f8; }
.sub { color: #6d7690; }
.pred-spread { font-size: 1.25rem; font-weight: 800; color: #f2f4f8; margin-bottom: 0.55rem; }
.win-bar-wrap { display: flex; align-items: center; gap: 0.5rem; }
.win-bar {
    flex: 1; height: 9px; border-radius: 6px; background: rgba(255,255,255,0.11);
    overflow: hidden; display: flex;
}
/* Two segments so each team's fill LENGTH matches its own percentage --
   away on the left (under the away label), home on the right, split at
   the actual probability boundary. Colored by each team's own accent so
   it's unambiguous which segment belongs to which label. */
.win-bar-seg-away { background: var(--away-color); height: 100%; }
.win-bar-seg-home { background: var(--home-color); height: 100%; }
.win-pct { font-size: 0.76rem; color: #9aa2b6; white-space: nowrap; }
.market-compare { font-size: 0.76rem; color: #6d7690; margin-top: 0.4rem; }
.edge-badge {
    display: inline-block; padding: 3px 11px; border-radius: 999px;
    font-weight: 700; font-size: 0.82rem;
}
.edge-small { background: rgba(58, 201, 130, 0.15); color: #3ac982; }
.edge-medium { background: rgba(255, 176, 32, 0.16); color: #ffb020; }
.edge-large { background: rgba(255, 82, 82, 0.17); color: #ff6b6b; }
.result-correct { background: rgba(58, 201, 130, 0.15); color: #3ac982; }
.result-wrong { background: rgba(255, 82, 82, 0.17); color: #ff6b6b; }
.final-score { font-size: 1.25rem; font-weight: 800; color: #f2f4f8; margin-bottom: 0.55rem; }
.section-divider { margin: 2.2rem 0 1rem 0; border-top: 1px solid rgba(255,255,255,0.14); padding-top: 1.4rem; }
.my-bets {
    margin-top: 0.8rem; padding-top: 0.7rem; border-top: 1px dashed rgba(255,255,255,0.14);
    font-size: 0.8rem; color: #9aa2b6;
}
.analyst-note {
    margin-top: 0.8rem; padding: 0.7rem 0.9rem; border-radius: 10px;
    background: rgba(255, 176, 32, 0.09); border: 1px solid rgba(255, 176, 32, 0.25);
    font-size: 0.8rem; color: #d9c9a8; line-height: 1.5;
}
.analyst-note-label {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; color: #ffb020; margin-bottom: 0.35rem;
}
.splits {
    margin-top: 0.8rem; padding: 0.7rem 0.9rem; border-radius: 10px;
    background: rgba(90, 140, 255, 0.07); border: 1px solid rgba(90, 140, 255, 0.22);
    font-size: 0.78rem; color: #b8c2dc;
}
.splits-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; color: #7aa2ff; margin-bottom: 0.4rem; }
.splits-body { display: flex; flex-wrap: wrap; gap: 0.9rem 1.8rem; align-items: flex-start; }
.splits-books { display: flex; flex-wrap: wrap; gap: 0.9rem 1.4rem; }
.splits-read { flex: 1 1 260px; min-width: 240px; padding-left: 1rem; border-left: 1px solid rgba(122, 162, 255, 0.25); }
.splits-read-label { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.08em; color: #7aa2ff; margin-bottom: 0.3rem; }
.splits-read-item { margin-bottom: 0.3rem; line-height: 1.4; color: #cdd5ea; }
.splits-read-item:before { content: "•  "; color: #7aa2ff; }
.splits-book { min-width: 215px; }
.splits-book-name { font-weight: 700; color: #e4e9f5; margin-bottom: 0.2rem; }
.splits-table { border-collapse: collapse; width: 100%; }
.splits-table th { font-size: 0.66rem; color: #6d7690; text-align: left; font-weight: 600; padding: 1px 6px 1px 0; }
.splits-table td { padding: 1px 6px 1px 0; }
.split-gap { font-weight: 700; }
.split-money { color: #3ac982; }
.split-tix { color: #ffb020; }
.splits-legend { margin-top: 0.45rem; font-size: 0.68rem; color: #6d7690; }
.my-bets-label {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; color: #6d7690; margin-bottom: 0.4rem;
}
.bet-badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-weight: 700; font-size: 0.8rem; margin: 0 0.4rem 0.35rem 0;
}
.bet-win { background: rgba(58, 201, 130, 0.15); color: #3ac982; }
.bet-loss { background: rgba(255, 82, 82, 0.17); color: #ff6b6b; }
.bet-push { background: rgba(154, 162, 182, 0.16); color: #9aa2b6; }
.bet-pending { background: rgba(255, 176, 32, 0.16); color: #ffb020; }
.bets-table-wrap {
    background: linear-gradient(135deg, #2a3552 0%, #232d46 100%);
    border-radius: 16px; border: 1px solid rgba(255,255,255,0.09);
    padding: 1.1rem 1.4rem 1.3rem 1.4rem; overflow-x: auto;
}
.bets-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
.bets-table th {
    text-align: left; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;
    color: #6d7690; padding: 0.4rem 0.7rem; border-bottom: 1px solid rgba(255,255,255,0.12);
}
.bets-table td { padding: 0.55rem 0.7rem; color: #ccd2e0; border-bottom: 1px solid rgba(255,255,255,0.06); }
.bets-table td b { color: #f2f4f8; }
.bets-summary-footer {
    margin-top: 1rem; padding-top: 0.9rem; border-top: 1px solid rgba(255,255,255,0.09);
    font-size: 0.95rem; color: #f2f4f8;
}
.results-table th { text-align: left; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;
    color: #6d7690; padding: 0.4rem 0.7rem; border-bottom: 1px solid rgba(255,255,255,0.12); }
.results-table td { padding: 0.55rem 0.7rem; color: #ccd2e0; border-bottom: 1px solid rgba(255,255,255,0.06); }
.results-table td b { color: #f2f4f8; }
.game-footer {
    margin-top: 0.9rem; padding-top: 0.7rem; border-top: 1px solid rgba(255,255,255,0.09);
    font-size: 0.76rem; color: #8892a8;
}
</style>
"""


def render_hero(metrics: dict) -> str:
    vegas_acc = f"{metrics['vegas_win_accuracy']:.1%}" if "vegas_win_accuracy" in metrics else "n/a"
    vegas_mae = f"{metrics['vegas_mae_margin']:.2f}" if "vegas_mae_margin" in metrics else "n/a"
    return f"""
    <div class="hero-box">
      <div class="hero-title">Model vs. Vegas &mdash; {config.END_SEASON} holdout season</div>
      <div class="hero-grid">
        <div class="hero-stat"><div class="hero-label">Model win accuracy</div>
          <div class="hero-value accent">{metrics['model_win_accuracy']:.1%}</div></div>
        <div class="hero-stat"><div class="hero-label">Vegas win accuracy</div>
          <div class="hero-value">{vegas_acc}</div></div>
        <div class="hero-stat"><div class="hero-label">Model MAE (pts)</div>
          <div class="hero-value accent">{metrics['model_mae_margin']:.2f}</div></div>
        <div class="hero-stat"><div class="hero-label">Vegas MAE (pts)</div>
          <div class="hero-value">{vegas_mae}</div></div>
      </div>
      <div class="hero-caption">
        Evaluated on {metrics['n_test_games']:,} held-out {config.END_SEASON} games
        (walk-forward split &mdash; the model never trained on this season). The model
        currently trails Vegas on both metrics, so treat any "edge" below as a
        diagnostic view of where the model disagrees with the market &mdash; more likely
        model error than a real inefficiency. Not betting advice.
      </div>
    </div>
    """


def edge_tier(value: float, threshold: float) -> str:
    magnitude = abs(value)
    if magnitude >= threshold * 2:
        return "large"
    if magnitude >= threshold:
        return "medium"
    return "small"


def team_logo_img(team: str, team_logos: dict) -> str:
    url = team_logos.get(team)
    return f'<img class="team-logo" src="{url}" alt="{team}">' if url else ""


def render_game_card(row, team_logos: dict, bets: pd.DataFrame = None, notes: pd.DataFrame = None,
                     splits: pd.DataFrame = None) -> str:
    away_color = TEAM_COLORS.get(row["away_team"], "#5b6478")
    home_color = TEAM_COLORS.get(row["home_team"], "#5b6478")
    div_badge = '<span class="div-badge">Division game</span>' if row["div_game"] else ""

    if pd.notna(row["spread_edge"]):
        spread_tier = edge_tier(row["spread_edge"], SPREAD_EDGE_THRESHOLD)
        spread_lean = row["home_team"] if row["spread_edge"] > 0 else row["away_team"]
        spread_badge = (f'<span class="edge-badge edge-{spread_tier}">'
                         f'{row["spread_edge"]:+.1f} pts &middot; {spread_lean}</span>')
    else:
        spread_badge = '<span class="edge-badge">n/a</span>'

    if pd.notna(row["ml_edge"]):
        ml_tier = edge_tier(row["ml_edge"], ML_EDGE_THRESHOLD)
        ml_lean = row["home_team"] if row["ml_edge"] > 0 else row["away_team"]
        ml_badge = (f'<span class="edge-badge edge-{ml_tier}">'
                     f'{row["ml_edge"]:+.1%} &middot; {ml_lean}</span>')
        market_home_pct = row["fair_home_ml_prob"] * 100
        market_away_pct = 100 - market_home_pct
        market_line = (f'<div class="market-compare">Market (fair): {row["away_team"]} '
                        f'{market_away_pct:.0f}% / {row["home_team"]} {market_home_pct:.0f}%</div>')
    else:
        ml_badge = '<span class="edge-badge">n/a</span>'
        market_line = '<div class="market-compare">Market (fair): n/a</div>'

    home_pct = row["pred_home_win_prob"] * 100
    away_pct = 100 - home_pct

    pred_total = row.get("pred_total")
    if pd.notna(pred_total):
        total_edge = pred_total - row["total_line"]
        total_line = (
            f'<div class="stat-line">Total: <b>{pred_total:.1f}</b> '
            f'<span class="sub">({total_edge:+.1f} vs. market)</span></div>'
            f'<div class="stat-line">Implied: <b>{row["away_team"]} {row["pred_away_score"]:.0f} '
            f'&ndash; {row["pred_home_score"]:.0f} {row["home_team"]}</b></div>'
        )
    else:
        total_line = ""

    # Only pass the model's lean to the splits read when it is material.
    splits_spread_lean = None
    if pd.notna(row["spread_edge"]) and abs(row["spread_edge"]) >= 1.0:
        splits_spread_lean = row["home_team"] if row["spread_edge"] > 0 else row["away_team"]
    splits_total_lean = None
    if pd.notna(pred_total) and abs(pred_total - row["total_line"]) >= 2.0:
        splits_total_lean = "Over" if pred_total > row["total_line"] else "Under"

    return f"""
    <div class="game-card" style="--away-color:{away_color}; --home-color:{home_color};">
      <div class="game-meta">
        <span>{row['gameday'].strftime('%a %b %d, %Y')}</span>
        {div_badge}
      </div>
      <div class="matchup-title">
        {team_logo_img(row['away_team'], team_logos)}<span class="team-away">{row['away_team']}</span><span class="at-sep">@</span>{team_logo_img(row['home_team'], team_logos)}<span class="team-home">{row['home_team']}</span>
      </div>
      <div class="stats-grid">
        <div class="stat-col">
          <div class="col-title">VEGAS MARKET</div>
          <div class="stat-line">Spread: <b>{format_spread(row['home_team'], row['away_team'], row['spread_line'])}</b>
            <span class="sub">({format_ml(row['home_spread_odds'])}/{format_ml(row['away_spread_odds'])})</span></div>
          <div class="stat-line">ML: <b>{row['home_team']} {format_ml(row['home_moneyline'])}</b> / {row['away_team']} {format_ml(row['away_moneyline'])}</div>
          <div class="stat-line">Total: <b>{row['total_line']:.1f}</b>
            <span class="sub">(o {format_ml(row['over_odds'])}/u {format_ml(row['under_odds'])})</span></div>
        </div>
        <div class="stat-col">
          <div class="col-title">OUR MODEL</div>
          <div class="pred-spread">{format_spread(row['home_team'], row['away_team'], row['pred_margin'])}</div>
          {total_line}
          <div class="win-bar-wrap">
            <span class="win-pct">{row['away_team']} {away_pct:.0f}%</span>
            <div class="win-bar">
              <div class="win-bar-seg-away" style="width:{away_pct:.1f}%;"></div>
              <div class="win-bar-seg-home" style="width:{home_pct:.1f}%;"></div>
            </div>
            <span class="win-pct">{row['home_team']} {home_pct:.0f}%</span>
          </div>
          {market_line}
        </div>
        <div class="stat-col">
          <div class="col-title">EDGE (MODEL &minus; MARKET)</div>
          <div class="stat-line">Spread: {spread_badge}</div>
          <div class="stat-line">Moneyline: {ml_badge}</div>
        </div>
      </div>
      <div class="game-footer">{format_weather(row)} &middot; Rest: {row['home_team']} {row['home_rest_days']}d / {row['away_team']} {row['away_rest_days']}d</div>
      {render_analyst_note_block(row['game_id'], notes) if notes is not None else ""}
      {render_splits_block(row['game_id'], splits, row['away_team'], row['home_team'], splits_spread_lean, splits_total_lean) if splits is not None else ""}
      {render_bets_block(row['game_id'], bets) if bets is not None else ""}
    </div>
    """


def render_result_card(row, team_logos: dict, bets: pd.DataFrame = None, splits: pd.DataFrame = None) -> str:
    """Card for an already-played game: the frozen (open-line) prediction
    from prediction_log.parquet next to the actual result, with the two
    correctness calls kept as separate badges -- a model can get the
    winner right while missing the spread call, or vice versa."""
    away_color = TEAM_COLORS.get(row["away_team"], "#5b6478")
    home_color = TEAM_COLORS.get(row["home_team"], "#5b6478")
    div_badge = '<span class="div-badge">Division game</span>' if row["div_game"] else ""

    home_pct = row["pred_home_win_prob"] * 100
    away_pct = 100 - home_pct

    def badge(correct) -> str:
        if correct is None:
            return '<span class="edge-badge">n/a</span>'
        cls = "result-correct" if correct else "result-wrong"
        label = "Correct" if correct else "Wrong"
        return f'<span class="edge-badge {cls}">{label}</span>'

    if row["home_score"] == row["away_score"]:
        winner_badge = '<span class="edge-badge">Push (tie)</span>'
    else:
        winner_badge = badge(bool(row["winner_correct"]))
    spread_badge = badge(None if row["spread_correct"] is None else bool(row["spread_correct"]))
    own_line_badge = badge(bool(row["beat_own_line"]))

    final_score = (f"{row['away_team']} {row['away_score']:.0f} &ndash; "
                   f"{row['home_team']} {row['home_score']:.0f}")

    return f"""
    <div class="game-card" style="--away-color:{away_color}; --home-color:{home_color};">
      <div class="game-meta">
        <span>{row['gameday'].strftime('%a %b %d, %Y')} &middot; FINAL</span>
        {div_badge}
      </div>
      <div class="matchup-title">
        {team_logo_img(row['away_team'], team_logos)}<span class="team-away">{row['away_team']}</span><span class="at-sep">@</span>{team_logo_img(row['home_team'], team_logos)}<span class="team-home">{row['home_team']}</span>
      </div>
      <div class="stats-grid">
        <div class="stat-col">
          <div class="col-title">VEGAS MARKET (OPEN)</div>
          <div class="stat-line">Spread: <b>{format_spread(row['home_team'], row['away_team'], row['open_spread_line'])}</b></div>
          <div class="stat-line">ML: <b>{row['home_team']} {format_ml(row['open_home_moneyline'])}</b> / {row['away_team']} {format_ml(row['open_away_moneyline'])}</div>
          <div class="stat-line">Total: <b>{row['open_total_line']:.1f}</b></div>
        </div>
        <div class="stat-col">
          <div class="col-title">OUR MODEL (PREDICTED)</div>
          <div class="pred-spread">{format_spread(row['home_team'], row['away_team'], row['pred_margin'])}</div>
          <div class="win-bar-wrap">
            <span class="win-pct">{row['away_team']} {away_pct:.0f}%</span>
            <div class="win-bar">
              <div class="win-bar-seg-away" style="width:{away_pct:.1f}%;"></div>
              <div class="win-bar-seg-home" style="width:{home_pct:.1f}%;"></div>
            </div>
            <span class="win-pct">{row['home_team']} {home_pct:.0f}%</span>
          </div>
        </div>
        <div class="stat-col">
          <div class="col-title">RESULT</div>
          <div class="final-score">{final_score}</div>
          <div class="stat-line">Winner call: {winner_badge}</div>
          <div class="stat-line">Spread call: {spread_badge}</div>
          <div class="stat-line">Beat own line: {own_line_badge} <span class="sub">(ref. only)</span></div>
        </div>
      </div>
      {render_splits_block(row['game_id'], splits, row['away_team'], row['home_team']) if splits is not None else ""}
      {render_bets_block(row['game_id'], bets) if bets is not None else ""}
    </div>
    """


BET_RESULT_ICON = {"win": "✓", "loss": "✗", "push": "–", "pending": "?"}
BET_RESULT_CLASS = {"win": "bet-win", "loss": "bet-loss", "push": "bet-push", "pending": "bet-pending"}


@st.cache_data(ttl=300)
def load_bets() -> pd.DataFrame:
    """Your own placed bets (tracking/bet_tracker.py) -- has nothing to do
    with the model's predictions, just a record of real action taken."""
    bets_path = config.OUTPUTS_DIR / "bets.csv"
    if not bets_path.exists():
        return pd.DataFrame()
    return pd.read_csv(bets_path)


def render_bets_block(game_id: str, bets: pd.DataFrame) -> str:
    game_bets = bets[bets["game_id"] == game_id] if not bets.empty else bets
    if game_bets.empty:
        return ""
    badges = []
    for _, b in game_bets.iterrows():
        line_str = f" {b['line']:+g}" if pd.notna(b.get("line")) else ""
        type_str = "" if b["bet_type"] == "spread" else f" {b['bet_type']}"
        label = f"{b['team']}{line_str}{type_str}"
        cls = BET_RESULT_CLASS.get(b["result"], "bet-pending")
        icon = BET_RESULT_ICON.get(b["result"], "?")
        badges.append(f'<span class="bet-badge {cls}">{label} {icon}</span>')
    return f'<div class="my-bets"><div class="my-bets-label">MY BETS</div>{"".join(badges)}</div>'


@st.cache_data(ttl=300)
def load_analyst_notes() -> pd.DataFrame:
    """Manual, human-written caveats on a specific game's prediction (e.g.
    a weather call, or a known model-quirk explanation) -- deliberately
    NOT a change to the model's own stored prediction, which stays
    untouched for honest grading. This is a separate, clearly-labeled
    annotation layer only, added by hand per game as needed."""
    path = config.OUTPUTS_DIR / "analyst_notes.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def render_analyst_note_block(game_id: str, notes: pd.DataFrame) -> str:
    game_notes = notes[notes["game_id"] == game_id] if not notes.empty else notes
    if game_notes.empty:
        return ""
    items = "".join(f'<div>{n["note"]}</div>' for _, n in game_notes.iterrows())
    return f'<div class="analyst-note"><div class="analyst-note-label">ANALYST NOTE</div>{items}</div>'


@st.cache_data(ttl=300)
def load_betting_splits() -> pd.DataFrame:
    """Latest %bets / %handle per game, book, market and side
    (tracking/betting_splits.py). Empty frame when nothing's been captured."""
    path = config.OUTPUTS_DIR / "betting_splits.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    key = ["game_id", "book", "market", "selection"]
    return df.sort_values("captured_at").groupby(key, dropna=False).tail(1)


SPLITS_GAP_FLAG = 10  # pts of handle-minus-bets gap worth highlighting


SPLITS_PUBLIC_MIN = 60  # % of bets on one side before we call it "the public side"


def splits_takeaways(g: pd.DataFrame, away: str, home: str,
                     model_spread_lean: str = None, model_total_lean: str = None) -> list[str]:
    """Plain-English reads of one game's splits. Public side = where the
    tickets are (retail book: DraftKings); money side = where %handle runs
    well ahead of %bets (Circa if we have it, since it is the sharp-leaning
    book, else DraftKings -- which is only a retail-money signal, not a pro
    signal). Model overlay is only passed when the model's lean is material."""
    books = set(g["book"])
    public_book = next((b for b in ("DraftKings", "BetMGM", "Circa") if b in books), None)
    money_book = "Circa" if "Circa" in books else public_book
    if public_book is None:
        return []

    def side_rows(book: str, market: str) -> pd.DataFrame:
        r = g[(g["book"] == book) & (g["market"] == market)].copy()
        r["gap"] = r["pct_handle"] - r["pct_bets"]
        return r

    def label(r, market: str) -> str:
        if market == "spread" and pd.notna(r["line"]):
            return f'{r["selection"]} {r["line"]:+g}'
        if market == "total" and pd.notna(r["line"]):
            return f'{r["selection"]} {r["line"]:g}'
        return str(r["selection"])

    money_name = "Pros (Circa)" if money_book == "Circa" else "Bigger money"
    out = []
    for market, title in (("spread", "Spread"), ("total", "Total"), ("moneyline", "ML")):
        pr, mr = side_rows(public_book, market), side_rows(money_book, market)
        if pr.empty or mr.empty:
            continue
        pub = pr.loc[pr["pct_bets"].idxmax()]
        has_public = pub["pct_bets"] >= SPLITS_PUBLIC_MIN
        mon = mr.loc[mr["gap"].idxmax()]
        has_money = mon["gap"] >= SPLITS_GAP_FLAG
        pub_sel, mon_sel = pub["selection"], mon["selection"]
        before = len(out)
        if has_public and has_money and pub_sel != mon_sel:
            out.append(f'<b>{title}:</b> public is on {label(pub, market)} ({pub["pct_bets"]:.0f}% of bets) but '
                       f'{money_name.lower()} is on {label(mon, market)} ({mon["pct_bets"]:.0f}% of bets but '
                       f'{mon["pct_handle"]:.0f}% of handle). <span class="split-money">Tickets vs. money split.</span>')
        elif has_public and has_money:
            out.append(f'<b>{title}:</b> public and {money_name.lower()} both on {label(pub, market)} '
                       f'({pub["pct_bets"]:.0f}% bets, {mon["pct_handle"]:.0f}% handle).')
        elif has_public:
            out.append(f'<b>{title}:</b> public side is {label(pub, market)} ({pub["pct_bets"]:.0f}% of bets); '
                       f'no unusual money behind it.')
        elif has_money:
            out.append(f'<b>{title}:</b> tickets are about even, but {money_name.lower()} leans '
                       f'{label(mon, market)} ({mon["pct_bets"]:.0f}% of bets but {mon["pct_handle"]:.0f}% of handle).')
        if len(out) == before:
            continue
        lean = model_spread_lean if market == "spread" else model_total_lean if market == "total" else None
        if lean:
            roles = []
            if has_public and lean == pub_sel:
                roles.append("with the public")
            if has_money and lean == mon_sel:
                roles.append("with the money")
            head = f'Model leans {lean}' + (" ATS" if market == "spread" else "") + ": "
            if roles:
                out.append(head + " and ".join(roles) + ".")
            else:
                out.append(head + "against the " + ("public" if has_public else "money") + " side.")
    extremes = g[(g["pct_bets"] == 0) | (g["pct_bets"] == 100) | (g["pct_handle"] == 0) | (g["pct_handle"] == 100)]
    if not extremes.empty:
        out.append('<span class="split-tix">Thin market:</span> some sides show 0% or 100%, so treat those reads as noise.')
    return out[:8]


def render_splits_block(game_id: str, splits: pd.DataFrame, away: str, home: str,
                        model_spread_lean: str = None, model_total_lean: str = None) -> str:
    """Per-book betting splits for one game. Gap = %handle - %bets: a big
    positive gap means larger-than-average bets on that side (money), a big
    negative gap means a ticket-heavy (public) side. Built as ONE unindented,
    blank-line-free string (Streamlit's markdown truncates it otherwise)."""
    if splits is None or splits.empty:
        return ""
    g = splits[splits["game_id"] == game_id]
    if g.empty:
        return ""

    def sel_label(r) -> str:
        if r["market"] == "spread" and pd.notna(r["line"]):
            return f'{r["selection"]} {r["line"]:+g}'
        if r["market"] == "total" and pd.notna(r["line"]):
            return f'{r["selection"]} {r["line"]:g}'
        return str(r["selection"])

    def sort_key(r):
        order = {"spread": 0, "moneyline": 1, "total": 2}[r["market"]]
        side = 0 if r["selection"] in (away, "Over") else 1
        return (order, side)

    book_order = {"Circa": 0, "DraftKings": 1, "BetMGM": 2}
    parts = []
    for book in sorted(g["book"].unique(), key=lambda b: book_order.get(b, 9)):
        b = g[g["book"] == book]
        stamp = pd.to_datetime(b["captured_at"], utc=True).max().tz_convert("America/New_York")
        rows = []
        for _, r in sorted(b.iterrows(), key=lambda x: sort_key(x[1])):
            gap = r["pct_handle"] - r["pct_bets"]
            cls = ""
            if gap >= SPLITS_GAP_FLAG:
                cls = " split-money"
            elif gap <= -SPLITS_GAP_FLAG:
                cls = " split-tix"
            rows.append(
                f'<tr><td>{r["market"].title()[:6] if r["market"] != "moneyline" else "ML"}</td>'
                f'<td>{sel_label(r)}</td><td>{r["pct_bets"]:.0f}%</td><td>{r["pct_handle"]:.0f}%</td>'
                f'<td class="split-gap{cls}">{gap:+.0f}</td></tr>')
        parts.append(
            f'<div class="splits-book"><div class="splits-book-name">{book} '
            f'<span class="sub">updated {stamp:%a} {stamp.hour % 12 or 12}:{stamp:%M} {stamp:%p} ET</span></div>'
            f'<table class="splits-table"><tr><th></th><th>Side</th><th>Bets</th><th>Handle</th><th>Gap</th></tr>'
            f'{"".join(rows)}</table></div>')
    legend = ('<div class="splits-legend">Gap = % handle &minus; % bets. '
              '<span class="split-money">+10 or more</span>: bigger-than-average bets (money). '
              '<span class="split-tix">&minus;10 or less</span>: ticket-heavy (public). '
              'DraftKings is a retail book, so its "money" side is a hint, not proof of pro action; '
              'Circa is the sharp-leaning book.</div>')
    takeaways = splits_takeaways(g, away, home, model_spread_lean, model_total_lean)
    read = ""
    if takeaways:
        read = ('<div class="splits-read"><div class="splits-read-label">THE READ</div>'
                + "".join(f'<div class="splits-read-item">{t}</div>' for t in takeaways) + '</div>')
    return (f'<div class="splits"><div class="splits-label">BETTING SPLITS</div>'
            f'<div class="splits-body"><div class="splits-books">{"".join(parts)}</div>{read}</div>{legend}</div>')


def _use_live_predictions_for_pending(week_predictions: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """For a game that hasn't been played yet, prefer the CURRENT live
    prediction (this page load's model run + market line) over whatever
    was frozen in prediction_log at snapshot time. The frozen snapshot
    exists so an already-PLAYED game grades against an honest, unmoving
    "what we called before kickoff" -- but for a game that hasn't
    happened, showing a stale number (e.g. from before a QB-attribution
    fix, or before this week's injury report existed) is just confusing,
    not more honest, and would silently disagree with the live number
    already shown in the upcoming-game card above it on the same page."""
    if week_predictions.empty or live.empty:
        return week_predictions
    wp = week_predictions.copy()
    live_by_game = live.set_index("game_id")
    col_map = {
        "pred_margin": "pred_margin", "pred_home_win_prob": "pred_home_win_prob",
        "open_spread_line": "spread_line", "open_home_moneyline": "home_moneyline",
        "open_away_moneyline": "away_moneyline",
    }
    pending_idx = wp.index[~wp["is_final"]]
    for idx in pending_idx:
        gid = wp.at[idx, "game_id"]
        if gid not in live_by_game.index:
            continue
        for wp_col, live_col in col_map.items():
            wp.at[idx, wp_col] = live_by_game.at[gid, live_col]
    return wp


def render_model_results_table(week_predictions: pd.DataFrame) -> str:
    """Consolidated table version of the per-card RESULT block already
    shown in the Completed Games cards above -- same winner/spread split,
    just all in one place for a week-at-a-glance view. Includes games that
    haven't been played yet (is_final=False) as a row showing TBD for
    anything that depends on a final score -- accuracy stats below only
    count the final ones."""
    if week_predictions.empty:
        return ""

    def badge(correct) -> str:
        if correct is None:
            return '<span class="edge-badge">TBD</span>'
        cls = "result-correct" if correct else "result-wrong"
        label = "Correct" if correct else "Wrong"
        return f'<span class="edge-badge {cls}">{label}</span>'

    rows = []
    for _, r in week_predictions.sort_values("gameday").iterrows():
        pred_spread = format_spread(r["home_team"], r["away_team"], r["pred_margin"])
        if r["is_final"]:
            actual_spread = format_spread(r["home_team"], r["away_team"], r["actual_margin"])
            actual_cell = f'<b>{r["away_score"]:.0f}&ndash;{r["home_score"]:.0f}</b> ({actual_spread})'
        else:
            actual_cell = "TBD"
        if r["is_final"] and r["home_score"] == r["away_score"]:
            winner_badge = '<span class="edge-badge">Push (tie)</span>'
        else:
            winner_badge = badge(r["winner_correct"])
        spread_badge = badge(r["spread_correct"])
        own_line_badge = badge(r["beat_own_line"])
        rows.append(
            f'<tr><td>{r["away_team"]} @ <b>{r["home_team"]}</b></td>'
            f'<td>{pred_spread}</td>'
            f'<td>{r["pred_home_win_prob"]*100:.0f}% {r["home_team"]}</td>'
            f'<td>{actual_cell}</td>'
            f'<td>{winner_badge}</td>'
            f'<td>{spread_badge}</td>'
            f'<td>{own_line_badge}</td></tr>'
        )

    final = week_predictions[week_predictions["is_final"]]
    n = len(final)
    decided = final[final["home_score"] != final["away_score"]]
    win_acc = decided["winner_correct"].astype(float).mean() if len(decided) else None
    win_str = f"{win_acc:.0%}" if win_acc is not None else "n/a"
    ats_valid = final["spread_correct"].dropna()
    ats_acc = ats_valid.mean() if not ats_valid.empty else None
    ats_str = f"{ats_acc:.0%}" if ats_acc is not None else "n/a"
    own_line_acc = final["beat_own_line"].mean() if n else None
    own_line_str = f"{own_line_acc:.0%}" if own_line_acc is not None else "n/a"
    pending = len(week_predictions) - n
    pending_str = f" &middot; {pending} game(s) still TBD" if pending else ""

    # Every line of this HTML block must stay unindented with no blank
    # lines -- Streamlit's markdown pass (even with unsafe_allow_html)
    # treats an indented line or a blank-line gap inside the block as an
    # indented code fence and stops rendering it as real HTML partway
    # through, which silently truncated this table to one row before.
    return (
        '<div class="bets-table-wrap"><table class="bets-table results-table">'
        '<thead><tr><th>Game</th><th>Predicted Spread</th><th>Predicted ML</th>'
        '<th>Actual (Margin)</th><th>Winner Call</th><th>Spread Call</th>'
        '<th>Beat Own Line <span class="sub">(ref.)</span></th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<div class="bets-summary-footer">Winner accuracy: <b>{win_str}</b> ({n} graded games) '
        f'&middot; Spread (ATS) vs. market accuracy: <b>{ats_str}</b> '
        f'&middot; Beat own line (reference, not vs. market): <b>{own_line_str}</b>{pending_str}</div></div>'
    )


def render_score_prediction_table(week_predictions: pd.DataFrame) -> str:
    """Predicted final score (derived from pred_margin + pred_total) vs. the
    actual score. Only games with a logged pred_total appear; the O/U call is
    graded against the OPEN total, matching the tracker. Same unindented,
    blank-line-free HTML rule as the other tables."""
    if week_predictions.empty or "pred_total" not in week_predictions.columns:
        return ""
    df = week_predictions[week_predictions["pred_total"].notna()].sort_values("gameday")
    if df.empty:
        return ""

    def badge(correct) -> str:
        if correct is None or pd.isna(correct):
            return '<span class="edge-badge">TBD</span>'
        cls = "result-correct" if correct else "result-wrong"
        return f'<span class="edge-badge {cls}">{"Correct" if correct else "Wrong"}</span>'

    rows = []
    margin_miss, total_miss, mkt_total_miss, mkt_margin_miss, ou_hits = [], [], [], [], []
    for _, r in df.iterrows():
        ph = (r["pred_total"] + r["pred_margin"]) / 2
        pa = (r["pred_total"] - r["pred_margin"]) / 2
        pred_cell = f'{r["away_team"]} {pa:.0f} &ndash; {ph:.0f} {r["home_team"]}'
        mkt_total = r["open_total_line"]
        mkt_cell = f"{mkt_total:.1f}" if pd.notna(mkt_total) else "n/a"
        if r["is_final"]:
            at = r["home_score"] + r["away_score"]
            actual_cell = f'<b>{r["away_team"]} {r["away_score"]:.0f} &ndash; {r["home_score"]:.0f} {r["home_team"]}</b>'
            m_miss = r["pred_margin"] - r["actual_margin"]
            t_miss = r["pred_total"] - at
            margin_miss.append(abs(m_miss))
            total_miss.append(abs(t_miss))
            if pd.notna(r["open_spread_line"]):
                mkt_margin_miss.append(abs(r["open_spread_line"] - r["actual_margin"]))
            if pd.notna(mkt_total):
                mkt_total_miss.append(abs(mkt_total - at))
                ou = None if at == mkt_total else bool((at > mkt_total) == (r["pred_total"] > mkt_total))
                if ou is not None:
                    ou_hits.append(ou)
            else:
                ou = None
            margin_cell = f"{abs(m_miss):.1f}"
            total_cell = f'{r["pred_total"]:.1f} vs. {at:.0f} ({abs(t_miss):.1f} off, {"high" if t_miss > 0 else "low"})'
        else:
            actual_cell, margin_cell, ou = "TBD", "&ndash;", None
            total_cell = f'{r["pred_total"]:.1f}'
        lean = "Over" if (pd.notna(mkt_total) and r["pred_total"] > mkt_total) else "Under"
        rows.append(
            f'<tr><td>{r["away_team"]} @ <b>{r["home_team"]}</b></td>'
            f'<td>{pred_cell}</td><td>{actual_cell}</td><td>{margin_cell}</td>'
            f'<td>{total_cell}</td><td>{mkt_cell}</td>'
            f'<td>{lean} {badge(ou)}</td></tr>'
        )

    n = len(margin_miss)
    if n:
        footer = (
            f'Margin MAE: model <b>{np.mean(margin_miss):.1f}</b> vs. market '
            f'<b>{np.mean(mkt_margin_miss):.1f}</b> &middot; '
            f'Total MAE: model <b>{np.mean(total_miss):.1f}</b> vs. market '
            f'<b>{np.mean(mkt_total_miss):.1f}</b> &middot; '
            f'O/U vs. open total: <b>{sum(ou_hits)}/{len(ou_hits)}</b> ({n} graded games)'
        )
    else:
        footer = "No graded games yet."
    return (
        '<div class="bets-table-wrap"><table class="bets-table results-table">'
        '<thead><tr><th>Game</th><th>Predicted Score</th><th>Actual Score</th>'
        '<th>Margin Off By <span class="sub">(pts)</span></th>'
        '<th>Total: Pred vs. Actual</th>'
        '<th>Market Total <span class="sub">(open)</span></th><th>O/U Call</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<div class="bets-summary-footer">{footer}</div></div>'
    )


FAVORITE_BUCKETS = ["Short fav (<=3)", "Middle (3-7)", "Large fav (7+)"]


def _favorite_bucket(abs_margin: float) -> str:
    if abs_margin >= 7:
        return "Large fav (7+)"
    if abs_margin <= 3:
        return "Short fav (<=3)"
    return "Middle (3-7)"


def _add_bucket_cols(df: pd.DataFrame, pred_col: str, market_col: str) -> pd.DataFrame:
    """Tags each game with OUR predicted favorite-size bucket, the
    MARKET's own bucket (from the same-magnitude spread line), the edge
    between the two, and whether the buckets agree -- e.g. we predict a
    7+ pt favorite while the market has the same team as only a -3
    favorite is a bucket MISMATCH, which a table bucketed only on our own
    prediction (the old version of this table) couldn't distinguish from
    a game where we and the market both saw a big favorite."""
    d = df.copy()
    d["_our_bucket"] = d[pred_col].abs().apply(_favorite_bucket)
    d["_market_bucket"] = d[market_col].abs().apply(_favorite_bucket)
    d["_edge"] = d[pred_col] - d[market_col]
    d["_bucket_match"] = d["_our_bucket"] == d["_market_bucket"]
    return d


def _agreement_stats(df: pd.DataFrame, winner_col: str, spread_col: str) -> dict:
    """Returns {'Agree': (n, ml_acc, ats_acc), 'Mismatch': (...)} -- winner
    and spread accuracy kept as two separate numbers throughout, never
    collapsed into one 'correct?' column."""
    out = {}
    for label, mask in [("Agree", df["_bucket_match"]), ("Mismatch", ~df["_bucket_match"])]:
        g = df[mask]
        if g.empty:
            out[label] = (0, None, None)
            continue
        ats = g[spread_col].dropna()
        ats_acc = ats.mean() if not ats.empty else None
        out[label] = (len(g), g[winner_col].mean(), ats_acc)
    return out


@st.cache_data(ttl=3600)
def load_holdout_agreement_breakdown(feature_cols):
    """Same agree-vs-mismatch split as the current week, but over the full
    2025 holdout season (249 games) -- a much more reliable sample than a
    single week, shown alongside it for context."""
    model, calibrator, _ = load_model_artifacts()
    df = pd.read_parquet(config.PROCESSED_DATA_DIR / "game_level_features.parquet")
    _, test, _ = prepare_data(df)
    predicted = predict(test, feature_cols)
    predicted["winner_correct"] = (predicted["pred_margin"] > 0).astype(int) == predicted["home_win"]
    covered_home = (predicted["actual_margin"] - predicted["spread_line"]) > 0
    leans_home = (predicted["pred_margin"] - predicted["spread_line"]) > 0
    predicted["spread_correct"] = np.where(leans_home, covered_home, ~covered_home)
    predicted = _add_bucket_cols(predicted, "pred_margin", "spread_line")
    return _agreement_stats(predicted, "winner_correct", "spread_correct")


def render_bucket_discrepancy_section(week_predictions: pd.DataFrame, feature_cols) -> str:
    """Two parts: a per-game log of OUR predicted favorite-size bucket vs.
    the MARKET's bucket (sorted by |edge| so the biggest disagreements are
    on top), then an Agree-vs-Mismatch accuracy summary for this week and
    the 2025 holdout. The bucket/edge comparison itself only needs our
    prediction and the market's line -- both known before kickoff -- so a
    still-pending game still gets a real row here, just with TBD for the
    two correctness columns; the Agree/Mismatch accuracy stats below only
    count games that are actually final."""
    if week_predictions.empty:
        return ""
    tagged = _add_bucket_cols(week_predictions, "pred_margin", "open_spread_line")
    tagged = tagged.sort_values("_edge", key=lambda s: s.abs(), ascending=False)

    def badge(correct) -> str:
        if correct is None:
            return '<span class="edge-badge">TBD</span>'
        cls = "result-correct" if correct else "result-wrong"
        return f'<span class="edge-badge {cls}">{"Correct" if correct else "Wrong"}</span>'

    log_rows = []
    for _, r in tagged.iterrows():
        our_spread = format_spread(r["home_team"], r["away_team"], r["pred_margin"])
        mkt_spread = format_spread(r["home_team"], r["away_team"], r["open_spread_line"])
        match_badge = ('<span class="bet-badge bet-win">match</span>' if r["_bucket_match"]
                        else '<span class="bet-badge bet-loss">mismatch</span>')
        log_rows.append(
            f'<tr><td>{r["away_team"]} @ <b>{r["home_team"]}</b></td>'
            f'<td>{our_spread} <span class="sub">({r["_our_bucket"]})</span></td>'
            f'<td>{mkt_spread} <span class="sub">({r["_market_bucket"]})</span></td>'
            f'<td>{r["_edge"]:+.1f} pts</td>'
            f'<td>{match_badge}</td>'
            f'<td>{badge(r["winner_correct"])}</td>'
            f'<td>{badge(r["spread_correct"])}</td></tr>'
        )

    week_stats = _agreement_stats(tagged[tagged["is_final"]], "winner_correct", "spread_correct")
    holdout_stats = load_holdout_agreement_breakdown(feature_cols)

    def cell(stats, label):
        n, ml, ats = stats[label]
        if n == 0:
            return "n/a"
        ml_str = f"{ml:.0%}" if ml is not None else "n/a"
        ats_str = f"{ats:.0%}" if ats is not None else "n/a"
        return f"ML {ml_str} / ATS {ats_str} (n={n})"

    summary_rows = "".join(
        f'<tr><td><b>{label}</b></td><td>{cell(week_stats, label)}</td><td>{cell(holdout_stats, label)}</td></tr>'
        for label in ["Agree", "Mismatch"]
    )

    return (
        '<div class="bets-table-wrap"><table class="bets-table results-table">'
        '<thead><tr><th>Game</th><th>Our Predicted Spread (bucket)</th>'
        '<th>Market Spread (bucket)</th><th>Edge</th><th>Bucket</th>'
        '<th>Winner Call</th><th>Spread Call</th></tr></thead>'
        f'<tbody>{"".join(log_rows)}</tbody></table>'
        '<div class="bets-summary-footer">Sorted by |edge| (our predicted spread minus the market '
        'spread) -- biggest disagreements first. A "mismatch" means our own predicted favorite-size '
        'bucket differs from the market\'s, e.g. we call a 7+ pt favorite on a team the market only '
        'has at -3.</div></div>'
        '<div class="bets-table-wrap" style="margin-top:0.9rem;"><table class="bets-table results-table">'
        '<thead><tr><th>Bucket vs. Market</th><th>This Week</th>'
        '<th>2025 Holdout (249 games, reference)</th></tr></thead>'
        f'<tbody>{summary_rows}</tbody></table>'
        '<div class="bets-summary-footer">Does the model do better or worse specifically when it '
        'disagrees with the market\'s favorite-size read, vs. when they agree?</div></div>'
    )


def render_bets_summary_table(bets: pd.DataFrame, week: int) -> str:
    view = bets[bets["week"] == week].sort_values(["result", "team"])
    if view.empty:
        return ""

    rows = []
    for _, b in view.iterrows():
        line_str = f"{b['line']:+g}" if pd.notna(b.get("line")) else ""
        cls = BET_RESULT_CLASS.get(b["result"], "bet-pending")
        icon = BET_RESULT_ICON.get(b["result"], "?")
        rows.append(
            f'<tr><td>{b["week"]}</td><td><b>{b["team"]}</b></td><td>{b["bet_type"]}</td>'
            f'<td>{line_str}</td><td>{b["opponent"]}</td>'
            f'<td><span class="bet-badge {cls}">{icon} {b["result"]}</span></td></tr>'
        )

    graded = view[view["result"].isin(["win", "loss", "push"])]
    w = int((graded["result"] == "win").sum())
    l = int((graded["result"] == "loss").sum())
    p = int((graded["result"] == "push").sum())
    pending = int((view["result"] == "pending").sum())
    decided = w + l
    win_pct = f"{w / decided:.1%}" if decided else "n/a"
    pending_str = f" &middot; {pending} still pending" if pending else ""

    # See the comment in render_model_results_table: this block must stay
    # one unindented, blank-line-free run of HTML or Streamlit's markdown
    # pass truncates it into a code block partway through.
    return (
        '<div class="bets-table-wrap"><table class="bets-table">'
        '<thead><tr><th>Week</th><th>Team</th><th>Type</th><th>Line</th><th>Opp</th><th>Result</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<div class="bets-summary-footer">Record: <b>{w}-{l}-{p}</b> '
        f'({win_pct} of decided bets){pending_str}</div></div>'
    )


def _model_files_signature() -> str:
    """Mtime-based cache-busting key. Without this, @st.cache_resource below
    would keep serving whatever model it first loaded for the entire
    lifetime of the Streamlit process -- even after a git pull replaces
    margin_model.joblib/total_model.joblib/feature_columns.joblib on disk
    with a freshly retrained version, since a redeploy doesn't always
    fully restart the process. Confirmed: this exact staleness broke the
    live dashboard with a feature_names mismatch right after the
    knn_pred_margin retrain -- the deployed process kept the old model in
    memory while the new feature_columns.joblib (with the extra feature)
    had already landed on disk."""
    names = ["margin_model.joblib", "win_calibrator.joblib", "feature_columns.joblib", "total_model.joblib"]
    paths = [config.MODELS_DIR / n for n in names]
    return "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in paths if p.exists())


@st.cache_resource
def _cached_model_artifacts(signature: str):
    return _load_model_artifacts()


def load_model_artifacts():
    return _cached_model_artifacts(_model_files_signature())


@st.cache_data(ttl=3600)
def load_holdout_metrics(feature_cols):
    model, calibrator, _ = load_model_artifacts()
    df = pd.read_parquet(config.PROCESSED_DATA_DIR / "game_level_features.parquet")
    _, test, _ = prepare_data(df)
    return evaluate(model, calibrator, test, feature_cols)


def _upcoming_code_signature() -> str:
    """Mtimes of the files that change what build_upcoming_features returns
    (feature code, config, QB overrides). Part of load_upcoming's cache key
    so a redeploy can't keep serving predictions built by older code."""
    paths = [Path(_build_features_module.__file__), config.OUTPUTS_DIR / "qb_starter_overrides.csv", Path(config.__file__)]
    return "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in paths if p.exists())


@st.cache_data(ttl=3600)
def _cached_upcoming(season: int, signature: str):
    # A soft redeploy re-runs this script but keeps already-imported modules
    # in memory, so reload the feature code whenever the signature changes.
    importlib.reload(_build_features_module)
    return _build_features_module.build_upcoming_features(season=season)


def load_upcoming(season: int):
    return _cached_upcoming(season, _upcoming_code_signature())


@st.cache_data(ttl=1800)
def load_full_schedule(season: int) -> pd.DataFrame:
    """Every regular-season game for the season, played or not -- cheap
    (schedule only, no play-by-play/feature build), used for the week
    selector, bye-week detection, the current-week determination, and the
    schedule-only view for weeks we haven't run predictions for yet."""
    sched = fetch_schedules(max_season=season, force_refresh=True)
    sched = standardize_team_abbrs(sched, ["home_team", "away_team"])
    sched = sched[(sched["season"] == season) & (sched["game_type"] == "REG")].copy()
    sched["gameday"] = pd.to_datetime(sched["gameday"])
    return sched.sort_values(["week", "gameday"])


def get_bye_teams(schedule: pd.DataFrame, season: int, week: int) -> list[str]:
    """All 32 teams minus whoever's playing this week -- schedule-derived
    (the full season's team set), not hardcoded, so it stays correct
    across relocations/renames without a code change."""
    all_teams = sorted(set(schedule["home_team"]) | set(schedule["away_team"]))
    week_games = schedule[schedule["week"] == week]
    playing = set(week_games["home_team"]) | set(week_games["away_team"])
    return [t for t in all_teams if t not in playing]


def render_schedule_card(row, team_logos: dict, notes: pd.DataFrame = None) -> str:
    """Lightweight matchup card for a week we haven't run predictions for
    yet -- just who's playing, when, and the market line if one already
    exists (some future weeks open lines early), with no model output.
    Still shows analyst notes (e.g. a confirmed injury/QB-override) since
    that context matters even before we're formally predicting the game."""
    away_color = TEAM_COLORS.get(row["away_team"], "#5b6478")
    home_color = TEAM_COLORS.get(row["home_team"], "#5b6478")
    div_badge = '<span class="div-badge">Division game</span>' if row["div_game"] else ""
    if pd.notna(row.get("spread_line")):
        market_line = (f'<div class="stat-line">Spread: <b>'
                        f'{format_spread(row["home_team"], row["away_team"], row["spread_line"])}</b></div>')
    else:
        market_line = '<div class="stat-line sub">Line not posted yet</div>'
    note_block = render_analyst_note_block(row["game_id"], notes) if notes is not None else ""
    return (
        f'<div class="game-card" style="--away-color:{away_color}; --home-color:{home_color};">'
        f'<div class="game-meta"><span>{row["gameday"].strftime("%a %b %d, %Y")}</span>{div_badge}</div>'
        f'<div class="matchup-title">{team_logo_img(row["away_team"], team_logos)}'
        f'<span class="team-away">{row["away_team"]}</span><span class="at-sep">@</span>'
        f'{team_logo_img(row["home_team"], team_logos)}<span class="team-home">{row["home_team"]}</span></div>'
        f'{market_line}{note_block}</div>'
    )


def render_bye_teams_block(bye_teams: list[str], team_logos: dict) -> str:
    if not bye_teams:
        return ""
    logos = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:0.3rem;margin:0 0.9rem 0.5rem 0;">'
        f'{team_logo_img(t, team_logos)}<b>{t}</b></span>'
        for t in bye_teams
    )
    return (
        '<div class="bets-table-wrap" style="margin-bottom:1.1rem;">'
        '<div class="my-bets-label" style="margin-bottom:0.6rem;">TEAMS ON BYE</div>'
        f'<div>{logos}</div></div>'
    )


@st.cache_data(ttl=600)
def load_completed(season: int, week: int) -> pd.DataFrame:
    """Already-played games for this week, using the FROZEN prediction from
    prediction_log.parquet (the same open-line snapshot the tracker grades
    against) joined with the final score -- not a live recompute, so this
    matches whatever `snapshot`/`update-results` would produce. Only covers
    games that were snapshotted (all Week 1 games already are); an
    unsnapshotted played game just won't have a row here."""
    log_path = config.OUTPUTS_DIR / "prediction_log.parquet"
    if not log_path.exists():
        return pd.DataFrame()
    log = pd.read_parquet(log_path)
    log = log[(log["season"] == season) & (log["week"] == week)]
    if log.empty:
        return pd.DataFrame()

    schedules = fetch_schedules(max_season=season, force_refresh=True)
    schedules = standardize_team_abbrs(schedules, ["home_team", "away_team"])
    schedules = schedules[(schedules["season"] == season) & (schedules["week"] == week)]
    scores = schedules[["game_id", "home_score", "away_score"]]

    merged = log.merge(scores, on="game_id", how="left")
    completed = merged[merged["home_score"].notna()].copy()
    if completed.empty:
        return completed

    completed["gameday"] = pd.to_datetime(completed["gameday"])
    actual_margin = completed["home_score"] - completed["away_score"]
    actual_winner = np.where(
        completed["home_score"] > completed["away_score"], "home",
        np.where(completed["away_score"] > completed["home_score"], "away", "tie"),
    )
    completed["winner_correct"] = (
        ((completed["pred_margin"] > 0) & (actual_winner == "home")) |
        ((completed["pred_margin"] < 0) & (actual_winner == "away"))
    )
    has_spread = completed["open_spread_line"].notna()
    covered_home = (actual_margin - completed["open_spread_line"]) > 0
    leans_home = (completed["pred_margin"] - completed["open_spread_line"]) > 0
    spread_hit = np.where(leans_home, covered_home, ~covered_home)
    completed["spread_correct"] = [
        (bool(hit) if has else None) for hit, has in zip(spread_hit, has_spread)
    ]

    # "Beat our own line" -- a SEPARATE question from spread_correct above.
    # spread_correct asks "did disagreeing with the MARKET's real, bettable
    # line pay off" (leans relative to open_spread_line); this asks "was
    # our own predicted margin, taken as a line on its own, an accurate
    # call" (leans relative to pred_margin itself). They can diverge on a
    # near-tie game: e.g. we predict MIN -1.2 vs. a market of MIN -1.5 --
    # if MIN wins by 17, our own number is trivially beaten (correct here)
    # even though our tiny lean away from the market's specific number
    # graded as wrong under spread_correct.
    covered_own = (actual_margin - completed["pred_margin"]) > 0
    leans_home_own = completed["pred_margin"] > 0
    completed["beat_own_line"] = np.where(leans_home_own, covered_own, ~covered_own)

    return completed.sort_values("gameday")


@st.cache_data(ttl=600)
def load_week_predictions(season: int, week: int) -> pd.DataFrame:
    """Every snapshotted game for this week, played or not -- unlike
    load_completed (played games only, used for the result cards), this
    feeds the summary tables so a still-pending game (SNF, MNF) shows up
    as a row with TBD in place of anything that depends on a final score,
    rather than vanishing from those tables until it's graded. The
    predicted-spread-vs-market comparison doesn't need a final score at
    all, so that part is still meaningful for a pending game."""
    log_path = config.OUTPUTS_DIR / "prediction_log.parquet"
    if not log_path.exists():
        return pd.DataFrame()
    log = pd.read_parquet(log_path)
    log = log[(log["season"] == season) & (log["week"] == week)]
    if log.empty:
        return log

    schedules = fetch_schedules(max_season=season, force_refresh=True)
    schedules = standardize_team_abbrs(schedules, ["home_team", "away_team"])
    schedules = schedules[(schedules["season"] == season) & (schedules["week"] == week)]
    scores = schedules[["game_id", "home_score", "away_score"]]

    merged = log.merge(scores, on="game_id", how="left")
    merged["gameday"] = pd.to_datetime(merged["gameday"])
    merged["is_final"] = merged["home_score"].notna()

    actual_margin = merged["home_score"] - merged["away_score"]
    actual_winner = np.where(
        merged["home_score"] > merged["away_score"], "home",
        np.where(merged["away_score"] > merged["home_score"], "away", "tie"),
    )
    winner_correct = (
        ((merged["pred_margin"] > 0) & (actual_winner == "home")) |
        ((merged["pred_margin"] < 0) & (actual_winner == "away"))
    )
    has_spread = merged["open_spread_line"].notna()
    covered_home = (actual_margin - merged["open_spread_line"]) > 0
    leans_home = (merged["pred_margin"] - merged["open_spread_line"]) > 0
    spread_hit = np.where(leans_home, covered_home, ~covered_home)
    covered_own = (actual_margin - merged["pred_margin"]) > 0
    leans_home_own = merged["pred_margin"] > 0
    beat_own = np.where(leans_home_own, covered_own, ~covered_own)

    final = merged["is_final"]
    merged["actual_margin"] = np.where(final, actual_margin, np.nan)
    merged["winner_correct"] = [
        (bool(v) if f else None) for v, f in zip(winner_correct, final)
    ]
    merged["spread_correct"] = [
        (bool(v) if (f and hs) else None) for v, f, hs in zip(spread_hit, final, has_spread)
    ]
    merged["beat_own_line"] = [
        (bool(v) if f else None) for v, f in zip(beat_own, final)
    ]
    return merged.sort_values("gameday")


@st.cache_data(ttl=86400)
def load_team_logos() -> dict:
    """team_abbr -> ESPN logo URL. Cached a full day since this almost
    never changes; display-only, never touches the model."""
    df = fetch_team_logos()
    if df.empty:
        return {}
    return dict(zip(df["team_abbr"], df["team_logo_espn"]))


def predict(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    return _predict(df, feature_cols)


def format_weather(row) -> str:
    if row["is_outdoor"] == 0:
        return "Dome / indoor (climate controlled)"
    return f"~{row['temp']:.0f}°F, {row['wind']:.0f} mph wind — season avg, no forecast yet"


def main():
    st.markdown(CARD_CSS, unsafe_allow_html=True)

    st.title("\U0001F3C8 NFL Game Predictions")
    st.caption(
        "Predicted point margin & win probability vs. the Vegas closing line. "
        "**Positive margin/spread = home team favored** in the raw numbers "
        "throughout; spreads are also shown in standard betting notation "
        "(favorite negative) for easy comparison."
    )

    model, calibrator, feature_cols = load_model_artifacts()

    with st.spinner("Evaluating on held-out season..."):
        metrics = load_holdout_metrics(feature_cols)
    st.markdown(render_hero(metrics), unsafe_allow_html=True)

    team_logos = load_team_logos()
    bets = load_bets()
    notes = load_analyst_notes()
    splits = load_betting_splits()

    with st.spinner("Loading schedule..."):
        schedule = load_full_schedule(config.CURRENT_SEASON)

    if schedule.empty:
        st.warning(f"No schedule found for {config.CURRENT_SEASON}.")
        return

    all_weeks = sorted(int(w) for w in schedule["week"].unique())
    unplayed_weeks = schedule.loc[schedule["home_score"].isna(), "week"]
    current_week = int(unplayed_weeks.min()) if not unplayed_weeks.empty else all_weeks[-1]
    default_index = all_weeks.index(current_week) if current_week in all_weeks else 0

    week_choice = st.selectbox(
        "Week", options=all_weeks, index=default_index,
        format_func=lambda w: f"Week {w}" + (" (current)" if w == current_week else ""),
    )

    bye_teams = get_bye_teams(schedule, config.CURRENT_SEASON, week_choice)
    if bye_teams:
        st.markdown(render_bye_teams_block(bye_teams, team_logos), unsafe_allow_html=True)

    st.subheader(f"{config.CURRENT_SEASON} Season — Week {week_choice}")

    week_sched = schedule[schedule["week"] == week_choice]
    any_unplayed = week_sched["home_score"].isna().any()
    any_played = week_sched["home_score"].notna().any()
    predicted = pd.DataFrame()

    if week_choice > current_week:
        # A future week nobody's played yet -- just show the matchups,
        # no reason to run the full model before it's worth predicting.
        st.caption("Schedule only -- predictions haven't been run for this week yet.")
        for _, row in week_sched.sort_values("gameday").iterrows():
            st.markdown(render_schedule_card(row, team_logos, notes), unsafe_allow_html=True)

    else:
        if week_choice == current_week and any_unplayed:
            with st.spinner(f"Building features for Week {week_choice}..."):
                upcoming = load_upcoming(config.CURRENT_SEASON)
            week_games = upcoming[upcoming["week"] == week_choice] if not upcoming.empty else upcoming

            if not week_games.empty:
                predicted = predict(week_games, feature_cols)
                predicted = predict_total(predicted, feature_cols)
                predicted = add_market_edges(predicted)

                teams = sorted(set(predicted["home_team"]) | set(predicted["away_team"]))
                team_choice = st.multiselect("Filter by team", options=teams)
                view = predicted.copy()
                if team_choice:
                    view = view[view["home_team"].isin(team_choice) | view["away_team"].isin(team_choice)]
                view = view.sort_values("gameday")

                if view.empty:
                    st.info("No games match the current filters.")
                else:
                    for _, row in view.iterrows():
                        st.markdown(render_game_card(row, team_logos, bets, notes, splits), unsafe_allow_html=True)

        if any_played:
            with st.spinner("Loading completed games..."):
                completed = load_completed(config.CURRENT_SEASON, week_choice)
                week_predictions = load_week_predictions(config.CURRENT_SEASON, week_choice)
                week_predictions = _use_live_predictions_for_pending(week_predictions, predicted)

            if not completed.empty:
                st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
                st.subheader(f"Completed Games — Week {week_choice}")
                st.caption(
                    "Frozen open-line prediction (from the weekly tracker snapshot, or a "
                    "leak-free retrospective rebuild if that week wasn't snapshotted before "
                    "kickoff) vs. the actual result. Winner call = straight-up/moneyline; "
                    "spread call = against-the-spread -- these can and do disagree."
                )
                for _, row in completed.iterrows():
                    st.markdown(render_result_card(row, team_logos, bets, splits), unsafe_allow_html=True)

            if not week_predictions.empty:
                st.markdown(f"##### Model Results Summary — Week {week_choice}")
                st.caption(
                    "Still-pending games show TBD rather than being left out, and use today's LIVE "
                    "prediction/market line (matching the upcoming-game card above) rather than a "
                    "possibly-stale snapshot -- already-final games below still use the frozen "
                    "snapshot from before kickoff, which is what they were actually graded against."
                )
                st.markdown(render_model_results_table(week_predictions), unsafe_allow_html=True)

                score_table = render_score_prediction_table(week_predictions)
                if score_table:
                    st.markdown(f"##### Predicted Score vs. Actual — Week {week_choice}")
                    st.caption(
                        "Predicted score = model margin + model total, split between the two teams. "
                        "Week 4 is the first week with a total model, so its totals were logged from the "
                        "pre-game Sunday-morning run; later weeks come from the regular snapshot."
                    )
                    st.markdown(score_table, unsafe_allow_html=True)

                st.markdown("##### Our Prediction vs. Market Favorite-Size Bucket")
                st.markdown(render_bucket_discrepancy_section(week_predictions, feature_cols), unsafe_allow_html=True)

    if not bets.empty and (bets["week"] == week_choice).any():
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.subheader(f"My Bets — Week {week_choice} Summary")
        st.markdown(render_bets_summary_table(bets, week_choice), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
