"""Shared look and pieces for both dashboard pages."""
import base64
import html
import sys

import altair as alt
import streamlit as st

sys.path.insert(0, "src")
from playbook import OPTION_NAMES, call_sheet, fourth_down, kill_pairs, route_sheet  # noqa: E402
from matchup import scout  # noqa: E402
from recommend import PLAYS, recommend, situation_row  # noqa: E402


# ---- Tokens ---------------------------------------------------------------------------
# Apple-style light UI: gray page, white tiles, near-black text, one blue accent, black hero tile.
C = dict(
    accent="#0071e3",
    blue="#0071e3",      # series 1: model / realistic calls
    orange="#ff9500",    # series 2: coaches
    red="#ff3b30",       # negative
    gray="#d2d2d7",      # rare calls (model guessing)
    muted="#6e6e73", faint="#86868b", text="#1d1d1f",
    grid="#f0f0f3", domain="#d2d2d7",
    turf="#173524", turf2="#1a3b28",
)
ES = " "   # keeps short pairs ("3rd & 7") from breaking across lines

def inject_css():
    st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {
  --pc-page: #f5f5f7; --pc-surface: #ffffff; --pc-surface-2: #f5f5f7; --pc-border: #e8e8ed;
  --pc-border-strong: #d2d2d7; --pc-text: #1d1d1f; --pc-muted: #6e6e73; --pc-faint: #86868b;
  --pc-accent: #0071e3; --pc-blue: #0071e3; --pc-link: #0066cc;
  --pc-ease: cubic-bezier(.28,.11,.32,1);
  --pc-font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Inter, Helvetica, Arial, sans-serif;
}
html, body, .stApp, [data-testid="stSidebar"], button, input, textarea, [data-baseweb] {
  font-family: var(--pc-font) !important;
}
.stApp { background: var(--pc-page); color: var(--pc-text); -webkit-font-smoothing: antialiased; }
h1, h2, h3 { letter-spacing: -0.015em; }
[data-testid="stMainBlockContainer"] { padding-top: 4.2rem; max-width: 1240px; }
a { color: var(--pc-link); }

/* Frosted top bar with the two pages, like apple.com's global nav */
header[data-testid="stHeader"] { background: rgba(245,245,247,.8); backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px); border-bottom: 1px solid rgba(0,0,0,.06); }
[data-testid="stTopNavLinkContainer"] { margin-right: 2px; }
[data-testid="stTopNavLink"] { padding: 6px 14px !important; border-radius: 980px; background: transparent !important;
  transition: background-color 200ms var(--pc-ease); }
[data-testid="stTopNavLink"] p { font-size: 13px !important; font-weight: 400 !important; color: rgba(29,29,31,.8); letter-spacing: -0.01em; }
[data-testid="stTopNavLink"]:hover p { color: var(--pc-text); }
[data-testid="stTopNavLink"][aria-current="page"] { background: rgba(0,0,0,.06) !important; }
[data-testid="stTopNavLink"][aria-current="page"] p { color: var(--pc-text); font-weight: 600 !important; }
[data-testid="stMetricValue"], .pc-num { font-variant-numeric: tabular-nums; }

/* Reruns swap content in place instead of dimming the whole page */
[data-stale="true"], .stale-element { opacity: 1 !important; filter: none !important; transition: none !important; }

/* Controls: pill buttons and segmented controls */
[data-testid^="stBaseButton"] { border-radius: 980px !important; font-weight: 400; letter-spacing: -0.01em; }
[data-testid="stButtonGroup"] [data-testid^="stBaseButton"] { padding-left: 16px; padding-right: 16px; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInputContainer"] { border-radius: 12px !important; }

/* Sidebar */
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--pc-border); }
[data-testid="stSidebar"] h3 { font-size: 12px; font-weight: 600; color: var(--pc-faint);
  letter-spacing: .02em; margin: 1rem 0 .1rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-color: var(--pc-border); }

/* Tabs and expanders */
[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--pc-border); }
[data-baseweb="tab"] { padding: 0 0 .6rem; }
[data-baseweb="tab"] p { font-size: 15px; }
[data-testid="stExpander"] details { border: 0; border-radius: 18px; background: var(--pc-surface); }
[data-testid="stExpander"] summary p { font-size: 14px; }

/* Header: small brand line, then a centered hero per page */
.pc-top { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin-bottom: .2rem; }
.pc-title { font-size: 15px; font-weight: 600; letter-spacing: -0.01em; margin: 0; color: var(--pc-text); }
.pc-fresh { font-size: 12px; color: var(--pc-faint); }
.pc-hero { text-align: center; margin: 22px auto 30px; max-width: 760px; }
.pc-hero h2 { font-size: clamp(40px, 5vw, 56px); font-weight: 600; letter-spacing: -0.005em; line-height: 1.07;
  margin: 0; padding: 0; color: var(--pc-text); }
.pc-hero p { font-size: clamp(19px, 2vw, 24px); line-height: 1.25; color: var(--pc-text); margin: 10px 0 0;
  letter-spacing: .01em; font-weight: 400; }

/* Scorebug */
.pc-bug { display: flex; flex-wrap: wrap; align-items: stretch; border-radius: 18px; overflow: hidden; background: var(--pc-surface);
  font-variant-numeric: tabular-nums; margin-bottom: .8rem; }
.pc-bug > div { padding: 12px 18px; display: flex; flex-direction: column; justify-content: center;
  border-right: 1px solid var(--pc-border); }
.pc-bug > div:last-child { border-right: 0; margin-left: auto; }
.pc-bug .team { min-width: 96px; }
.pc-bug .abbr { font-weight: 600; font-size: 17px; display: flex; align-items: center; gap: 7px; }
.pc-bug .pts { font-weight: 600; font-size: 17px; margin-left: 10px; }
.pc-bug .poss { width: 7px; height: 7px; border-radius: 50%; background: var(--pc-accent); }
.pc-bug .tos { display: flex; gap: 3px; margin-top: 6px; }
.pc-bug .tos i { width: 14px; height: 3px; border-radius: 2px; background: var(--pc-text); }
.pc-bug .tos i.used { background: var(--pc-border-strong); }
.pc-bug .k { font-size: 12px; color: var(--pc-faint); margin-bottom: 2px; }
.pc-bug .v { font-size: 17px; font-weight: 600; white-space: nowrap; }
.pc-bug .dd { background: rgba(0,113,227,.07); }
.pc-bug .dd .v { color: var(--pc-accent); }
.pc-field img, img.pc-field { width: 100%; display: block; border-radius: 18px; }

/* Tiles */
.pc-card { background: var(--pc-surface); border-radius: 22px; padding: 26px 28px; }
.pc-eyebrow { font-size: 14px; color: #bf4800; font-weight: 600; display: flex; align-items: center; gap: 8px; letter-spacing: -0.01em; }
.pc-eyebrow .dot { display: none; }
.pc-call { font-size: clamp(32px, 3.4vw, 44px); font-weight: 600; letter-spacing: -0.01em; line-height: 1.08;
  margin: 6px 0 8px; text-wrap: balance; }
.pc-call .depth { color: var(--pc-faint); font-weight: 500; font-size: .5em; letter-spacing: 0; white-space: nowrap; }
.pc-sub { font-size: 15px; color: var(--pc-muted); line-height: 1.47; letter-spacing: -0.01em; }
.pc-note { font-size: 14px; color: #bf4800; margin-top: 12px; line-height: 1.45; }
.pc-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: 22px;
  border-top: 1px solid var(--pc-border); padding-top: 16px; }
.pc-stat { padding-right: 12px; }
.pc-stat + .pc-stat { padding-left: 16px; border-left: 1px solid var(--pc-border); }
.pc-stat .k { font-size: 12px; color: var(--pc-faint); line-height: 1.35; }
.pc-stat .v { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; margin-top: 2px; }
.pc-stats.two { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 16px; }
.pc-stats.two .pc-stat:nth-child(3) { border-left: 0; padding-left: 0; }
.pc-stat .s { font-size: 13px; color: var(--pc-muted); line-height: 1.4; }
.pc-section { font-size: 24px; font-weight: 600; letter-spacing: -0.01em; margin: 34px 0 4px; color: var(--pc-text); }
.pc-section-sub { font-size: 15px; color: var(--pc-muted); margin-bottom: 14px; line-height: 1.47; letter-spacing: -0.01em; }

/* The call: a black tile, like Apple's Pro product tiles */
.pc-card.pc-black { background: #000; color: #f5f5f7; }
.pc-black .pc-eyebrow { color: #2997ff; }
.pc-black .pc-call { color: #f5f5f7; }
.pc-black .pc-call .depth { color: #86868b; }
.pc-route { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin: 2px 0 12px; }
.pc-route .k { font-size: 12px; color: #86868b; }
.pc-route .r { font-size: 22px; font-weight: 600; color: #2997ff; letter-spacing: -0.01em; }
.pc-route .w { font-size: 14px; color: #a1a1a6; }
.pc-black .pc-sub, .pc-black .pc-stat .s { color: #a1a1a6; }
.pc-black .pc-stat .k { color: #86868b; }
.pc-black .pc-stats, .pc-black .pc-stat + .pc-stat { border-color: #333336; }
.pc-black .pc-note { color: #ffb340; }

/* 4th-down options */
.pc-opts-wrap { container-type: inline-size; margin-top: 16px; }
.pc-opts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.pc-opt { border-radius: 16px; padding: 14px 16px; background: var(--pc-surface-2); box-shadow: inset 0 0 0 1px transparent;
  transition: box-shadow 200ms var(--pc-ease); min-width: 0; }
.pc-opt.best { box-shadow: inset 0 0 0 2px var(--pc-accent); background: rgba(0,113,227,.05); }
.pc-opt.off { opacity: .5; }
.pc-opt .n { font-size: 14px; color: var(--pc-muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 8px; }
.pc-opt.best .n span { color: var(--pc-accent); font-weight: 600; }
.pc-opt .v { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; margin: 2px 0; line-height: 1.2;
  letter-spacing: -0.01em; overflow-wrap: anywhere; }
.pc-opt .v .u { font-size: 13px; font-weight: 400; color: var(--pc-muted); margin-left: 4px; letter-spacing: 0; }
.pc-opt .d { font-size: 13px; color: var(--pc-muted); line-height: 1.45; }
@container (max-width: 560px) {
  .pc-opts { grid-template-columns: 1fr; gap: 8px; }
  .pc-opt { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 14px; align-items: center; }
  .pc-opt .n { grid-column: 1; justify-content: flex-start; }
  .pc-opt .d { grid-column: 1; }
  .pc-opt .v { grid-column: 2; grid-row: 1 / span 2; text-align: right; margin: 0; white-space: nowrap; }
  .pc-opt .v .u { display: block; margin-left: 0; }
}

/* Coverage list: name + plain meaning, share, bar (this defense) with a tick (league) */
.pc-cvs { display: grid; gap: 12px; margin: 14px 0 6px; }
.pc-cv { display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "n v" "b b";
  column-gap: 12px; row-gap: 6px; align-items: baseline; font-variant-numeric: tabular-nums; }
.pc-cv .n { grid-area: n; font-size: 15px; font-weight: 600; color: var(--pc-text); min-width: 0; }
.pc-cv .n span { display: block; font-size: 12px; font-weight: 400; color: var(--pc-muted); margin-top: 1px; }
.pc-cv .v { grid-area: v; font-size: 15px; font-weight: 600; color: var(--pc-text); }
.pc-cv .b { grid-area: b; position: relative; height: 6px; border-radius: 3px; background: var(--pc-surface); }
.pc-cv .b i { position: absolute; inset: 0 auto 0 0; border-radius: 3px; background: var(--pc-blue); }
.pc-cv .b b { position: absolute; top: -3px; width: 2px; height: 12px; margin-left: -1px; border-radius: 1px;
  background: var(--pc-text); }
.pc-cv.dim .n, .pc-cv.dim .v { font-weight: 400; color: var(--pc-muted); font-size: 13px; }
.pc-cvs.tight { gap: 9px; margin: 10px 0 4px; }
.pc-cvs.tight .pc-cv .n, .pc-cvs.tight .pc-cv .v { font-size: 14px; font-weight: 500; }
.pc-cv-key { font-size: 12px; color: var(--pc-muted); margin-bottom: 4px; }

/* Route mix: bar = recommended share, tick = how often QBs target it */
.pc-rts { display: grid; gap: 10px; margin-top: 12px; }
.pc-rt { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; grid-template-areas: "n v d" "b b b";
  align-items: baseline; column-gap: 12px; row-gap: 5px; font-size: 13px; font-variant-numeric: tabular-nums; }
.pc-rt .n { grid-area: n; color: var(--pc-text); white-space: nowrap; }
.pc-rt .n span { font-size: 9px; color: var(--pc-muted); margin-left: 2px; }
.pc-rt.up .n span { color: var(--pc-blue); }
.pc-rt.pick .n { font-weight: 600; }
.pc-rt.pick .n::after { content: "Primary"; margin-left: 8px; padding: 1px 7px; border-radius: 9px; font-size: 10px;
  font-weight: 600; color: #fff; background: var(--pc-blue); vertical-align: 1px; }
.pc-rt .b { grid-area: b; position: relative; height: 6px; border-radius: 3px; background: var(--pc-surface); }
.pc-rt .b i { position: absolute; inset: 0 auto 0 0; border-radius: 3px; background: var(--pc-blue); opacity: .85; }
.pc-rt.down .b i { opacity: .4; }
.pc-rt .b b { position: absolute; top: -3px; width: 2px; height: 12px; margin-left: -1px; border-radius: 1px;
  background: var(--pc-text); }
.pc-rt .v { grid-area: v; text-align: right; font-weight: 600; color: var(--pc-text); }
.pc-rt .d { grid-area: d; text-align: right; color: var(--pc-muted); white-space: nowrap; min-width: 62px; }

/* Box looks + kills */
.pc-looks { display: flex; gap: 3px; height: 8px; margin: 10px 0 8px; }
.pc-looks i { display: block; border-radius: 4px; background: var(--pc-blue); min-width: 3px; }
.pc-looks-l { display: flex; gap: 3px; font-size: 12px; color: var(--pc-muted); font-variant-numeric: tabular-nums; }
.pc-looks-l span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.pc-kill { display: grid; grid-template-columns: 18px minmax(0,1fr) 16px minmax(0,1.2fr); align-items: center;
  gap: 6px 12px; padding: 14px 18px; border-radius: 18px; margin-top: 10px; background: var(--pc-surface); }
.pc-kill .i { font-size: 12px; color: var(--pc-faint); font-variant-numeric: tabular-nums; }
.pc-kill .l { font-size: 12px; color: var(--pc-faint); }
.pc-kill .p { font-size: 16px; font-weight: 600; }
.pc-kill .val { grid-column: 2 / -1; display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: baseline;
  font-variant-numeric: tabular-nums; font-size: 14px; font-weight: 600; padding-top: 8px; border-top: 1px solid var(--pc-border); }
.pc-kill .val span { font-size: 13px; font-weight: 400; color: var(--pc-muted); }
.pc-kill .now { grid-column: 2 / -1; font-size: 13px; color: var(--pc-accent); }
.pc-kill .arr { color: var(--pc-faint); font-size: 16px; }

.pc-tag { font-size: 12px; font-weight: 500; padding: 2px 10px; border-radius: 980px; color: var(--pc-muted);
  background: var(--pc-surface-2); white-space: nowrap; }

/* Charts sit on white tiles */
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { background: var(--pc-surface); border-radius: 22px;
  overflow: hidden; }

/* One gentle entrance when a result changes; none for people who prefer less motion */
@keyframes pc-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.pc-anim { animation: pc-in 320ms var(--pc-ease) both; }
@media (prefers-reduced-motion: reduce) { .pc-anim { animation: none; } .pc-opt { transition: none; } }
/* Phones */
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 3.6rem 1rem 3rem; }
  .pc-top { flex-direction: column; align-items: flex-start; gap: 2px; }
  .pc-hero { margin: 10px auto 22px; }
  .pc-hero h2 { font-size: 34px; }
  .pc-hero p { font-size: 17px; }
  .pc-card { padding: 20px 18px; border-radius: 18px; }
  .pc-call { font-size: 30px; }
  .pc-section { font-size: 21px; margin-top: 26px; }
  .pc-stat .v { font-size: 20px; }
  .pc-stat .k, .pc-stat .s { white-space: normal; }
  .pc-bug > div { padding: 8px 10px; }
  .pc-bug .team { min-width: 0; }
  .pc-bug .v, .pc-bug .abbr, .pc-bug .pts { font-size: 15px; }
  .pc-kill { grid-template-columns: 16px minmax(0,1fr); padding: 12px 14px; }
  .pc-kill .arr { display: none; }
  .pc-kill > div:nth-of-type(3) { grid-column: 2; }
  .pc-looks-l span { font-size: 11px; }
  /* Live: controls first, then the call, then the call mix and scouting */
  .st-key-pc-callgrid [data-testid="stHorizontalBlock"] { display: flex; flex-direction: column; gap: 0; }
  .st-key-pc-callgrid [data-testid="stColumn"], .st-key-pc-callgrid [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
  .st-key-pc-callgrid [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] { display: contents; }
  .st-key-pc-ctl { order: 1; } .st-key-pc-main { order: 2; margin-top: 12px; } .st-key-pc-side { order: 3; }
}
@media (max-width: 900px) {
  .pc-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 12px; }
  .pc-stat:nth-child(3) { border-left: 0; padding-left: 0; }
  .pc-bug { flex-wrap: wrap; } .pc-bug > div:last-child { margin-left: 0; }
}
</style>
""")


def hero(title, sub):
    st.html(f'<div class="pc-hero"><h2>{html.escape(title)}</h2><p>{html.escape(sub)}</p></div>')


ARROW = '<span class="arr" aria-hidden="true">→</span>'   # st.html strips inline SVG


# ---- Cached model calls -----------------------------------------------------------------
@st.cache_data
def teams():
    return sorted(PLAYS[PLAYS.season == PLAYS.season.max()].posteam.dropna().unique())


@st.cache_data
def referees():
    recent = PLAYS[PLAYS.season >= PLAYS.season.max() - 1]
    return sorted(recent.official_name.dropna().unique())


@st.cache_data(max_entries=256)
def scout_for(down, togo, yardline, **kw):
    import pandas as _pd
    return scout(_pd.DataFrame([situation_row(down, togo, yardline, **kw)]), kw.get("defense"))


COVERAGE_TEXT = {"Cover 0": "Man, no deep safety (usually a blitz)", "Cover 1": "Man, one deep safety",
                 "Cover 2": "Zone, two deep safeties", "Cover 3": "Zone, three deep defenders",
                 "Cover 4": "Quarters zone, four deep", "Cover 6": "Quarters one side, Cover 2 the other",
                 "2-Man": "Man underneath, two deep safeties"}


def scout_html(s):
    """Defense scouting card: likely coverages, safety look, blitz, and edges that held up."""
    if not s:
        return ""
    who = e(s["defense"]) if s["defense"] else "A league-average defense"
    cov = sorted(s["coverage"].items(), key=lambda kv: -kv[1])
    league = s.get("coverage_league", {})
    top = max(p for _, p in cov)
    show = [(c, p) for c, p in cov if p >= .03]
    other = sum(p for c, p in cov if p < .03)
    rows = []
    for c, p in show:
        tick = (f'<b style="left:{min(league[c] / top, 1) * 100:.1f}%"></b>' if s["defense"] and c in league else "")
        rows.append(f'<div class="pc-cv"><div class="n">{e(c)}<span>{e(COVERAGE_TEXT.get(c, ""))}</span></div>'
                    f'<div class="v">{p:.0%}</div><div class="b"><i style="width:{p / top * 100:.1f}%"></i>{tick}</div></div>')
    if other >= .005:
        rows.append(f'<div class="pc-cv dim"><div class="n">Other</div><div class="v">{other:.0%}</div></div>')
    key = ("Bars: this defense here. Dark ticks: the league in the same spot." if s["defense"] else
           "League average in this spot.")
    lg = (lambda v: f"league {v:.0%}") if s["defense"] else (lambda v: "league, this spot")
    stats = (stat("One deep safety", f"{s['one_high']:.0%}", f"Cover 0/1/3 · {lg(s['one_high_league'])}")
             + stat("Blitz (5+ rushers)", f"{s['blitz']:.0%}", lg(s["blitz_league"])))
    notes = []
    for n in s["notes"]:
        good = n["edge_2025"] > 0
        notes.append(f'{"✓" if good else "✗"} <b>{e(n["call"])}</b> {"has beaten" if good else "has struggled against"} '
                     f'{e(n["look"])}: {n["edge_2022_24"]:+.2f} pts (2022–24), {n["edge_2025"]:+.2f} (2025). '
                     f'Expect {e(n["look"])} {n["chance"]:.0%} of the time here.')
    hints = [f'vs. {e(c)}: {", ".join(e(h["route"]) for h in hs)}' for c, hs in s["hints"].items() if hs]
    src = (f'Coverage habits from {s["cov_season"]} charting (this season\'s isn\'t public); blitz rate from '
           f'{s["blitz_season"]} weeks 1–{s["blitz_weeks"]}.' if s["defense"] else
           "Pick an opponent to see that defense's habits.")
    return (f'<div class="pc-card pc-anim"><div class="pc-eyebrow"><span class="dot"></span>Scouting the defense</div>'
            f'<div class="pc-sub" style="margin-top:4px">{who} in this spot is likely to play</div>'
            f'<div class="pc-cvs">{"".join(rows)}</div><div class="pc-cv-key">{key}</div>'
            f'<div class="pc-stats two">{stats}</div>'
            + ('<div class="pc-sub" style="margin-top:12px"><b style="color:var(--pc-text)">What has held up vs. these looks</b><br>'
               + "<br>".join(notes) + "</div>" if notes else "")
            + ('<div class="pc-sub" style="margin-top:10px"><b style="color:var(--pc-text)">Routes that have beaten '
               'these coverages</b> (the route thrown to, so a lean): ' + " · ".join(hints) + "</div>" if hints else "")
            + f'<div class="pc-note" style="margin-top:10px">{src} Scouting is shown next to the call, not baked into '
            f'it: valuing each pass against these coverages didn\'t hold up on 2025 games.</div></div>')


@st.cache_data(max_entries=256)
def routes_for(concept, **kw):
    return route_sheet(concept=concept, **kw)


def coach_label(offense):
    """Whose habits the baseline is: 'KC (Andy Reid)', or 'coaches' (league) with no team picked."""
    from playbook import TEAM
    if offense and offense in TEAM["coach"]:
        return f"{offense} ({TEAM['coach'][offense]})"
    return "coaches"


def routes_html(rs, concept, by_win=False, if_pass=False):
    """Route card: the route mix for this pass (bars) vs how often coaches target each route
    (ticks), and which to lean toward or away from."""
    r = rs[rs.realistic].sort_values("mix", ascending=False)
    unit = " win pts" if by_win else " pts"
    rows = []
    for x in r.itertuples():
        tone = "up" if x.mix > x.share * 1.08 else "down" if x.mix < x.share / 1.08 else ""
        if getattr(x, "primary", False):
            tone += " pick"
        arrow = {"up": "▲", "down": "▼"}.get(tone, "")
        rows.append(f'<div class="pc-rt {tone}"><div class="n">{e(x.route)} <span>{arrow}</span></div>'
                    f'<div class="b"><i style="width:{x.mix / r.mix.max() * 100:.1f}%"></i>'
                    f'<b style="left:{min(x.share / r.mix.max(), 1) * 100:.1f}%"></b></div>'
                    f'<div class="v">{x.mix:.0%}</div><div class="d">{x.vs_avg:+.2f}{unit}</div></div>')
    prim = rs[rs.primary].route.iloc[0] if "primary" in rs and rs.primary.any() else None
    ok = r.sort_values("vs_avg", ascending=False)
    away = ok.iloc[-1] if len(ok) and ok.vs_avg.iloc[-1] < 0 else None
    head = (f"Primary route: <b>{e(prim)}</b>" if prim else "No route stands out")
    if away is not None and away.route != prim:
        head += f". Lean away from <b>{e(away.route)}</b>"
    return (f'<div class="pc-card pc-anim"><div class="pc-eyebrow"><span class="dot"></span>{"If you pass: routes" if if_pass else "Routes"} for the {e(concept.lower())}</div>'
            f'<div class="pc-sub" style="margin-top:4px">{head}.</div>'
            f'<div class="pc-rts">{"".join(rows)}</div>'
            f'<div class="pc-sub" style="margin-top:12px;font-size:12px">Bars: how often to target each route here. Dark ticks: how '
            f'often this offense\'s QBs do (league if no team is picked). Right: what a target on it is worth vs an average target. Built from the route '
            f'the QB threw to (the only route charted), so it says what to feature, not the full concept.</div></div>')


@st.cache_data(max_entries=256)
def sheet_for(**kw):
    return call_sheet(**kw)


@st.cache_data(max_entries=256)
def fourth_for(**kw):
    return fourth_down(**kw)


@st.cache_data(max_entries=256)
def kills_for(**kw):
    return kill_pairs(**kw)


@st.cache_data(max_entries=256)
def run_pass_for(**kw):
    return recommend(**kw)


# ---- Pieces ---------------------------------------------------------------------------
e = lambda s: html.escape(str(s))


def spot_text(yardline_100):
    own = 100 - yardline_100
    return "midfield" if own == 50 else (f"own {own}" if own < 50 else f"opp {yardline_100}")


def dd_text(down, togo, yardline_100):
    goal = "Goal" if togo >= yardline_100 and yardline_100 <= 10 else togo
    return f"{ {1: '1st', 2: '2nd', 3: '3rd', 4: '4th'}[down] }{ES}&{ES}{goal}"


def scorebug_html(off, deff, down, togo, yardline_100, qtr, clock, score_diff, tos=3, opp_tos=3, scores=None):
    def team(abbr, pts, n, poss):
        bars = "".join(f'<i class="{"" if i < n else "used"}"></i>' for i in range(3))
        p = f'<span class="pts">{pts}</span>' if pts is not None else ""
        dot = '<span class="poss" title="Has the ball"></span>' if poss else ""
        return f'<div class="team"><div class="abbr">{dot}{e(abbr)}{p}</div><div class="tos" title="{n} timeouts">{bars}</div></div>'
    s = scores or {}
    lead = "Tied" if score_diff == 0 else (f"Up {score_diff}" if score_diff > 0 else f"Down {-score_diff}")
    return (f'<div class="pc-bug" role="group" aria-label="Game situation">'
            f'{team(off or "OFF", s.get(off), tos, True)}{team(deff or "DEF", s.get(deff), opp_tos, False)}'
            f'<div><div class="k">Quarter</div><div class="v">{"OT" if qtr >= 5 else f"Q{qtr}"} {e(clock)}</div></div>'
            f'<div class="dd"><div class="k">Down</div><div class="v">{dd_text(down, togo, yardline_100)}</div></div>'
            f'<div><div class="k">Ball on</div><div class="v">{spot_text(yardline_100)}</div></div>'
            f'<div><div class="k">Score</div><div class="v">{lead}</div></div></div>')


def field_html(yardline_100, togo, off=None, deff=None):
    """Field strip: offense drives left -> right toward the opponent's end zone."""
    W, H, pad = 1000, 104, 64
    x = lambda y: pad + (W - 2 * pad) * y / 100
    los = 100 - yardline_100
    first = min(los + togo, 100)
    stripes = "".join(f'<rect x="{x(y)}" y="0" width="{x(10) - x(0)}" height="{H}" fill="{C["turf2"]}"/>'
                      for y in range(0, 100, 20))
    marks = "".join(
        f'<line x1="{x(y)}" y1="0" x2="{x(y)}" y2="{H}" stroke="#fff" stroke-opacity=".16"/>'
        + (f'<text x="{x(y)}" y="{H - 12}" font-size="17" font-weight="600" text-anchor="middle" fill="#fff" '
           f'fill-opacity=".5">{y if y <= 50 else 100 - y}</text>' if y % 10 == 0 and 0 < y < 100 else "")
        for y in range(0, 101, 10))
    hashes = "".join(f'<line x1="{x(y)}" y1="{H*.36}" x2="{x(y)}" y2="{H*.36+5}" stroke="#fff" stroke-opacity=".22"/>'
                     f'<line x1="{x(y)}" y1="{H*.64-5}" x2="{x(y)}" y2="{H*.64}" stroke="#fff" stroke-opacity=".22"/>'
                     for y in range(1, 100) if y % 5)
    ez = lambda x0, label, fill, op: (
        f'<rect x="{x0}" y="0" width="{pad}" height="{H}" fill="{fill}" fill-opacity="{op}"/>'
        f'<text x="{x0 + pad / 2}" y="{H / 2}" font-size="15" font-weight="700" text-anchor="middle" '
        f'dominant-baseline="middle" fill="#fff" fill-opacity=".8" transform="rotate(-90 {x0 + pad / 2} {H / 2})">'
        f'{e(label)}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Inter, system-ui, sans-serif">
      <rect width="{W}" height="{H}" fill="{C['turf']}"/>{stripes}{hashes}{marks}
      {ez(0, off or 'OWN', '#2b3440', 1)}{ez(W - pad, (deff or 'TD') if deff else 'TD', C['blue'], .45)}
      <rect x="{x(los)}" y="0" width="{max(x(first) - x(los), 2)}" height="{H}" fill="#ffd60a" fill-opacity=".12"/>
      <line x1="{x(first)}" y1="0" x2="{x(first)}" y2="{H}" stroke="#ffd60a" stroke-width="3"/>
      <line x1="{x(los)}" y1="0" x2="{x(los)}" y2="{H}" stroke="#8fc2ff" stroke-width="3"/>
      <ellipse cx="{x(los) - 9}" cy="{H / 2}" rx="8" ry="5" fill="#a5672f" stroke="#fff" stroke-opacity=".7" stroke-width="1"/>
    </svg>"""
    b64 = base64.b64encode(svg.encode()).decode()
    alt_txt = f"Field: ball on the {spot_text(yardline_100)}, first down at the {spot_text(100 - first)}"
    return f'<img class="pc-field" src="data:image/svg+xml;base64,{b64}" alt="{e(alt_txt)}">'


def stat(k, v, s=""):
    return f'<div class="pc-stat"><div class="k">{e(k)}</div><div class="v">{e(v)}</div>' + \
           (f'<div class="s">{e(s)}</div>' if s else "") + "</div>"


def hero_html(sheet, kw, rp, eyebrow="Top call"):
    """The top call, why it's on top, and four supporting numbers."""
    by_win = sheet.attrs["rank_by"] == "win"
    fmt = (lambda v: f"{v:+.2f}% win chance") if by_win else (lambda v: f"{v:+.2f} pts")
    real = sheet[sheet.realistic]
    top = real.iloc[0]
    plan = sheet.attrs.get("clock")
    if plan and plan["mode"] == "kick_now":
        stats = (stat("Distance", f"{plan['fg_distance']} yds", "field goal") + stat("Make chance", f"{plan['fg_make']:.0%}", "this kicker's range and conditions")
                 + stat("Clock", kw.get("clock", ""), "left") + stat("Win chance now", f"{sheet.attrs['wp']:.1%}", "before the snap"))
        return (f'<div class="pc-card pc-black pc-anim"><div class="pc-eyebrow"><span class="dot"></span>{e(eyebrow)}</div>'
                f'<div class="pc-call">Field goal</div><div class="pc-sub">{e(plan["reason"])}</div>'
                f'<div class="pc-stats two">{stats}</div></div>')
    if plan and plan["mode"] == "kneel":
        from clock import seconds
        s, to = seconds(kw.get("clock", "15:00")), kw.get("opp_timeouts", 3)
        n = plan.get("kneels")
        stats = (stat("Kneels needed", str(n) if n else "1–3", "to run out the clock" if n else "unless they burn timeouts") + stat("Clock", f"{s // 60}:{s % 60:02d}", "left")
                 + stat("Their timeouts", str(to), "each one stops the clock once")
                 + stat("Win chance now", f"{sheet.attrs['wp']:.1%}", "before the snap"))
        return (f'<div class="pc-card pc-black pc-anim"><div class="pc-eyebrow"><span class="dot"></span>{e(eyebrow)}</div>'
                f'<div class="pc-call">Kneel down</div><div class="pc-sub">{e(plan["reason"])}</div>'
                f'<div class="pc-stats two">{stats}</div></div>')
    route = top.get("route") if isinstance(top.get("route"), str) else ""
    if plan and plan["mode"] in ("hail", "kneel", "kick_now"):
        route = ""
    depth = ("" if route else f' <span class="depth">look {e(top.throw)}</span>' if isinstance(top.get("throw"), str) else "")
    routes = top.get("routes") if isinstance(top.get("routes"), str) else ""
    route_line = (f'<div class="pc-route"><span class="k">Primary route</span><span class="r">{e(route)}</span>'
                  + (f'<span class="w">with {e(routes.replace(", ", " and "))} in the mix</span>' if routes else "")
                  + "</div>" if route else "")
    who = coach_label(kw.get("offense"))
    sub = [f"Call it {top.mix:.0%} of the time here ({who}: {top.called_here:.0%})",
           f"worth {fmt(top.score)} per play" + (" (late game, so judged by win chance)" if by_win else "")]
    if kw.get("referee"):
        avg = sheet_for(**{**kw, "referee": None}).set_index("play").flag
        sub.append(f"draws a defensive flag {top.flag:.1%} with this crew ({avg[top.play]:.1%} average)")
    else:
        sub.append(f"draws a defensive flag {top.flag:.1%} of the time")
    notes = []
    if plan:
        sub[0] = f"{plan['title']} ({who} call{'s' if kw.get('offense') else ''} {top.play} {top.called_here:.0%} of the time here)"
        notes.append(plan["reason"])
    if sheet.attrs["decided"]:
        notes.append("This game is mostly decided, so no call moves the win chance much.")
    if top.similar < 150:
        notes.append(f"Only {top.similar} similar past plays back this up. Treat it as a lean, not a rule.")
    runs = real[real.play.isin(["QB sneak", "Inside run", "Outside run"])]
    passes = real[real.play.isin(["Dropback pass", "Play-action pass", "Screen"])]
    val = lambda d: (f"{d.iloc[0].mix:.0%}", f"{d.iloc[0].play}") if len(d) else ("Rare", "teams don't run here")
    rv, rs = val(runs)
    pv, ps = val(passes)
    run, crun = sheet.attrs["run_share"], sheet.attrs["coaches_run_share"]
    stats = (stat("Top run, share of calls", rv, rs) + stat("Top pass, share of calls", pv, ps)
             + stat("Run / pass mix", f"{run:.0%} / {1 - run:.0%}", f"{who}: {crun:.0%} / {1 - crun:.0%}")
             + stat("Win chance now", f"{sheet.attrs['wp']:.1%}", "before the snap"))
    return (f'<div class="pc-card pc-black pc-anim"><div class="pc-eyebrow"><span class="dot"></span>{e(eyebrow)}</div>'
            f'<div class="pc-call">{e(top.play)}{depth}</div>{route_line}'
            f'<div class="pc-sub">{" · ".join(sub)}</div>'
            + "".join(f'<div class="pc-note">{e(n)}</div>' for n in notes)
            + f'<div class="pc-stats two">{stats}</div></div>')


def fourth_html(f4):
    win = f4["rank_by"] == "win"
    best = OPTION_NAMES[f4["best"]] + (f" ({f4['fg_distance']} yds)" if f4["best"] == "fg" else "")
    top_score = f4["options"][0]["score"]
    have = {o["option"]: o for o in f4["options"]}
    cards = []
    for opt in ("go", "punt", "fg"):
        o = have.get(opt)
        if o is None:
            ot = f4.get("ot_note")
            why = ("Ends the game: you're trailing in overtime" if ot and opt == "punt" else
                   "Doesn't tie it: you're down more than 3" if ot and opt == "fg" else
                   f"{f4['fg_distance']}-yard kick is out of range" if opt == "fg" else "Too close to punt")
            cards.append(f'<div class="pc-opt off"><div class="n">{OPTION_NAMES[opt]}</div>'
                         f'<div class="v">—</div><div class="d">{why}</div></div>')   # noqa: RUF001
            continue
        detail = (f"Converts {f4['go_convert']:.0%}" if opt == "go" else
                  f"{f4['fg_distance']} yds · makes {f4['fg_make']:.0%}" if opt == "fg" else "Opponent's ball deep")
        num = lambda x: f"{x:+.2f}".replace("-", "−")
        v = (f'{num(o["score"] - top_score)}%<span class="u">win chance</span>' if win
             else f'{num(o["score"])}<span class="u">pts</span>')
        if win and opt == f4["best"]:
            v = 'Best<span class="u">top option</span>'
        cls = "pc-opt best" if opt == f4["best"] else "pc-opt"
        tag = "<span>Recommended</span>" if opt == f4["best"] else ""
        cards.append(f'<div class="{cls}"><div class="n">{OPTION_NAMES[opt]}{tag}</div><div class="v">{v}</div>'
                     f'<div class="d">{detail} · {e(f4.get("offense") or "teams")} choose{"s" if f4.get("offense") else ""} it {o["teams"]:.0%}</div></div>')
    close = ' <span class="pc-tag">Close call</span>' if f4["close"] else ""
    basis = ("Compared by win probability, shown against the best option." if win else
             "Compared by expected points added.")
    if f4.get("ot_note"):
        basis = f4["ot_note"] + " " + basis
    return (f'<div class="pc-card pc-anim"><div class="pc-eyebrow"><span class="dot"></span>4th-down decision</div>'
            f'<div class="pc-call">{e(best)}{close}</div><div class="pc-sub">{basis}</div>'
            f'<div class="pc-opts-wrap"><div class="pc-opts">{"".join(cards)}</div></div></div>')


def kills_html(k, seen=None):
    unit = "% win" if k["rank_by"] == "win" else " pts"
    looks = k["looks"]
    top = max(looks.values()) if looks else 1
    rows = "".join(f'<div class="pc-cv"><div class="n">{e(l)} in the box</div><div class="v">{p:.0%}</div>'
                   f'<div class="b"><i style="width:{p / top * 100:.1f}%"></i></div></div>' for l, p in looks.items())
    out = (f'<div class="pc-sub" style="margin-top:2px">How many defenders they\'re likely to put in the box</div>'
           f'<div class="pc-cvs tight">{rows}</div>')
    for n, p in enumerate(k["pairs"], 1):
        now = (f'<div class="now">With {e(seen)} in the box: go with {e(p["by_look"][seen])}</div>'
               if seen and seen in p["by_look"] else "")
        out += (f'<div class="pc-kill"><div class="i">{n}</div>'
                f'<div><div class="l">Call</div><div class="p">{e(p["call"])}</div></div>{ARROW}'
                f'<div><div class="l">Kill to, if the box shows {e(" / ".join(p["kill_if"]))}</div>'
                f'<div class="p">{e(p["kill"])}</div></div>'
                f'<div class="val">{p["value"]:+.3f}{unit}<span>{p["gain"]:+.3f} vs one call · '
                f'{p["kill_chance"]:.0%} of snaps</span></div>{now}</div>')
    return out


def styled(chart, height):
    return (chart.properties(height=height)
            .configure(background="#ffffff", autosize={"type": "fit", "contains": "padding"}, padding={"left": 18, "right": 22, "top": 18, "bottom": 12}, font="-apple-system, BlinkMacSystemFont, Helvetica Neue, Inter, sans-serif")
            .configure_axis(labelColor=C["muted"], titleColor=C["muted"], gridColor=C["grid"],
                            domainColor=C["domain"], tickColor=C["domain"], labelFontSize=12,
                            titleFontSize=12, titleFontWeight=500, labelPadding=6)
            .configure_view(stroke=None)
            .configure_legend(labelColor=C["muted"], labelFontSize=12, symbolType="square", padding=0))


def chart_frame(sheet):
    by_win = sheet.attrs["rank_by"] == "win"
    return sheet.assign(
        group=sheet.realistic.map({True: "Teams call this here", False: "Rare here (model guessing)"}),
        label=sheet.apply(lambda r: f"{r.play}" + (f" ({r.throw})" if isinstance(r.get("throw"), str) else ""), axis=1),
        called=(sheet.called_here * 100).round(0),
        mix_pct=(sheet.mix * 100).round(1),
        flag_pct=(sheet.flag * 100).round(1),
        motion_txt=sheet.apply(lambda r: "either" if r.motion_gain < (0.1 if by_win else 0.02) else
                               f"{r.motion} ({r.motion_gain:+.2f})", axis=1),
    )


def ranked_chart(sheet):
    df = chart_frame(sheet)
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("mix_pct:Q", title="How often to call it here (%)", axis=alt.Axis(tickCount=5)),
        y=alt.Y("label:N", sort=df.label.tolist(), title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        color=alt.Color("group:N", title=None,
                        scale=alt.Scale(domain=["Teams call this here", "Rare here (model guessing)"],
                                        range=[C["blue"], C["gray"]]),
                        legend=alt.Legend(orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("play:N", title="Play type"),
                 alt.Tooltip("epa:Q", title="Expected points", format="+.2f"),
                 alt.Tooltip("win:Q", title="Win chance change (%)", format="+.2f"),
                 alt.Tooltip("mix_pct:Q", title="Model: call it (%)"),
                 alt.Tooltip("called:Q", title="Coaches call it (%)"),
                 alt.Tooltip("flag_pct:Q", title="Draws a defensive flag (%)"),
                 alt.Tooltip("similar:Q", title="Similar past plays"),
                 alt.Tooltip("motion_txt:N", title="Use motion?")],
    )
    coaches = alt.Chart(df).mark_tick(color=C["text"], thickness=2, size=22).encode(
        x="called:Q", y=alt.Y("label:N", sort=df.label.tolist()),
        tooltip=[alt.Tooltip("play:N", title="Play type"), alt.Tooltip("called:Q", title="Coaches call it (%)")])
    return styled(bars + coaches, 34 * len(df) + 30)


def details(sheet, referee=None, no_ref="Pick a referee crew in the sidebar to compare it with the league average."):
    """The three expanders under the call: table view, referee crew, how kill calls are scored."""
    from features import CREW_FLAGS
    with st.expander("Table view"):
        tbl = chart_frame(sheet)[["play", "epa", "win", "flag_pct", "called", "similar", "motion_txt", "throw"]]
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "play": "Play type",
            "epa": st.column_config.NumberColumn("Expected points", format="%+.2f"),
            "win": st.column_config.NumberColumn("Win chance (pts)", format="%+.2f"),
            "flag_pct": st.column_config.NumberColumn("Draws a flag", format="%.1f%%"),
            "called": st.column_config.NumberColumn("Teams call it", format="%.0f%%"),
            "similar": st.column_config.NumberColumn("Similar plays", format="%d"),
            "motion_txt": "Motion", "throw": "Throw"})

    with st.expander("Referee crew tendencies"):
        crew_cols = list(CREW_FLAGS)
        league = PLAYS[crew_cols].mean()
        if referee:
            r = PLAYS[PLAYS.official_name == referee].sort_values(["season", "week"])[crew_cols].dropna()
            crew = r.iloc[-1] if len(r) else league
            st.caption(f"{referee}'s crew, flags per game over its last 32 games (pulled toward league "
                       "average when the sample is small).")
        else:
            crew = league
            st.caption(no_ref)
        label = {"crew_def_hold": "Def. holding", "crew_off_hold": "Off. holding",
                 "crew_roughing": "Roughing", "crew_dpi": "Pass interference"}
        st.html('<div class="pc-stats" style="margin-top:4px;border-top:0;padding-top:0">' + "".join(
            stat(label[c], f"{crew[c]:.2f}", f"{crew[c] - league[c]:+.2f} vs avg")
            for c in ["crew_def_hold", "crew_off_hold", "crew_roughing", "crew_dpi"]) + "</div>")
        st.caption("Holding and roughing are consistent by crew; pass interference isn't (a crew's history "
                   "says almost nothing about its next game). Even a flag-happy crew only moves a pass "
                   "play's chance of drawing a flag from about 3.3% to 3.7%.")

    with st.expander("How kill calls are scored"):
        st.markdown("""
- Box-look chances come from a model of what defenses show in this situation (2022–25 data).
- How runs and passes do against each box count comes from the run and pass models. On 2024–25 games
  they never saw, their pass-vs-run edge by box matched reality: +0.07 vs +0.08 actual with 5 or fewer,
  +0.11 vs +0.10 with 6, +0.15 vs +0.15 with 7, +0.22 vs +0.18 with 8+.
- Box effects for individual play types did **not** hold up from 2024 to 2025, so a kill is always a
  run/pass pair.
- Play-action partly works *because* teams run, which the model can't see. Use the "if you want a run"
  line when you need to run.
""")
