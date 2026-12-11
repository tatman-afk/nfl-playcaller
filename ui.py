"""Shared look and pieces for both dashboard pages."""
import base64
import html
import sys

import altair as alt
import streamlit as st

sys.path.insert(0, "src")
from playbook import OPTION_NAMES, call_sheet, fourth_down, kill_pairs  # noqa: E402
from matchup import scout  # noqa: E402
from recommend import PLAYS, recommend, situation_row  # noqa: E402


# ---- Tokens ---------------------------------------------------------------------------
# UI: neutrals + one accent (first-down gold). Data: validated reference palette, dark steps.
C = dict(
    accent="#f2b31d",
    blue="#338ced",      # series 1: realistic calls / model
    orange="#e76624",    # series 2: coaches
    red="#eb6263",       # diverging negative pole
    gray="#4a515b",      # rare calls (model guessing)
    muted="#9aa3ad", faint="#6b7480", text="#e7e9ec",
    grid="#232932", domain="#2e3540",
    turf="#173524", turf2="#1a3b28",
)
ES = " "   # keeps short pairs ("3rd & 7") from breaking across lines

def inject_css():
    st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --pc-surface: #151a21; --pc-surface-2: #1b2129; --pc-border: rgba(255,255,255,.07);
  --pc-border-strong: rgba(255,255,255,.12); --pc-muted: #9aa3ad; --pc-faint: #6b7480;
  --pc-accent: #f2b31d; --pc-blue: #338ced;
  --pc-ease: cubic-bezier(.2,.8,.2,1);
}
html, body, .stApp, [data-testid="stSidebar"], button, input, textarea, [data-baseweb] {
  font-family: Inter, system-ui, -apple-system, sans-serif !important;
}
.stApp { font-feature-settings: "cv11", "ss01"; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stMainBlockContainer"] { padding-top: 4.6rem; max-width: 1360px; }

/* The two modes, as tabs in the top bar */
header[data-testid="stHeader"] { background: rgba(13,16,21,.88); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--pc-border); }
[data-testid="stTopNavLinkContainer"] { margin-right: 4px; }
[data-testid="stTopNavLink"] { padding: 6px 14px !important; border-radius: 8px; background: transparent !important;
  transition: background-color 150ms ease-out, color 150ms ease-out; }
[data-testid="stTopNavLink"] p { font-size: 15px !important; font-weight: 600 !important; color: var(--pc-muted); }
[data-testid="stTopNavLink"]:hover { background: rgba(255,255,255,.05) !important; }
[data-testid="stTopNavLink"][aria-current="page"] { background: rgba(242,179,29,.12) !important; }
[data-testid="stTopNavLink"][aria-current="page"] p { color: var(--pc-accent); }
[data-testid="stMetricValue"], .pc-num { font-variant-numeric: tabular-nums; }

/* Reruns swap content in place instead of dimming the whole page */
[data-stale="true"], .stale-element { opacity: 1 !important; filter: none !important; transition: none !important; }

/* Sidebar: tinted, compact section labels */
[data-testid="stSidebar"] { background: #10141a; border-right: 1px solid var(--pc-border); }
[data-testid="stSidebar"] h3 { font-size: 13px; font-weight: 600; color: var(--pc-muted);
  letter-spacing: .01em; margin: .9rem 0 .1rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-color: var(--pc-border); }

/* Tabs */
[data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--pc-border); }
[data-baseweb="tab"] { padding: 0 0 .55rem; font-weight: 500; }
[data-baseweb="tab"] p { font-size: 15px; }
[data-testid="stExpander"] details { border-color: var(--pc-border); border-radius: 10px; }

/* Header */
.pc-top { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin-bottom: .9rem; }
.pc-title { font-size: 26px; font-weight: 750; letter-spacing: -0.025em; margin: 0; }
.pc-fresh { font-size: 13px; color: var(--pc-faint); }

/* Scorebug (signature) */
.pc-bug { display: flex; align-items: stretch; border-radius: 10px; overflow: hidden; background: var(--pc-surface);
  border: 1px solid var(--pc-border); box-shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 6px 18px rgba(0,0,0,.25);
  font-variant-numeric: tabular-nums; margin-bottom: .7rem; }
.pc-bug > div { padding: 10px 16px; display: flex; flex-direction: column; justify-content: center;
  border-right: 1px solid var(--pc-border); }
.pc-bug > div:last-child { border-right: 0; margin-left: auto; }
.pc-bug .team { min-width: 92px; }
.pc-bug .abbr { font-weight: 700; font-size: 17px; letter-spacing: .01em; display: flex; align-items: center; gap: 7px; }
.pc-bug .pts { font-weight: 700; font-size: 17px; margin-left: 10px; }
.pc-bug .poss { width: 7px; height: 7px; border-radius: 50%; background: var(--pc-accent); }
.pc-bug .tos { display: flex; gap: 3px; margin-top: 6px; }
.pc-bug .tos i { width: 14px; height: 3px; border-radius: 2px; background: #e7e9ec; }
.pc-bug .tos i.used { background: rgba(255,255,255,.14); }
.pc-bug .k { font-size: 11.5px; color: var(--pc-faint); margin-bottom: 2px; }
.pc-bug .v { font-size: 17px; font-weight: 600; }
.pc-bug .dd { background: rgba(242,179,29,.1); }
.pc-bug .dd .v { color: var(--pc-accent); font-weight: 700; }
.pc-field img, img.pc-field { width: 100%; display: block; border-radius: 10px; }

/* Cards */
.pc-card { background: var(--pc-surface); border: 1px solid var(--pc-border); border-radius: 12px;
  padding: 20px 22px; box-shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 8px 24px rgba(0,0,0,.22); }
.pc-eyebrow { font-size: 12.5px; color: var(--pc-muted); font-weight: 500; display: flex; align-items: center; gap: 8px; }
.pc-eyebrow .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--pc-accent); }
.pc-call { font-size: clamp(28px, 3vw, 38px); font-weight: 750; letter-spacing: -0.025em; line-height: 1.12;
  margin: 6px 0 6px; text-wrap: balance; }
.pc-call .depth { color: var(--pc-muted); font-weight: 600; font-size: .55em; letter-spacing: -0.01em; white-space: nowrap; }
.pc-sub { font-size: 14px; color: var(--pc-muted); line-height: 1.5; }
.pc-note { font-size: 13.5px; color: #d9b35a; margin-top: 10px; display: flex; gap: 8px; align-items: baseline; }
.pc-note::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #d9b35a; flex: none; transform: translateY(-1px); }
.pc-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: 18px;
  border-top: 1px solid var(--pc-border); padding-top: 14px; }
.pc-stat { padding-right: 12px; }
.pc-stat + .pc-stat { padding-left: 14px; border-left: 1px solid var(--pc-border); }
.pc-stat .k { font-size: 12px; color: var(--pc-faint); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pc-stat .v { font-size: 20px; font-weight: 650; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; margin-top: 2px; }
.pc-stats.two { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 14px; }
.pc-stats.two .pc-stat:nth-child(3) { border-left: 0; padding-left: 0; }
.pc-stat .s { font-size: 12.5px; color: var(--pc-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pc-section { font-size: 17px; font-weight: 650; letter-spacing: -0.01em; margin: 26px 0 4px; }
.pc-section-sub { font-size: 13.5px; color: var(--pc-muted); margin-bottom: 12px; line-height: 1.5; }

/* 4th-down options */
.pc-opts-wrap { container-type: inline-size; margin-top: 14px; }
.pc-opts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.pc-opt { border: 1px solid var(--pc-border); border-radius: 10px; padding: 12px 14px; background: var(--pc-surface-2);
  transition: border-color 150ms ease-out; }
.pc-opt:hover { border-color: var(--pc-border-strong); }
.pc-opt.best { border-color: rgba(242,179,29,.55); background: rgba(242,179,29,.06); }
.pc-opt.off { opacity: .55; }
.pc-opt .n { font-size: 13px; color: var(--pc-muted); font-weight: 500; display: flex; flex-wrap: wrap;
  justify-content: space-between; gap: 2px 8px; }
.pc-opt.best .n span { color: var(--pc-accent); }
.pc-opt { min-width: 0; }
.pc-opt .v { font-size: 22px; font-weight: 650; font-variant-numeric: tabular-nums; margin: 2px 0; line-height: 1.2;
  letter-spacing: -0.01em; overflow-wrap: anywhere; }
.pc-opt .v .u { font-size: 13px; font-weight: 500; color: var(--pc-muted); margin-left: 4px; letter-spacing: 0; }
.pc-opt .d { font-size: 12.5px; color: var(--pc-muted); line-height: 1.45; }
/* Not enough room for three across: stack as rows (name + details left, value right) */
@container (max-width: 560px) {
  .pc-opts { grid-template-columns: 1fr; gap: 8px; }
  .pc-opt { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 14px; align-items: center; }
  .pc-opt .n { grid-column: 1; justify-content: flex-start; }
  .pc-opt .d { grid-column: 1; }
  .pc-opt .v { grid-column: 2; grid-row: 1 / span 2; text-align: right; margin: 0; white-space: nowrap; }
  .pc-opt .v .u { display: block; margin-left: 0; }
}

/* Box looks + kills */
.pc-looks { display: flex; gap: 3px; height: 10px; margin: 8px 0 6px; }
.pc-looks i { display: block; border-radius: 3px; background: var(--pc-blue); min-width: 3px; }
.pc-looks-l { display: flex; gap: 3px; font-size: 12px; color: var(--pc-muted); font-variant-numeric: tabular-nums; }
.pc-looks-l span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.pc-kill { display: grid; grid-template-columns: 18px minmax(0,1fr) 16px minmax(0,1.2fr); align-items: center;
  gap: 6px 12px; padding: 12px 14px; border: 1px solid var(--pc-border); border-radius: 10px; margin-top: 8px;
  background: var(--pc-surface-2); transition: border-color 150ms ease-out; }
.pc-kill:hover { border-color: var(--pc-border-strong); }
.pc-kill .i { font-size: 12px; color: var(--pc-faint); font-variant-numeric: tabular-nums; }
.pc-kill .l { font-size: 11.5px; color: var(--pc-faint); }
.pc-kill .p { font-size: 15px; font-weight: 600; }
.pc-kill .val { grid-column: 2 / -1; display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: baseline;
  font-variant-numeric: tabular-nums; font-size: 14px; font-weight: 600; padding-top: 6px; border-top: 1px solid var(--pc-border); }
.pc-kill .val span { font-size: 12.5px; font-weight: 400; color: var(--pc-muted); }
.pc-kill .now { grid-column: 2 / -1; font-size: 13px; color: var(--pc-accent); }
.pc-kill .arr { color: var(--pc-faint); font-size: 16px; }

/* Live tab */
.pc-steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.pc-step { border: 1px solid var(--pc-border); border-radius: 10px; padding: 12px 14px; background: var(--pc-surface); }
.pc-step .h { display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 14px; }
.pc-step .b { font-size: 13px; color: var(--pc-muted); margin-top: 4px; line-height: 1.45; }
.pc-tag { font-size: 11.5px; font-weight: 500; padding: 2px 8px; border-radius: 6px; color: var(--pc-muted);
  border: 1px solid var(--pc-border-strong); white-space: nowrap; }
.pc-tag.ready { color: #7fd3a0; border-color: rgba(127,211,160,.35); }

/* One subtle entrance when a result changes; none for people who prefer less motion */
@keyframes pc-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
.pc-anim { animation: pc-in 220ms var(--pc-ease) both; }
@media (prefers-reduced-motion: reduce) { .pc-anim { animation: none; } .pc-opt, .pc-kill { transition: none; } }
@media (max-width: 900px) {
  .pc-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 12px; }
  .pc-stat:nth-child(3) { border-left: 0; padding-left: 0; }
  .pc-bug { flex-wrap: wrap; } .pc-bug > div:last-child { margin-left: 0; }
  .pc-steps { grid-template-columns: 1fr; }
}
</style>
""")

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


def scout_html(s):
    """Defense scouting card: likely coverages, safety look, blitz, and edges that held up."""
    if not s:
        return ""
    who = e(s["defense"]) if s["defense"] else "A league-average defense"
    cov = sorted(s["coverage"].items(), key=lambda kv: -kv[1])
    bar = "".join(f'<i style="flex:{p:.4f};opacity:{.95 - .11 * i:.2f}" title="{e(c)}: {p:.0%}"></i>'
                  for i, (c, p) in enumerate(cov))
    lab = "".join(f'<span style="flex:{max(p, .1):.4f}">{e(c)} · {p:.0%}</span>' for c, p in cov if p >= .06)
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
            f'<div class="pc-looks">{bar}</div><div class="pc-looks-l">{lab}</div>'
            f'<div class="pc-stats two">{stats}</div>'
            + ('<div class="pc-sub" style="margin-top:12px"><b style="color:var(--pc-text)">What has held up vs. these looks</b><br>'
               + "<br>".join(notes) + "</div>" if notes else "")
            + ('<div class="pc-sub" style="margin-top:10px"><b style="color:var(--pc-text)">Routes that have beaten '
               'these coverages</b> (the route thrown to, so a lean): ' + " · ".join(hints) + "</div>" if hints else "")
            + f'<div class="pc-note" style="margin-top:10px">{src} Scouting is shown next to the call, not baked into '
            f'it: valuing each pass against these coverages didn\'t hold up on 2025 games.</div></div>')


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
            f'<div><div class="k">Quarter</div><div class="v">Q{qtr} {e(clock)}</div></div>'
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
      <rect x="{x(los)}" y="0" width="{max(x(first) - x(los), 2)}" height="{H}" fill="{C['accent']}" fill-opacity=".13"/>
      <line x1="{x(first)}" y1="0" x2="{x(first)}" y2="{H}" stroke="{C['accent']}" stroke-width="3"/>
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
    depth = f' <span class="depth">look {e(top.throw)}</span>' if isinstance(top.get("throw"), str) else ""
    sub = [f"Call it {top.mix:.0%} of the time here (coaches: {top.called_here:.0%})",
           f"worth {fmt(top.score)} per play" + (" (late game, so judged by win chance)" if by_win else "")]
    if kw.get("referee"):
        avg = sheet_for(**{**kw, "referee": None}).set_index("play").flag
        sub.append(f"draws a defensive flag {top.flag:.1%} with this crew ({avg[top.play]:.1%} average)")
    else:
        sub.append(f"draws a defensive flag {top.flag:.1%} of the time")
    notes = []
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
             + stat("Run / pass mix", f"{run:.0%} / {1 - run:.0%}", f"coaches: {crun:.0%} / {1 - crun:.0%}")
             + stat("Win chance now", f"{sheet.attrs['wp']:.1%}", "before the snap"))
    return (f'<div class="pc-card pc-anim"><div class="pc-eyebrow"><span class="dot"></span>{e(eyebrow)}</div>'
            f'<div class="pc-call">{e(top.play)}{depth}</div>'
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
            why = (f"{f4['fg_distance']}-yard kick is out of range" if opt == "fg" else "Too close to punt")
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
                     f'<div class="d">{detail} · teams choose it {o["teams"]:.0%}</div></div>')
    close = ' <span class="pc-tag">Close call</span>' if f4["close"] else ""
    basis = ("Compared by win probability, shown against the best option." if win else
             "Compared by expected points added.")
    return (f'<div class="pc-card pc-anim"><div class="pc-eyebrow"><span class="dot"></span>4th-down decision</div>'
            f'<div class="pc-call">{e(best)}{close}</div><div class="pc-sub">{basis}</div>'
            f'<div class="pc-opts-wrap"><div class="pc-opts">{"".join(cards)}</div></div></div>')


def kills_html(k, seen=None):
    unit = "% win" if k["rank_by"] == "win" else " pts"
    looks = k["looks"]
    shades = {"5 or fewer": .35, "6": .55, "7": .75, "8+": .95}
    bar = "".join(f'<i style="flex:{p:.4f};opacity:{shades.get(l, .6)}" title="{e(l)} in the box: {p:.0%}"></i>'
                  for l, p in looks.items())
    lab = "".join(f'<span style="flex:{max(p, .08):.4f}">{e(l)} · {p:.0%}</span>' for l, p in looks.items())
    out = (f'<div class="pc-sub" style="margin-top:2px">Likely box looks (defenders in the box)</div>'
           f'<div class="pc-looks">{bar}</div><div class="pc-looks-l">{lab}</div>')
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
            .configure(background="transparent", font="Inter")
            .configure_axis(labelColor=C["muted"], titleColor=C["muted"], gridColor=C["grid"],
                            domainColor=C["domain"], tickColor=C["domain"], labelFontSize=12,
                            titleFontSize=12, titleFontWeight=500, labelPadding=6)
            .configure_view(stroke=None)
            .configure_legend(labelColor="#c9ced4", labelFontSize=12, symbolType="square", padding=0))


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


