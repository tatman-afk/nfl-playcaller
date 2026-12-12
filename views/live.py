"""Live page: follow a game (ESPN's live feed, or screen share as a backup) and get the call automatically."""

from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st

import espn
from capture import live_capture
from playbook import no_kill_reason
from scorebug import parse_best as parse_scorebug
from ui import (hero, details, referees, field_html, fourth_for, fourth_html, hero_html, kills_for, kills_html, ranked_chart, run_pass_for,
                routes_for, routes_html, scout_for, scout_html,
                scorebug_html, sheet_for, teams)

EXAMPLES = {
    "KC down 4, 4th & 2": "KC 17  BUF 21  4th & 2  BUF 38  Q4 3:00  ball: KC",
    "PHI 3rd & 7": "▶PHI 10 DAL 7 | 2nd Qtr 8:41 | 3rd & 7 at the PHI 28",
    "SF goal to go": "SF 24-20 SEA · 1st & Goal at the SEA 6 · 4th 1:12 · SF ball",
}

hero("The call, every snap.", "Pick a game. The play call updates on its own before each snap, straight from ESPN's live feed.")


def show_call(text, my_team, opp, score_fallback):
    """Parse scorebug text and render the situation plus the call."""
    if my_team != "Read it from the scorebug" and "ball" not in text.lower():
        text = "\n§\n".join(f"{t}  ball: {my_team}" for t in text.split("§"))
    g = parse_scorebug(text)
    if "down & distance" in g["missing"]:
        st.html('<div class="pc-card"><div class="pc-eyebrow">Waiting for the scorebug</div>'
                '<div class="pc-sub" style="margin-top:6px">Couldn\'t find the down and distance yet. Make sure the '
                'box covers the part that shows something like "3rd &amp; 7".</div></div>')
        return
    notes = []
    if "ball spot" in g["missing"]:
        # Many scorebugs don't show the spot, so ask for it right above the call
        st.html('<div class="pc-eyebrow" style="margin-bottom:2px">Yard line</div>'
                '<div class="pc-sub" style="margin:0 0 6px">This scorebug doesn\'t show where the ball is. '
                'Set it here and update it each play.</div>')
        a, b = st.columns([1, 1])
        side = a.segmented_control("Side of the field", ["Own", "Opp"], default="Opp", key="live_side",
                                   label_visibility="collapsed") or "Opp"
        yd = b.number_input("Yard line", 1, 50, 10 if g.get("goal_to_go") else 35, key="live_yd",
                            label_visibility="collapsed")
        g["yardline_100"] = 50 if yd == 50 else (100 - yd if side == "Own" else yd)
        if g.get("goal_to_go"):   # "& goal": the distance is the yard line
            g["togo"] = g["yardline_100"]
    if "score" in g["missing"] and my_team != "Read it from the scorebug":
        # Logo scorebugs show no team letters, so use the teams and score from Settings
        g.update(offense=my_team, defense=opp if opp != "Not set" else None, score_diff=score_fallback)
        notes.append("score (using Settings)")
    notes += [m for m in g["missing"] if m not in ("ball spot", "score")
              or (m == "score" and my_team == "Read it from the scorebug")]
    render_call(g, f"Not read from the scorebug, so using defaults: {', '.join(notes)}." if notes else None)


def render_call(g, note=None, side=None):
    """Scorebug, field, 4th-down decision, best play and call + kill for one situation.
    The call-mix chart goes in `side` when there's a free column, else under the call."""
    lk = dict(down=g["down"], togo=int(min(g["togo"], g["yardline_100"])), yardline=int(g["yardline_100"]),
              score_diff=g.get("score_diff", 0), qtr=g.get("qtr", 1), clock=g.get("clock", "15:00"),
              offense=g.get("offense"), defense=g.get("defense"),
              timeouts=g.get("timeouts", 3), opp_timeouts=g.get("opp_timeouts", 3))
    ref = g.get("referee")
    if ref in referees():
        lk["referee"] = ref
    st.html(scorebug_html(lk["offense"], lk["defense"], lk["down"], lk["togo"], lk["yardline"], lk["qtr"],
                          lk["clock"], lk["score_diff"], lk["timeouts"], lk["opp_timeouts"], scores=g.get("scores")))
    st.markdown(field_html(lk["yardline"], lk["togo"], lk["offense"], lk["defense"]), unsafe_allow_html=True)
    if note:
        st.caption(note)
    st.html('<div style="height:10px"></div>')
    if lk["down"] == 4:
        st.html(fourth_html(fourth_for(rank_by="auto", **lk)))
        st.html('<div style="height:12px"></div>')
    sh = sheet_for(rank_by="auto", **lk)
    st.html(hero_html(sh, {**lk, "rank_by": "auto"}, run_pass_for(**lk),
                      "If you go for it, run this" if lk["down"] == 4 else "Best play"))
    _pass = sh[sh.realistic & sh.play.isin(["Dropback pass", "Play-action pass"])]
    _plan = sh.attrs.get("clock")
    if len(_pass) and not (_plan and _plan["mode"] in ("hail", "kneel", "kick_now")):
        _rk = {k: v for k, v in lk.items() if k != "rank_by"}
        st.html(routes_html(routes_for(_pass.iloc[0].play, rank_by="auto", **_rk), _pass.iloc[0].play,
                            by_win=sh.attrs.get("rank_by") == "win",
                            if_pass=sh.iloc[0].play != _pass.iloc[0].play))
    with side if side is not None else st.container():
        st.html('<div class="pc-section"' + (' style="margin-top:18px"' if side is not None else '') +
                '>The call mix</div><div class="pc-section-sub">Bars: how often the model would call each play '
                'here. Dark ticks: how often this offense calls it (its own habits this season). The call is the play this mix rates highest.</div>')
        st.altair_chart(ranked_chart(sh), width="stretch", theme=None)
        st.html(scout_html(scout_for(**lk)))
    kk = kills_for(rank_by="auto", **lk)
    st.html('<div class="pc-section">Call + kill</div>')
    st.html(kills_html(kk))
    if not kk["pairs"]:
        st.markdown(no_kill_reason(kk))
    crew = (f"{ref}'s referee crew (from ESPN)" if "referee" in lk else
            f"an average referee crew ({ref}'s crew has no recent history)" if ref else
            "an average referee crew (ESPN lists the crew once the game starts)")
    st.caption(f"Uses each team's current healthy starters and {crew}.")
    st.html('<div style="height:8px"></div>')
    details(sh, lk.get("referee"),
            f"No recent games on file for {ref}'s crew, so this is the league average." if ref else
            "ESPN lists the officials once the game kicks off. Until then this is the league average.")


@st.cache_data(ttl=60, show_spinner=False)
def _games():
    return espn.games()


@st.cache_data(ttl=600, show_spinner=False)
def _finished():
    return espn.finished()


@st.cache_data(ttl=4, show_spinner=False)
def _live(event_id):
    return espn.live(event_id), datetime.now(ZoneInfo("America/New_York")).strftime("%-I:%M:%S %p ET")


@st.cache_data(ttl=600, show_spinner=False)
def _ref(event_id):
    try:
        return espn.referee(event_id)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _replay(event_id):
    return espn.replay(event_id)


def _card(title, body):
    st.html(f'<div class="pc-card"><div class="pc-eyebrow">{title}</div>'
            f'<div class="pc-sub" style="margin-top:6px">{body}</div></div>')


def _play_note(text, label="Last play"):
    if text:
        st.html(f'<div class="pc-sub" style="margin-top:10px"><b style="color:var(--pc-text)">{label}:</b> '
                f'{__import__("html").escape(text)}</div>')


@st.fragment(run_every=5)
def espn_live(event_id):
    """Follows one live game; reruns every 5 s (ESPN is fetched at most every 4 s, shared by all viewers)."""
    try:
        g, at = _live(event_id)
        if not g.get("status"):
            g["referee"] = _ref(event_id)
    except Exception:
        _card("Can't reach ESPN", "The live feed didn't answer. It will retry on its own; if it keeps failing, "
                                  "switch to Screen share above.")
        return
    left, side, right = _call_grid()
    with left:
        st.html(f'<div class="pc-sub" style="margin-top:0"><span style="color:var(--pc-accent)">●</span> '
                f'Following ESPN · updated {at}</div>')
        _play_note(g.get("last_play"))
    with right:
        st.html('<div class="pc-section" style="margin-top:0">The call</div>')
        if g.get("status"):
            _card("Waiting for the next snap", g["status"])
            return
        render_call(g, side=side)


def espn_mode():
    try:
        live_games, done = _games(), _finished()
    except Exception:
        _card("Can't reach ESPN", "The live feed didn't answer. Try again in a minute, or use Screen share.")
        return
    mode = st.segmented_control("Watch", ["Live game", "Replay a finished game"], default="Live game",
                                key="espn_mode") or "Live game"
    if mode == "Live game":
        upcoming = [g for g in live_games if g["state"] != "post"]
        if not upcoming:
            _card("No games left this week", "Replay a finished game to see how it works.")
            return
        pick = st.selectbox("Game", upcoming, format_func=lambda g: g["label"], key="espn_game",
                            help="Live games are listed first.")
        espn_live(pick["id"])
        return
    pick = st.selectbox("Game", done, format_func=lambda g: g["label"], key="espn_done")
    try:
        snaps = _replay(pick["id"])
    except Exception:
        _card("Can't load that game", "ESPN didn't return its play-by-play. Try another game.")
        return
    if not snaps:
        _card("No plays found", "ESPN has no play-by-play for this game yet.")
        return
    left, side, right = _call_grid()
    with left:
        i = st.slider("Snap", 1, len(snaps), 1, key=f"snap_{pick['id']}",
                      help="Step through every snap. The call is made before the play happens.") - 1
        s = snaps[i]
        st.html(f'<div class="pc-sub"><b style="color:var(--pc-text)">{s["offense"]}: {s["text"]}</b></div>')
        _play_note(s.get("play"), "What actually happened")
    with right:
        st.html('<div class="pc-section" style="margin-top:0">The call</div>')
        render_call(s, side=side)


def _call_grid():
    """Two columns on wide screens. On phones the CSS flattens them: controls, then the call, then the mix."""
    with st.container(key="pc-callgrid"):
        left, right = st.columns([5, 6], gap="large")
    return left.container(key="pc-ctl"), left.container(key="pc-side"), right.container(key="pc-main")


@st.fragment
def live():
    left, right = st.columns([7, 6], gap="large")
    with left:
        st.html('<div class="pc-section" style="margin-top:0">Screen capture setup</div>'
                '<div class="pc-section-sub">For games ESPN doesn\'t carry, or if its feed is down.</div>')
        text = live_capture()
        with st.expander("Settings"):
            my_team = st.selectbox("Team with the ball", ["Read it from the scorebug"] + teams(),
                                   help="Most scorebugs mark possession with an icon the reader can't see. "
                                        "Pick your team so it always knows who's on offense.")
            opp = st.selectbox("Opponent", ["Not set"] + teams(),
                               help="For scorebugs that show team logos instead of letters.")
            score_fallback = st.number_input("Score if it can't be read (you − them)", -60, 60, 0,
                                             help="Used when the scorebug shows logos, so scores can't be "
                                                  "matched to teams.")
        with st.expander("No game on? Type a scorebug instead"):
            ex = st.pills("Examples", list(EXAMPLES), key="live_example")
            typed = st.text_input("Scorebug text", value=EXAMPLES.get(ex, ""), key=f"live_text_{ex}",
                                  placeholder="e.g. KC 17  BUF 21  4th & 2  BUF 38  Q4 3:00  ball: KC")
    with right:
        st.html('<div class="pc-section" style="margin-top:0">The call</div>')
        src = typed.strip() or (text or "").strip()
        if not src:
            st.html('<div class="pc-card"><div class="pc-eyebrow">No scorebug yet</div>'
                    '<div class="pc-sub" style="margin-top:6px">1. Share the window or tab showing the game.<br>'
                    '2. Drag a box around the scorebug.<br>3. Start auto-read. The call shows up here and updates '
                    'with every snap.</div></div>')
            return
        show_call(src, my_team, opp, score_fallback)


source = st.segmented_control("Source", ["ESPN live feed", "Screen share"], default="ESPN live feed",
                              key="live_source", label_visibility="collapsed") or "ESPN live feed"
if source == "ESPN live feed":
    espn_mode()
else:
    live()
