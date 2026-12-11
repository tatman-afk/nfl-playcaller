"""Live page: share the game on screen, box the scorebug, and get the call automatically."""
import streamlit as st

from capture import live_capture
from playbook import no_kill_reason
from scorebug import parse_best as parse_scorebug
from ui import (field_html, fourth_for, fourth_html, hero_html, kills_for, kills_html, run_pass_for,
                scorebug_html, sheet_for, teams)

EXAMPLES = {
    "KC down 4, 4th & 2": "KC 17  BUF 21  4th & 2  BUF 38  Q4 3:00  ball: KC",
    "PHI 3rd & 7": "▶PHI 10 DAL 7 | 2nd Qtr 8:41 | 3rd & 7 at the PHI 28",
    "SF goal to go": "SF 24-20 SEA · 1st & Goal at the SEA 6 · 4th 1:12 · SF ball",
}

st.html('<div class="pc-section" style="margin-top:4px;font-size:20px">Live</div>'
        '<div class="pc-section-sub">Share the game on your screen, box the scorebug once, and the call updates '
        'on its own every snap. Everything is read in your browser; only the scorebug text reaches the model.</div>')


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
    lk = dict(down=g["down"], togo=int(min(g["togo"], g["yardline_100"])), yardline=int(g["yardline_100"]),
              score_diff=g.get("score_diff", 0), qtr=g.get("qtr", 1), clock=g.get("clock", "15:00"),
              offense=g.get("offense"), defense=g.get("defense"))
    st.html(scorebug_html(lk["offense"], lk["defense"], lk["down"], lk["togo"], lk["yardline"], lk["qtr"],
                          lk["clock"], lk["score_diff"], scores=g.get("scores")))
    st.markdown(field_html(lk["yardline"], lk["togo"], lk["offense"], lk["defense"]), unsafe_allow_html=True)
    if notes:
        st.caption(f"Not read from the scorebug, so using defaults: {', '.join(notes)}.")
    st.html('<div style="height:10px"></div>')
    if lk["down"] == 4:
        st.html(fourth_html(fourth_for(rank_by="auto", **lk)))
        st.html('<div style="height:12px"></div>')
    sh = sheet_for(rank_by="auto", **lk)
    st.html(hero_html(sh, {**lk, "rank_by": "auto"}, run_pass_for(**lk),
                      "If you go for it, run this" if lk["down"] == 4 else "Best play"))
    kk = kills_for(rank_by="auto", **lk)
    st.html('<div class="pc-section">Call + kill</div>')
    st.html(kills_html(kk))
    if not kk["pairs"]:
        st.markdown(no_kill_reason(kk))
    st.caption("Uses each team's current healthy starters and an average referee crew.")


@st.fragment
def live():
    left, right = st.columns([7, 6], gap="large")
    with left:
        st.html('<div class="pc-section" style="margin-top:0">Screen capture setup</div>')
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


live()
