"""Call sheet page: set the situation in the sidebar, get the ranked calls."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from playbook import no_kill_reason, run_kill_text
from recommend import RATINGS as RATINGS_NOW
from recommend import DATA_INFO, default_lineup, roster
from ui import (hero, details, C, field_html, fourth_for, fourth_html, hero_html, kills_for, kills_html,
                ranked_chart, referees, run_pass_for, coach_label, routes_for, routes_html, scorebug_html, scout_for, scout_html, sheet_for, stat, styled,
                teams)

# ---- Sidebar: the situation ------------------------------------------------------------
with st.sidebar:
    st.markdown("### Situation")
    down = st.segmented_control("Down", [1, 2, 3, 4], default=3,
                                format_func=lambda d: {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}[d]) or 1
    own_side = st.slider("Ball on (yards from your goal line)", 1, 99, 45)
    yardline_100 = 100 - own_side
    c1, c2 = st.columns(2)
    togo = c1.number_input("Yards to go", 1, 30, 10)
    togo = min(togo, yardline_100)  # can't need more yards than the end zone is away
    score = c2.number_input("Score (you − them)", -40, 40, 0)
    c1, c2 = st.columns(2)
    qtr = c1.selectbox("Quarter", [1, 2, 3, 4, 5], index=0, format_func=lambda q: "OT" if q == 5 else f"Q{q}")
    clock = c2.text_input("Clock", "10:00" if qtr == 5 else "15:00",
                          help="Overtime is 10 minutes in the regular season.")
    c1, c2 = st.columns(2)
    to_opts = [2, 1, 0] if qtr == 5 else [3, 2, 1, 0]   # 2 timeouts each in overtime
    timeouts = c1.selectbox("Your timeouts", to_opts)
    opp_timeouts = c2.selectbox("Their timeouts", to_opts)
    rank_choice = st.segmented_control(
        "Rank calls by", ["Auto", "Points", "Win chance"], default="Auto",
        help="Auto ranks by expected points through the 3rd quarter and by win probability "
             "in the 4th, when the clock and score matter more than points.") or "Auto"

    st.markdown("### Matchup")
    team_opts = ["League average"] + teams()
    offense = st.selectbox("Your offense", team_opts)
    if offense != "League average":
        st.caption(f"Uses {offense}'s play-calling habits under {coach_label(offense).split('(')[-1].rstrip(')')}, "
                   "weighted to this season's games.")
    defense = st.selectbox("Opponent defense", team_opts)
    referee = st.selectbox("Referee crew", ["Average crew"] + referees(),
                           help="Crews differ in how often they call holding and roughing the passer. "
                                "Pass interference was not consistent by crew in our tests.")

    off_team = None if offense == "League average" else offense
    lineup = default_lineup(off_team)
    tags = dict(zip(RATINGS_NOW.name, RATINGS_NOW.injury))
    tag = lambda n: f"{n} ({tags[n]})" if tags.get(n) else n
    with st.expander("Players on the field", expanded=off_team is not None):
        st.caption(f"{DATA_INFO['season']} rosters, week {DATA_INFO['roster_week']} · depth chart "
                   f"{DATA_INFO['depth_chart']}. Defaults are this week's healthy starters.")

        def pick(label, role, default, k):
            names = roster(off_team, role).name.tolist()
            opts = ["League average"] + names
            idx = opts.index(default) if default in opts else 0
            return st.selectbox(label, opts, index=idx, key=f"{k}_{offense}", format_func=tag)
        qb_name = pick("Quarterback", "qb", lineup["qb"], "qb")
        rb_name = pick("Running back", "rb", lineup["rb"], "rb")
        rec_opts = roster(off_team, "rec").name.tolist()
        receivers = st.multiselect("Receivers (up to 3)", rec_opts,
                                   default=[r for r in lineup["receivers"] if r in rec_opts],
                                   max_selections=3, key=f"rec_{offense}", format_func=tag)
        ol_n = st.slider("Starting offensive linemen in", 0, 5, 4,
                         help="Linemen who usually play 60%+ of snaps. A typical play has 4 of 5.")
        def_n = st.slider("Opponent's every-down defenders in", 0, 11, 4,
                          help="Defenders who usually play 60%+ of snaps. Defenses rotate a lot; 4 is typical.")

    with st.expander("Pre-snap look and weather"):
        personnel = st.selectbox("Your personnel (RB+TE)", ["11", "12", "21", "13", "22", "10", "01", "02"],
                                 help="11 = 1 RB, 1 TE, 3 WR. 12 = 1 RB, 2 TE. 22 = 2 RB, 2 TE.")
        know_box = st.toggle("I can see the box count")
        box = st.slider("Defenders in the box", 4, 9, 7) if know_box else None
        dome = st.toggle("Dome / closed roof")
        wind = 0 if dome else st.slider("Wind (mph)", 0, 30, 0, help="Mostly affects field goal range.")

try:
    m, s = map(int, clock.split(":"))
    assert 0 <= m <= 15 and 0 <= s < 60
except Exception:
    st.sidebar.error("Clock should look like 8:45")
    st.stop()

kw = dict(down=down, togo=int(togo), yardline=int(yardline_100), score_diff=int(score), qtr=qtr,
          clock=clock, offense=off_team, defense=None if defense == "League average" else defense,
          referee=None if referee == "Average crew" else referee, personnel=personnel, box=box,
          timeouts=timeouts, opp_timeouts=opp_timeouts,
          qb=None if qb_name == "League average" else qb_name,
          rb=None if rb_name == "League average" else rb_name,
          receivers=receivers, ol_starters=ol_n / 5, def_starters=def_n / 11, wind=wind, dome=dome)
RANK_BY = {"Auto": "auto", "Points": "points", "Win chance": "win"}[rank_choice]

# ---- Header: scorebug + field ------------------------------------------------------------
hero("Test any situation.", "Set the down, distance, score and clock in the side panel (tap » on a phone). See the call, and why.")
tab_call, tab_proof, tab_how = st.tabs(["Play call", "Does it work?", "How it works"])

# ---- Tab 1: call sheet ----------------------------------------------------------------
with tab_call:
    st.html(scorebug_html(off_team, kw["defense"], down, int(togo), yardline_100, qtr, clock, int(score),
                          timeouts, opp_timeouts))
    st.markdown(field_html(yardline_100, int(togo), off_team, kw["defense"]), unsafe_allow_html=True)
    st.html('<div style="height:16px"></div>')
    sheet = sheet_for(rank_by=RANK_BY, **kw)
    rp = run_pass_for(**kw)  # only used for the league pass rate
    k = kills_for(rank_by=RANK_BY, **kw)
    seen = None
    if kw["box"] is not None:
        seen = "5 or fewer" if kw["box"] <= 5 else "8+" if kw["box"] >= 8 else str(int(kw["box"]))

    if down == 4:
        st.html(fourth_html(fourth_for(rank_by=RANK_BY, **kw)))
        st.html('<div style="height:16px"></div>')
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.html(hero_html(sheet, {**kw, "rank_by": RANK_BY}, rp,
                          "If you go for it, run this" if down == 4 else "Top call"))
        _pass = sheet[sheet.realistic & sheet.play.isin(["Dropback pass", "Play-action pass"])]
        _plan = sheet.attrs.get("clock")
        if len(_pass) and not (_plan and _plan["mode"] in ("hail", "kneel", "kick_now")):
            _rk = {k: v for k, v in kw.items() if k != "rank_by"}
            st.html(routes_html(routes_for(_pass.iloc[0].play, rank_by=RANK_BY, **_rk), _pass.iloc[0].play,
                                by_win=sheet.attrs.get("rank_by") == "win",
                                if_pass=sheet.iloc[0].play != _pass.iloc[0].play))

        st.html('<div class="pc-section">Call + kill' + (" (if you go for it)" if down == 4 else "") + '</div>'
                '<div class="pc-section-sub">Two plays called in the huddle. The QB reads the box at the line '
                'and checks ("kill") to the second play when the look favors it.</div>')
        st.html(kills_html(k, seen))
        if not k["pairs"]:
            st.markdown(no_kill_reason(k))
        t = run_kill_text(k["run_kill"], "% win" if k["rank_by"] == "win" else " pts")
        if t:
            st.markdown(t.replace("If you want a run:", "**If you want a run:**"))

    with right:
        st.html('<div class="pc-section" style="margin-top:0">The call mix</div>'
                '<div class="pc-section-sub">Bars: how often the model would call each play here. Dark ticks: how '
                'often this offense calls it (league average if no team is picked). It starts from that mix and leans toward what works; the call is the '
                'play this mix rates highest. Gray plays are rare here. Hover for details.</div>')
        st.altair_chart(ranked_chart(sheet), width="stretch", theme=None)
        st.html(scout_html(scout_for(**kw)))
        st.html('<div style="height:8px"></div>')

        details(sheet, kw["referee"])

# ---- Tab 3: proof ---------------------------------------------------------------------
with tab_proof:
    rc = json.load(open("report_concepts.json"))
    rrp = json.load(open("report.json"))
    bt = rc["backtest_2025"]
    st.html('<div class="pc-section" style="margin-top:6px">Tested on the 2025 season, which the model never saw</div>'
            '<div class="pc-stats" style="border-top:0;padding-top:0;margin-top:8px">'
            + stat("Coach called the model's top pick", f"{bt['epa_when_called_model_top_pick']:+.3f}", "EPA per play")
            + stat("Coach called something else", f"{bt['epa_otherwise']:+.3f}", "EPA per play")
            + stat("Run/pass model followed", f"{rrp['backtest']['epa_when_followed']:+.3f}", "2024–25, EPA per play")
            + stat("Always pass", f"{rrp['backtest']['epa_all_passes']:+.3f}", "same plays, for comparison")
            + "</div>")

    b = pd.DataFrame(rc["edge_buckets"])
    b["actual_minus_expected"] = b.actual_minus_expected.astype(float)
    b["plays"] = b.plays.astype(int)
    b["sign"] = b.actual_minus_expected.map(lambda v: "Better than expected" if v >= 0 else "Worse than expected")
    sign_scale = alt.Scale(domain=["Better than expected", "Worse than expected"], range=[C["blue"], C["red"]])
    zero_h = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=C["faint"]).encode(y="y:Q")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.html('<div class="pc-section">Calls grouped by how much the model liked them</div>'
                '<div class="pc-section-sub">How each 2025 call did compared with an average call in the same spot.</div>')
        proof = alt.Chart(b).mark_bar(cornerRadiusEnd=4, size=40).encode(
            x=alt.X("edge_bucket:N", sort=b.edge_bucket.tolist(), title="Model's view of the call",
                    axis=alt.Axis(labelAngle=0, ticks=False)),
            y=alt.Y("actual_minus_expected:Q", title="Actual EPA vs. expected", axis=alt.Axis(format="+.2f")),
            color=alt.Color("sign:N", title=None, scale=sign_scale, legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("edge_bucket:N", title="Model's view"),
                     alt.Tooltip("actual_minus_expected:Q", title="EPA vs expected", format="+.3f"),
                     alt.Tooltip("plays:Q", title="Plays", format=",")])
        st.altair_chart(styled(proof + zero_h, 300), width="stretch", theme=None)
    with c2:
        lg = rc["late_game_backtest_2025"]
        lb = pd.DataFrame({"edge_bucket": b.edge_bucket.tolist(),
                           "v": lg["rank_by_win_prob"]["buckets_win_pct_vs_expected"]})
        lb["sign"] = lb.v.map(lambda v: "Better than expected" if v >= 0 else "Worse than expected")
        st.html('<div class="pc-section">Late game: ranking by win probability</div>'
                f'<div class="pc-section-sub">{lg["plays"]:,} 4th-quarter and overtime plays from 2025.</div>')
        st.altair_chart(styled(alt.Chart(lb).mark_bar(cornerRadiusEnd=4, size=40).encode(
            x=alt.X("edge_bucket:N", sort=lb.edge_bucket.tolist(), title="Model's view of the call",
                    axis=alt.Axis(labelAngle=0, ticks=False)),
            y=alt.Y("v:Q", title="Win chance vs. expected (pct. points)", axis=alt.Axis(format="+.2f")),
            color=alt.Color("sign:N", title=None, scale=sign_scale, legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("edge_bucket:N", title="Model's view"),
                     alt.Tooltip("v:Q", title="Win chance vs expected (%)", format="+.3f")]) + zero_h, 300),
            width="stretch", theme=None)
        st.caption("Honest result: late-game outcomes are very noisy. Neither ranking (win probability: rank "
                   "correlation 0.008; expected points: 0.006) clearly beats chance in one season. Win probability "
                   "is used late because it's the right goal and accounts for the clock.")

    rm = json.load(open("report_mix.json"))
    pm, wm = rm["points"], rm["win"]
    st.html('<div class="pc-section">The call mix vs. what coaches actually called (2025)</div>'
            '<div class="pc-section-sub">Judged on real results with off-policy evaluation: each real play is '
            'reweighted by how much more or less the model\'s mix would call it. The tilt was set on 2024, so 2025 '
            'is a clean test.</div>'
            '<div class="pc-stats" style="border-top:0;padding-top:0;margin-top:8px">'
            + stat("Mix vs. coaches", f"{pm['chosen_2025']['snips_gain']:+.3f}", "EPA per play (reweighted)")
            + stat("Same, doubly robust", f"{pm['chosen_2025']['dr_gain']:+.3f}", "EPA per play")
            + stat("Late game", f"{wm['chosen_2025']['snips_gain']:+.2f}%", "win chance per play")
            + stat("Old \"always the top play\"", f"{pm['old_top_call_2025']['ess']:.1%}",
                   "of the data can check it, so no")
            + "</div>")
    bd = pd.DataFrame([{"down": f"{d} down".replace("1 ", "1st ").replace("2 ", "2nd ").replace("3 ", "3rd "),
                        "who": who, "share": v[k]}
                       for d, v in pm["run_share_by_down_2025"].items()
                       for who, k in (("Coaches", "coaches_run"), ("Model's mix", "model_run"))])
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.altair_chart(styled(alt.Chart(bd).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("down:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
            yOffset=alt.YOffset("who:N", sort=["Coaches", "Model's mix"]),
            x=alt.X("share:Q", title="How often it's a run", axis=alt.Axis(format="%")),
            color=alt.Color("who:N", title=None, sort=["Coaches", "Model's mix"],
                            scale=alt.Scale(range=[C["orange"], C["blue"]]), legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("down:N", title="Down"), alt.Tooltip("who:N", title=" "),
                     alt.Tooltip("share:Q", title="Run share", format=".0%")]), 220), width="stretch", theme=None)
    c2.markdown(f"""
The model runs a bit less than coaches, mostly on early downs, which matches what NFL analysts find.
It doesn't go all the way to "always pass": pushing further would rest on plays coaches almost never
call, where the data can't tell a good call from a lucky one (play-action looks great partly because
teams call it when they expect it to work). The tilt is the strongest the real results can still vouch for:
at least {rm['min_ess']:.0%} effective sample size.
""")

    ru = json.load(open("report_uncertainty.json"))
    gp, gw, cal = ru["mix_gain_points"], ru["mix_gain_win"], ru["calibration_points"]
    tp = ru["top_play_gain_points"]
    ci = lambda x, f="+.3f": f"95%: {x['ci95'][0]:{f}} to {x['ci95'][1]:{f}}"
    st.html('<div class="pc-section">How sure are these numbers?</div>'
            f'<div class="pc-section-sub">Intervals from resampling whole 2025 games {ru["bootstrap_draws"]:,} times '
            f'({gp["snips"]["games"]} games), since plays in one game aren\'t independent.</div>'
            '<div class="pc-stats" style="border-top:0;padding-top:0;margin-top:8px">'
            + stat("Model's call vs. coaches", f"{tp['snips']['estimate']:+.3f}", ci(tp["snips"]))
            + stat("Whole mix vs. coaches", f"{gp['snips']['estimate']:+.3f}", ci(gp["snips"]))
            + stat("Late game", f"{gw['snips']['estimate']:+.2f}%", ci(gw["snips"], "+.2f"))
            + stat("Play values: slope", f"{cal['value_slope']['estimate']:.2f}", ci(cal["value_slope"], ".2f"))
            + "</div>")
    dec = pd.DataFrame(cal["deciles"])
    lo, hi = float(dec[["predicted", "actual"]].min().min()) - .02, float(dec[["predicted", "actual"]].max().max()) + .02
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        line = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(
            color=C["faint"], strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
        pts = alt.Chart(dec).mark_circle(size=90, color=C["blue"], opacity=1).encode(
            x=alt.X("predicted:Q", title="Predicted EPA of the call made", scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("actual:Q", title="Actual EPA", scale=alt.Scale(domain=[lo, hi])),
            tooltip=[alt.Tooltip("predicted:Q", format="+.3f", title="Predicted"),
                     alt.Tooltip("actual:Q", format="+.3f", title="Actual"), alt.Tooltip("plays:Q", title="Plays")])
        st.altair_chart(styled(line + pts, 260), width="stretch", theme=None)
    c2.markdown(f"""
**The gain is real for points:** every resample of 2025 games came out above zero. Late in games the
reweighted estimate is above zero too, but the doubly robust one's interval just reaches zero, so that
one is suggestive, not proven.

**Play values are calibrated:** 2025 plays split into ten equal groups by predicted value land on the
dotted line. A slope of {cal['value_slope']['estimate']:.2f} means a 0.1 predicted difference shows up
as about 0.1 in real results. The model's edge over an average call has slope
{cal['edge_slope']['estimate']:.2f} ({ci(cal['edge_slope'], '.2f')}).

These intervals cover which 2025 games happened, not refitting the models.
""")

    rcv = json.load(open("report_coverage.json"))
    cl, bl = rcv["coverage"], rcv["blitz"]
    st.html('<div class="pc-section">Scouting the defense: what held up on 2025</div>')
    st.markdown(f"""
- **Coverage habits help a little.** Predicting each 2025 pass play's coverage (Cover 0/1/2/3/4/6, 2-Man):
  log loss {cl['log_loss_2025_league_only']:.4f} from the situation alone, {min(cl['log_loss_2025_with_last_season_team_tendencies'].values()):.4f}
  adding each defense's habits from the season before.
- **Blitz habits help more**, because this season's games are available: {bl['log_loss_2025_2nd_half_league_only']:.4f} →
  {min(bl['log_loss_with_first_half_team_tendencies'].values()):.4f} on the second half of 2025, using the first half.
- **Valuing each pass call against the defense's likely coverages did not hold up**, so it doesn't change the call.
  The predicted edges were tiny (about {rcv['matchup']['shift_sd']:.3f} pts) and didn't line up with real results.
- **Call-vs-look edges shown in the scouting card** are the ones that pointed the same way in 2022–24 and 2025:
  {"; ".join(f"{e['call']} vs {e['look']} ({e['edge_2022_24']:+.2f} / {e['edge_2025']:+.2f})" for e in rcv['stable_edges'])}.
""")

# ---- Tab 4: method --------------------------------------------------------------------
with tab_how:
    c1, c2 = st.columns(2, gap="large")
    c1.markdown("""
#### Data
NFL play-by-play from [nflverse](https://github.com/nflverse): 343,000 regular-season plays (2016–2025)
for run vs pass, and 139,000 plays (2022–2025) with FTN charting labels for play types. The dashboard also
reads this season's games, rosters, depth charts and injury reports.

#### Inputs (pre-snap only)
Down, distance, field position, score, clock, win probability, timeouts, personnel, defenders in the box,
home field, weather, betting spread, team run and pass efficiency over the **previous** 10 games, the players
on the field, and the referee crew's history. Nothing from the future leaks in.
""")
    c2.markdown("""
#### Models (LightGBM)
- *Outcome:* expected points (and win probability) for this situation and play type.
- *Tendency:* how often teams call each play type here. Calls made under 3% of the time are shown gray.
- *Box looks:* what the defense is likely to show, for call + kill pairs.
- *4th down:* conversion chance, field goal range, and punt distance, valued on one scale.

#### The call
Coaches' mix for this spot, tilted toward plays the outcome model rates higher. The tilt strength is set
by off-policy evaluation on real 2024 results and checked on 2025 ([src/tune_mix.py](src/tune_mix.py)).
The call is the realistic play the mix rates highest, with no randomness. On 2025 games that beat what each
offense actually called by +0.046 pts/play (95% CI +0.029 to +0.063).

#### Team and coach habits
- Pick an offense and the baseline becomes that team's own habits under its head coach: how often it
  calls each play, which routes it targets, how often it goes for it on 4th down. This season's games
  count most, and a team with few plays in a spot stays near the league average.
- Tested on later 2025 games: predicting the call improved (log loss 1.306 → 1.286), and the call mix
  still beat what each offense actually called (+0.016 pts/play).

#### Routes for the pass
- Every pass call names a **primary route**: among routes that beat an average target here, the one
  this offense targets most. Tested on 2025: +0.11 pts per targeted pass vs what QBs actually targeted.
- The route card under the call shows how often to target each route here (bars) vs how often QBs do
  (ticks), and what a target on it is worth vs an average one.
- Only the targeted receiver's route is charted, so it says which route to feature, not the full concept.
- Tested on 2025: the route values held up (slope 1.09), and the route mix gained +0.018 pts per targeted pass.

#### The clock comes first late in halves
- **Kneel down** when leading and kneels run out the clock (counting the defense's timeouts and the
  two-minute warning); to run the clock down for a winning field goal when the defense is out of
  timeouts; or in the last 20 seconds of the half at your own 30 or deeper.
- **Run the clock** when leading in the last 5:00. Runs beat passes in win chance there on every down in 2016–25.
- **Two-minute drill** when racing the clock: the mix's top play (nearly always a pass).
- **Last play** (7 seconds or less): a field goal now if it ties or wins, else a throw into the end zone.
- **Overtime**: 10 minutes and 2 timeouts each. On 4th down when trailing, punting ends the game, so it's never offered.
- Checked against every 2016–25 2nd- and 4th-quarter play ([src/validate_clock.py](src/validate_clock.py)).

#### Honest limits
- It learns only from calls coaches chose to make (selection bias). The call mix stays close to what
  coaches do for that reason.
- Expected points ignore the clock; late in close games, win probability matters more.
- Play types are labeled by the call, not the result, so sacks stay with the call that caused them.
""")
