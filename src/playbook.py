"""Rank play types for a situation: the call sheet.

    python src/playbook.py --down 3 --togo 9 --yardline 55 --offense DET --defense GB
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from clock import clock_plan
from concepts import CONCEPTS
from features import FEATURES
from recommend import situation_row
from train_concepts import LATE_QTR, MIN_TENDENCY, prep

M = pickle.load(open("models_concepts.pkl", "rb"))
HIST = pd.read_parquet("data/app/plays_concepts.parquet")


def history(down, togo, yardline):
    s = HIST[(HIST.down == down) & HIST.ydstogo.between(togo - 2, togo + 2)
             & HIST.yardline_100.between(yardline - 10, yardline + 10)]
    return s.concept.value_counts()


MIX = __import__("json").load(open("report_mix.json"))   # tilt strength, tuned in src/tune_mix.py


def call_sheet(down, togo, yardline, rank_by="auto", **kw):
    """rank_by: "points" (EPA), "win" (win probability added), or "auto" = win from the 4th
    quarter on, points before that."""
    if rank_by == "auto":
        rank_by = "win" if kw.get("qtr", 1) >= LATE_QTR else "points"
    row = pd.DataFrame([situation_row(down, togo, yardline, **kw)])
    wp_now = float(row.wp.iloc[0])
    tend = team_habits("plays", kw.get("offense"), M["tendency"].predict_proba(prep(row, FEATURES, M["cats"]))[0],
                       down, togo, yardline)
    counts = history(down, togo, yardline)
    rows = []
    for i, c in enumerate(CONCEPTS):
        X = {m: prep(row.assign(concept=c, motion=m), FEATURES + ["concept", "motion"], M["cats"])
             for m in (0, 1)}
        epa = {m: M["outcome"].predict(X[m])[0] for m in (0, 1)}
        win = {m: M["outcome_wp"].predict(X[m])[0] for m in (0, 1)}  # % points of win prob
        flag = M["flag"].predict_proba(X[0])[0, 1]  # chance the defense is flagged
        score = win if rank_by == "win" else epa
        m = 1 if score[1] > score[0] else 0
        r = dict(play=c, epa=epa[m], win=win[m], score=score[m], flag=flag, motion="yes" if m else "no",
                 motion_gain=abs(score[1] - score[0]), called_here=tend[i],
                 similar=int(counts.get(c, 0)))
        if c in ("Dropback pass", "Play-action pass"):
            d = {dp: M["depth"].predict(prep(row.assign(concept=c, pass_depth=dp),
                                             FEATURES + ["concept", "pass_depth"], M["cats"]))[0]
                 for dp in ("short", "deep")}
            # Deep = 20+ air yards; inside the 25 there isn't room, so don't suggest it. Inside your own 5
            # a deep drop risks a safety, which the depth model can't see (it learns from thrown balls only).
            r["throw"] = "deep" if d["deep"] > d["short"] and 25 <= yardline <= 95 else "short"
            rs = route_sheet(down, togo, yardline, c, rank_by, row=row, **kw)
            r["route"] = rs.route.iloc[0]                                    # primary route
            ok = rs[rs.realistic & ~rs.primary].sort_values("mix", ascending=False)
            r["routes"] = ", ".join(ok.route.head(2))                       # the next routes in the mix
        rows.append(r)
    sheet = pd.DataFrame(rows)
    sheet["realistic"] = sheet.called_here >= MIN_TENDENCY
    # The recommended mix: what coaches call here, tilted toward what the outcome model rates higher.
    beta = MIX[rank_by]["beta"]
    w = sheet.called_here.clip(lower=1e-4) * np.exp(beta * (sheet.score - sheet.score.max()))
    sheet["mix"] = w / w.sum()
    # The call: the realistic play the mix rates highest, no randomness. On 2025 (vs what each offense
    # actually called) that beat the random draw: +0.046 EPA/play (95% CI +0.030 to +0.064) vs +0.016.
    pool = sheet[sheet.realistic]
    pool = pool if len(pool) else sheet
    pick = pool.play.values[pool.mix.values.argmax()]
    # Late in a half the clock comes first (src/clock.py): kneel, run the clock, last-play rules.
    plan = clock_plan(down, togo, yardline, **kw)
    if plan and plan["mode"] == "kick_now":
        f4 = fourth_down(4, togo, yardline, rank_by=rank_by, **kw)
        plan.update(fg_make=f4["fg_make"], fg_distance=f4["fg_distance"])
    if plan and plan["mode"] in ("kneel", "kick_now"):
        sheet["mix"] = 0.0
        sheet = pd.concat([pd.DataFrame([dict(play=plan["title"], epa=np.nan, win=np.nan, score=np.nan, flag=0.0,
                                              motion="no", motion_gain=0.0, called_here=np.nan, similar=0,
                                              realistic=True, mix=1.0)]), sheet], ignore_index=True)
        pick = plan["title"]
    elif plan and plan["mode"] == "clock":
        # Clock runs: coaches run late with a lead far more than the play-type model (2022-25 charting)
        # expects, e.g. 46% on 3rd & 7+, so don't require runs to be "realistic" by that model.
        ok = sheet.play.isin(["Inside run", "Outside run"] + (["QB sneak"] if togo <= 1 else []))
        w = np.where(ok, sheet.called_here.clip(lower=1e-3) * np.exp(beta * (sheet.score - sheet.score[ok].max())), 0.0)
        sheet["mix"] = w / w.sum()
        pick = sheet.play[sheet.mix.idxmax()]
        sheet.loc[ok, "realistic"] = True
    elif plan and plan["mode"] == "hail":
        pick = "Dropback pass"
        sheet.loc[sheet.play == pick, ["throw", "realistic"]] = ["deep", True]
    sheet["pick"] = sheet.play == pick
    sheet = sheet.sort_values(["pick", "realistic", "mix"], ascending=False).reset_index(drop=True)
    sheet.attrs["clock"] = plan
    is_run = sheet.play.isin(["QB sneak", "Inside run", "Outside run"])
    sheet.attrs["run_share"] = float(sheet.mix[is_run].sum())
    sheet.attrs["coaches_run_share"] = float(sheet.called_here[is_run].sum() / sheet.called_here.sum(skipna=True))
    sheet.attrs["rank_by"] = rank_by
    sheet.attrs["wp"] = wp_now
    sheet.attrs["decided"] = wp_now > 0.97 or wp_now < 0.03  # no call moves the needle much
    return sheet


BOX = pickle.load(open("box_model.pkl", "rb"))
ROUTES = pickle.load(open("routes_models.pkl", "rb"))   # src/train_routes.py
TEAM = pickle.load(open("team_models.pkl", "rb"))       # src/train_team.py
PRIMARY_ROUTE_BETA = 1   # src/backtest_route_pick.py: +0.11 EPA per targeted pass on 2025 (95% CI +0.04 to +0.18)


def team_habits(kind, offense, P, down=None, togo=None, yardline=None):
    """League probabilities -> this offense's (its coach's habits, src/team_tendency.py)."""
    import team_tendency as tt
    unit = TEAM["unit"].get(offense) if offense else None
    if unit is None:
        return P
    b = (tt.fourth_bucket([togo], [yardline]) if kind == "fourth" else tt.bucket([down], [togo], [yardline]))
    return tt.apply(TEAM[kind], [unit], b, np.clip(np.atleast_2d(P), 1e-4, None))[0]


def route_sheet(down, togo, yardline, concept="Dropback pass", rank_by="auto", row=None, **kw):
    """Which route to feature as the primary target on this pass. share = how often it's the
    target here; value = what a target on it is worth here vs an average target (EPA, or win-chance
    points late); mix = share tilted toward value by the off-policy-tuned beta (src/train_routes.py)."""
    from routes import ROUTE_LIST
    if rank_by == "auto":
        rank_by = "win" if kw.get("qtr", 1) >= LATE_QTR else "points"
    if row is None:
        row = pd.DataFrame([situation_row(down, togo, yardline, **kw)])
    c = ROUTES["cats"]
    share = team_habits("routes", kw.get("offense"),
                        ROUTES["tendency"].predict_proba(prep(row.assign(concept=concept), FEATURES + ["concept"], c))[0],
                        down, togo, yardline)
    X = pd.concat([row.assign(concept=concept, route=r) for r in ROUTE_LIST], ignore_index=True)
    Xp = prep(X, FEATURES + ["concept", "route"], c)
    d = pd.DataFrame(dict(route=ROUTE_LIST, epa=ROUTES["value"].predict(Xp), win=ROUTES["value_wp"].predict(Xp), share=share))
    d["score"] = d.win if rank_by == "win" else d.epa
    d["vs_avg"] = d.score - (d.score * d.share).sum()
    b = ROUTES["beta"]["win" if rank_by == "win" else "points"]
    t = d.share * np.exp(b * (d.score - d.score.max()))
    d["mix"] = t / t.sum()
    d["realistic"] = d.share >= ROUTES["min_share"]
    # One primary route for the call: among realistic routes that beat an average target here, the one
    # this offense targets most, leaning gently toward value. (Without the "beats average" rule the
    # common out/flat won even on 3rd & 10; ranking by value alone says post/go and can't be trusted.)
    ok = d.realistic & (d.epa > (d.epa * d.share).sum())
    ok = ok if ok.any() else d.realistic
    p = np.where(ok, d.share * np.exp(PRIMARY_ROUTE_BETA * (d.epa - d.epa.max())), -1)
    d["primary"] = np.arange(len(d)) == p.argmax()
    return d.sort_values(["primary", "realistic", "mix"], ascending=False).reset_index(drop=True)
RUNS, PASSES = ["QB sneak", "Inside run", "Outside run"], ["Dropback pass", "Play-action pass", "Screen", "RPO"]


def kill_pairs(down, togo, yardline, rank_by="auto", top=3, **kw):
    """Call + kill pairs: a run and a pass, and the box looks where the QB should check
    from one to the other.

    How a play does against each box look comes from the run and pass models (src/train.py).
    They're trained separately on 10 seasons, so each learns its own box effect, and on
    2024-25 games they never saw, their run-vs-pass edge by box matched actual results.
    The play-type model's own box effects did not hold up from 2024 to 2025 (train_box.py),
    so it is only used for which run and which pass to pair.
    """
    from recommend import CATEGORICAL as RP_CATS, MODELS as RP
    from train_box import BOX_FEATURES, BOX_LOOKS
    kw = {k: v for k, v in kw.items() if k != "box"}          # we vary the box ourselves
    sheet = call_sheet(down, togo, yardline, rank_by=rank_by, **kw)
    plan = sheet.attrs.get("clock")
    if plan:   # the clock decides run vs pass, so a box-based check would work against it
        real = sheet[sheet.realistic]
        return dict(pairs=[], any_flip=False, run_kill=None, always=None, runs_realistic=True, passes_realistic=True,
                    looks={}, rank_by=sheet.attrs["rank_by"], best_single=real.play.iloc[0],
                    best_single_value=float(real.score.iloc[0]) if pd.notna(real.score.iloc[0]) else 0.0,
                    pass_edge_by_look={}, clock=plan)
    row = pd.DataFrame([situation_row(down, togo, yardline, **kw)])
    looks = list(BOX_LOOKS)
    p_look = BOX["model"].predict_proba(prep(row, BOX_FEATURES, BOX["cats"]))[0]

    # Box shift for runs and for passes, relative to an average look in this situation
    grid = pd.concat([row.assign(def_box=BOX_LOOKS[l]) for l in looks])[FEATURES]
    for c in RP_CATS:
        grid[c] = pd.Categorical(grid[c], categories=RP["categories"][c])
    run_l, pass_l = RP["run"].predict(grid), RP["pass"].predict(grid)
    shift = {"run": run_l - run_l @ p_look, "pass": pass_l - pass_l @ p_look}

    real = sheet[sheet.realistic]
    runs = real[real.play.isin(RUNS)].head(2)
    passes = real[real.play.isin(PASSES)].head(2)
    by_win = sheet.attrs["rank_by"] == "win"
    # Box shifts are in expected points; in win-probability mode convert with this
    # situation's exchange rate between the two (from the ranked sheet).
    rate = 1.0
    if by_win and real.epa.std() > 1e-6:
        rate = float(np.clip(np.polyfit(real.epa, real.win, 1)[0], 0, None))

    always = None   # the play that wins against every look, when no look flips the top run vs top pass
    if len(runs) and len(passes):
        rb = (runs.iloc[0].score + rate * shift["run"]) >= (passes.iloc[0].score + rate * shift["pass"])
        always = runs.iloc[0].play if rb.all() else passes.iloc[0].play if (~rb).all() else None
    pairs = []
    for _, r in runs.iterrows():
        for _, p in passes.iterrows():
            v_run = r.score + rate * shift["run"]
            v_pass = p.score + rate * shift["pass"]
            run_better = v_run >= v_pass
            value = float(np.maximum(v_run, v_pass) @ p_look)
            if run_better.all() or (~run_better).all():
                continue                                       # no look flips it: not a real kill
            run_main = p_look[run_better].sum() >= 0.5
            call, kill = (r.play, p.play) if run_main else (p.play, r.play)
            kill_looks = [l for k, l in enumerate(looks) if run_better[k] != run_main]
            pairs.append(dict(call=call, kill=kill, kill_if=kill_looks,
                              kill_chance=float(p_look[[looks.index(l) for l in kill_looks]].sum()),
                              value=value, gain=value - float(real.score.max()),
                              by_look={l: (r.play if run_better[k] else p.play) for k, l in enumerate(looks)}))
    any_flip = bool(pairs)
    # Only pairs about as good as (or better than) the best single call are worth carrying.
    pairs = sorted([p for p in pairs if p["gain"] > -0.01], key=lambda d: -d["value"])[:top]

    # "Run with a kill": the coach wants a run (balance, clock, setting up play-action).
    # Call the best run and check to the best pass against the looks where it's better.
    run_kill = None
    if len(runs) and len(passes):
        r, p = runs.iloc[0], passes.iloc[0]
        v_run, v_pass = r.score + rate * shift["run"], p.score + rate * shift["pass"]
        kill_mask = v_pass > v_run
        run_kill = dict(call=r.play, kill=p.play, kill_if=[l for k, l in enumerate(looks) if kill_mask[k]],
                        kill_chance=float(p_look[kill_mask].sum()),
                        value=float(np.maximum(v_run, v_pass) @ p_look), straight=float(v_run @ p_look))
        run_kill["saves"] = run_kill["value"] - run_kill["straight"]
    return dict(pairs=pairs, any_flip=any_flip, run_kill=run_kill, always=always, runs_realistic=bool(len(runs)),
                passes_realistic=bool(len(passes)), looks=dict(zip(looks, p_look.round(3))), rank_by=sheet.attrs["rank_by"],
                best_single=real.play.iloc[0], best_single_value=float(real.score.iloc[0]),
                pass_edge_by_look=dict(zip(looks, (pass_l - run_l).round(3))))


FOURTH = pickle.load(open("fourth_models.pkl", "rb"))
OPTION_NAMES = {"go": "Go for it", "punt": "Punt", "fg": "Field goal"}


def fourth_down(down, togo, yardline, rank_by="auto", **kw):
    """Go for it, punt, or kick? Values from src/train_fourth.py, plus the go-for-it play
    and its kill so the offense is ready if the call is to go."""
    from train_fourth import MAX_FG, OPTIONS, SITU, option_values
    if rank_by == "auto":
        rank_by = "win" if kw.get("qtr", 1) >= LATE_QTR else "points"
    X = pd.DataFrame([situation_row(down, togo, yardline, **kw)])
    epa = option_values(FOURTH, X, "epa").iloc[0]
    win = option_values(FOURTH, X, "wp").iloc[0]
    score = win if rank_by == "win" else epa
    tend = team_habits("fourth", kw.get("offense"), FOURTH["decision"].predict_proba(X[SITU])[0], togo=togo, yardline=yardline)
    opts = []
    for i, o in enumerate(OPTIONS):
        if pd.isna(score[o]):
            continue
        opts.append(dict(option=o, name=OPTION_NAMES[o], epa=float(epa[o]), win=float(win[o]),
                         score=float(score[o]), teams=float(tend[i])))
    ot_note = None
    if kw.get("qtr", 1) >= 5 and kw.get("score_diff", 0) < 0:
        # Trailing in overtime, the other team already has the lead: punting (or a field goal that
        # doesn't tie) ends the game. In 2016-25 coaches punted 0 of 34 times here.
        drop = {"punt"} | ({"fg"} if kw["score_diff"] < -3 else set())
        opts = [o for o in opts if o["option"] not in drop]
        ot_note = ("Overtime, trailing: a punt ends the game, so it's off the table."
                   + (" A field goal doesn't tie it either." if "fg" in drop else ""))
    opts = sorted(opts, key=lambda d: -d["score"])
    best = opts[0]
    margin = best["score"] - opts[1]["score"] if len(opts) > 1 else None
    close = margin is not None and margin < (1.0 if rank_by == "win" else 0.1)
    return dict(options=opts, best=best["option"], margin=margin, close=close,
                go_convert=float(epa["go_convert"]), fg_make=float(epa["fg_make"]), fg_distance=int(yardline + 18),
                fg_in_range=yardline + 18 <= MAX_FG, rank_by=rank_by, wp=float(X.wp.iloc[0]), ot_note=ot_note, offense=kw.get("offense"))


def show_fourth(f):
    unit = "% win" if f["rank_by"] == "win" else " pts"
    print(f"  4TH-DOWN DECISION: {OPTION_NAMES[f['best']].upper()}"
          + (f"  (by {f['margin']:.3f}{unit}{', close call' if f['close'] else ''})" if f["margin"] is not None else ""))
    for o in f["options"]:
        extra = (f"convert {f['go_convert']:.0%}" if o["option"] == "go" else
                 f"{f['fg_distance']} yds, make {f['fg_make']:.0%}" if o["option"] == "fg" else "")
        print(f"    {o['name']:<11}{o['score']:+.3f}{unit}   teams choose it {o['teams']:.0%}   {extra}")
    if not f["fg_in_range"]:
        print(f"    Field goal: {f['fg_distance']} yds is out of range")


def no_kill_reason(k):
    if k.get("clock"):
        c = k["clock"]
        return {"kneel": "No kill: just kneel.", "kick_now": "No kill: kick it.",
                "hail": "No kill: one play, into the end zone.",
                "clock": f"No kill: the clock comes first, so stay with {k['best_single']} whatever the box shows.",
                "hurry": f"No kill: checking to a run would keep the clock running, so stay with {k['best_single']}."
                }[c["mode"]]
    if not k["runs_realistic"]:
        return f"No kill needed: teams almost never run here, so stay with {k['best_single']}."
    if not k["passes_realistic"]:
        return f"No kill needed: teams almost never pass here, so stay with {k['best_single']}."
    if k.get("any_flip"):
        return (f"No kill worth carrying: {k['best_single']} on its own is at least as good as any "
                "run/pass pair here.")
    best = k.get("always") or k["best_single"]
    if best != k["best_single"]:
        return (f"No kill: {best} out-gains the top run against every box look here. {k['best_single']} "
                "is still this snap's call because the mix keeps some of it so the defense can't sit on the pass.")
    return f"No kill needed: {best} is the better call against every box look here."


def run_kill_text(rk, unit):
    if not rk or not rk["kill_if"]:
        return None
    if len(rk["kill_if"]) == 4:
        return (f"If you want a run: the model would check out of {rk['call']} into {rk['kill']} against "
                f"every look ({rk['saves']:+.3f}{unit}). Run it only for clock or to set up play-action.")
    return (f"If you want a run: call {rk['call']}, KILL to {rk['kill']} if box shows "
            f"{' / '.join(rk['kill_if'])} ({rk['kill_chance']:.0%} of the time). "
            f"Saves {rk['saves']:+.3f}{unit} vs running it straight.")


def show_kills(k):
    unit = "% win" if k["rank_by"] == "win" else " pts"
    print("  Likely box looks: " + ", ".join(f"{l}: {p:.0%}" for l, p in k["looks"].items()))
    print(f"  Best single call: {k['best_single']} ({k['best_single_value']:+.3f}{unit})")
    if not k["pairs"]:
        print("  " + no_kill_reason(k))
    for n, p in enumerate(k["pairs"], 1):
        print(f"  {n}. Call {p['call']}, KILL to {p['kill']} if box shows {' / '.join(p['kill_if'])}"
              f"  ({p['kill_chance']:.0%} of the time) -> {p['value']:+.3f}{unit} ({p['gain']:+.3f} vs single call)")
    t = run_kill_text(k["run_kill"], unit)
    if t:
        print("  " + t)


def show(title, sheet):
    print(f"\n{title}")
    print(f"  Win chance now: {sheet.attrs['wp']:.1%} · ranked by "
          f"{'win probability' if sheet.attrs['rank_by'] == 'win' else 'expected points'}")
    if sheet.attrs["decided"]:
        print("  Game is mostly decided: the differences below are tiny either way.")
    print(f"  {'#':<3}{'Play type':<18}{'Exp. pts':>9}{'Win %':>8}  {'Motion':<14}{'Teams call it':>14}  Note")

    def line(rank, r):
        notes = []
        if isinstance(r.get("throw"), str):
            notes.append(f"look {r.throw}")
        if r.similar < 150:
            notes.append(f"thin data ({r.similar} similar plays)")
        tiny = 0.1 if sheet.attrs["rank_by"] == "win" else 0.02
        motion = "either" if r.motion_gain < tiny else f"{r.motion} ({r.motion_gain:+.2f})"
        print(f"  {rank:<3}{r.play:<18}{r.epa:>+9.2f}{r.win:>+8.2f}  {motion:<14}{r.called_here:>13.0%}  "
              + ", ".join(notes))

    real = sheet[sheet.realistic]
    for i, (_, r) in enumerate(real.iterrows(), 1):
        line(str(i), r)
    rare = sheet[~sheet.realistic]
    if len(rare):
        print("  -- Rarely called here: the model is guessing, treat as ideas only --")
        for _, r in rare.iterrows():
            line("?", r)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--down", type=int, required=True)
    a.add_argument("--togo", type=int, required=True)
    a.add_argument("--yardline", type=int, required=True, help="yards from the opponent's end zone")
    a.add_argument("--score", type=int, default=0)
    a.add_argument("--qtr", type=int, default=1)
    a.add_argument("--clock", default="15:00")
    a.add_argument("--offense"); a.add_argument("--defense"); a.add_argument("--referee")
    a.add_argument("--personnel", default="11"); a.add_argument("--box", type=float)
    a.add_argument("--timeouts", type=int, default=3); a.add_argument("--opp-timeouts", type=int, default=3)
    a.add_argument("--rank-by", choices=["auto", "points", "win"], default="auto")
    o = a.parse_args()
    s = call_sheet(o.down, o.togo, o.yardline, rank_by=o.rank_by, score_diff=o.score, qtr=o.qtr, clock=o.clock,
                   offense=o.offense, defense=o.defense, referee=o.referee,
                   personnel=o.personnel, box=o.box,
                   timeouts=o.timeouts, opp_timeouts=o.opp_timeouts)
    kills = kill_pairs(o.down, o.togo, o.yardline, rank_by=o.rank_by, score_diff=o.score, qtr=o.qtr,
                       clock=o.clock, offense=o.offense, defense=o.defense, referee=o.referee,
                       personnel=o.personnel, timeouts=o.timeouts, opp_timeouts=o.opp_timeouts)
    if o.down == 4:
        print()
        show_fourth(fourth_down(o.down, o.togo, o.yardline, rank_by=o.rank_by, score_diff=o.score, qtr=o.qtr,
                                clock=o.clock, offense=o.offense, defense=o.defense, timeouts=o.timeouts,
                                opp_timeouts=o.opp_timeouts))
        print("\n  If you go for it:")
    show(f"{o.down} & {o.togo}, {o.yardline} yds from end zone, score {o.score:+d}, Q{o.qtr} {o.clock}", s)
    print("\n  Call + kill (QB checks at the line based on the box):")
    show_kills(kills)
