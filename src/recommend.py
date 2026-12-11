"""Ask the model: in this situation, run or pass?

    python src/recommend.py --down 3 --togo 2 --yardline 40 --offense KC --defense BAL
"""
import argparse
import pickle

import pandas as pd

from features import CATEGORICAL, CREW_FLAGS, FEATURES

MODELS = pickle.load(open("models.pkl", "rb"))
WP_MODEL = pickle.load(open("wp_model.pkl", "rb"))
PLAYS = pd.read_parquet("data/app/plays.parquet")
RATINGS = pd.read_parquet("data/app/player_ratings.parquet")   # this week's rosters (make_app_data.py)
STRENGTH = pd.read_parquet("data/app/team_strength.parquet").set_index("team")
DATA_INFO = __import__("json").load(open("data/app/data_info.json"))
ROLE_POSITIONS = {"qb": ["QB"], "rb": ["RB", "FB"], "rec": ["WR", "TE"]}


def roster(team, role):
    """A team's current players for a role: healthy depth-chart order first, injured last."""
    r = RATINGS[(RATINGS.role == role) & RATINGS.position.isin(ROLE_POSITIONS[role])]
    if team:
        r = r[r.team == team]
    return r.sort_values(["available", "depth", "volume"], ascending=[False, True, False])


def default_lineup(team):
    """This week's healthy starters from the depth chart: QB1, RB1 and the top 3 receivers
    (WR starters plus TE1, keeping the 3 with the most targets)."""
    if not team:
        return dict(qb=None, rb=None, receivers=[])
    first = lambda role: roster(team, role).query("available").name.head(1).tolist()
    rec = roster(team, "rec").query("available")
    wr = rec[rec.position == "WR"].sort_values(["depth", "depth_slot"]).drop_duplicates("depth_slot").head(3)
    te = rec[rec.position == "TE"].head(1)
    starters = pd.concat([wr, te]).sort_values("volume", ascending=False).head(3)
    return dict(qb=(first("qb") or [None])[0], rb=(first("rb") or [None])[0],
                receivers=starters.name.tolist())


def rating(name, role):
    r = RATINGS[(RATINGS.name == name) & (RATINGS.role == role)]
    return float(r.sort_values("volume").rating.iloc[-1]) if len(r) else 0.0


def latest(team_col, team, cols):
    """Team strength over its last 10 games, through the latest game (league average if unknown)."""
    if team and team in STRENGTH.index:
        return STRENGTH.loc[team, cols].fillna(0.0).to_dict()
    return {c: 0.0 for c in cols}


def similar_plays(down, togo, yardline):
    """How much history backs this up: past plays in roughly the same spot, by play type."""
    s = PLAYS[(PLAYS.down == down) & PLAYS.ydstogo.between(togo - 1, togo + 1)
              & PLAYS.yardline_100.between(yardline - 7, yardline + 7)]
    return int((s.is_pass == 0).sum()), int((s.is_pass == 1).sum())


def situation_row(down, togo, yardline, score_diff=0, qtr=1, clock="15:00", offense=None,
                  defense=None, referee=None, personnel="11", box=None, home=True, wp=None,
                  timeouts=3, opp_timeouts=3, qb=None, rb=None, receivers=None,
                  ol_starters=None, def_starters=None, wind=0, dome=False):
    """One row of pre-snap features describing the situation."""
    mins, secs = map(int, clock.split(":"))
    qtr_secs = mins * 60 + secs
    game_secs = max(4 - qtr, 0) * 900 + qtr_secs
    half_secs = qtr_secs + (900 if qtr in (1, 3) else 0)

    row = dict(down=down, ydstogo=togo, yardline_100=yardline, score_differential=score_diff,
               game_seconds_remaining=game_secs, half_seconds_remaining=half_secs, qtr=qtr,
               posteam_timeouts_remaining=timeouts, defteam_timeouts_remaining=opp_timeouts,
               off_personnel=personnel, def_box=box if box is not None else 6.5,
               is_home=int(home), dome=int(dome), wind=0 if dome else wind, spread_line=0)
    # Realistic pre-snap win probability for this game state (src/train_wp.py).
    from train_wp import WP_FEATURES
    row["wp"] = wp if wp is not None else float(
        WP_MODEL.predict(pd.DataFrame([row])[WP_FEATURES])[0].clip(0.001, 0.999))
    row.update(latest("posteam", offense, ["off_pass_epa", "off_run_epa"]))
    row.update(latest("defteam", defense, ["def_pass_epa", "def_run_epa"]))
    crew_cols = ["ref_flags_per_game", *CREW_FLAGS]
    r = PLAYS[PLAYS.official_name == referee].sort_values(["season", "week"]) if referee else PLAYS.iloc[:0]
    r = r[crew_cols].dropna()
    row.update(r.iloc[-1].to_dict() if len(r) else PLAYS[crew_cols].mean().to_dict())

    # Players on the field. Unnamed players default to the offense's usual starters
    # (or league average when no team is picked).
    lineup = default_lineup(offense)
    qb = qb or lineup["qb"]
    rb = rb or lineup["rb"]
    receivers = receivers if receivers else lineup["receivers"]
    row["qb_rating"] = rating(qb, "qb") if qb else 0.0
    row["rb_rating"] = rating(rb, "rb") if rb else 0.0
    row["rec_rating"] = (sum(rating(n, "rec") for n in receivers) / len(receivers)) if receivers else 0.0
    row["ol_starters"] = ol_starters if ol_starters is not None else PLAYS.ol_starters.mean()
    row["def_starters"] = def_starters if def_starters is not None else PLAYS.def_starters.mean()
    return row


def recommend(down, togo, yardline, **kw):
    row = situation_row(down, togo, yardline, **kw)
    X = pd.DataFrame([row])[FEATURES]
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=MODELS["categories"][c])

    run, pas = MODELS["run"].predict(X)[0], MODELS["pass"].predict(X)[0]
    tendency = MODELS["pass_tendency"].predict_proba(X)[0, 1]
    n_run, n_pass = similar_plays(down, togo, yardline)
    return dict(run_epa=run, pass_epa=pas, edge=pas - run, call="PASS" if pas > run else "RUN",
                league_pass_rate=tendency, similar_runs=n_run, similar_passes=n_pass)


def show(sit, r):
    thin = min(r["similar_runs"], r["similar_passes"]) < 100
    strength = "strong" if abs(r["edge"]) > 0.15 else "lean" if abs(r["edge"]) > 0.05 else "toss-up"
    print(f"\n{sit}")
    print(f"  Expected points:  run {r['run_epa']:+.2f}   pass {r['pass_epa']:+.2f}")
    print(f"  Call: {r['call']} ({strength}, edge {abs(r['edge']):.2f} pts/play)")
    print(f"  Teams pass here {r['league_pass_rate']:.0%} of the time")
    print(f"  Backed by {r['similar_runs']:,} similar runs / {r['similar_passes']:,} similar passes"
          + ("  <- thin data, low confidence" if thin else ""))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--down", type=int, required=True)
    a.add_argument("--togo", type=int, required=True)
    a.add_argument("--yardline", type=int, required=True, help="yards from the opponent's end zone")
    a.add_argument("--score", type=int, default=0, help="your score minus theirs")
    a.add_argument("--qtr", type=int, default=1)
    a.add_argument("--clock", default="15:00")
    a.add_argument("--offense"); a.add_argument("--defense"); a.add_argument("--referee")
    a.add_argument("--personnel", default="11"); a.add_argument("--box", type=float)
    o = a.parse_args()
    r = recommend(o.down, o.togo, o.yardline, score_diff=o.score, qtr=o.qtr, clock=o.clock,
                  offense=o.offense, defense=o.defense, referee=o.referee,
                  personnel=o.personnel, box=o.box)
    show(f"{o.down} & {o.togo} at {o.yardline} yds out, score {o.score:+d}, Q{o.qtr} {o.clock}", r)
