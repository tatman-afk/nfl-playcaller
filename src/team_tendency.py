"""Team / coach play-calling habits on top of the league models.

The league tendency models say how often teams call each option in a situation, given the team's
strength, personnel and players, but not WHICH team is calling. Here each offense gets a ratio per
option and situation bucket:

    ratio = (called + K * share) / (expected + K * share)

called = how often it actually called the option in that bucket (newer games weighted more),
expected = how often the league model expected it to for those same plays, share = the league
model's average share in the bucket, and K = plays of "no adjustment" mixed in, so a team with few
plays in a bucket stays near the league. The team's tendency is league x ratio, renormalised.

Keyed by head coach + team: tendencies follow the coach to a new team, and a new coach starts fresh.
(nflverse has head coaches, not offensive play-callers.)
"""
import numpy as np
import pandas as pd

from recency import weights

BUCKETS = ["1st down", "2nd & long", "2nd & short", "3rd/4th & short", "3rd/4th & long", "Goal to go"]


def bucket(down, togo, yardline):
    down, togo, yardline = (np.asarray(x) for x in (down, togo, yardline))
    out = np.where(down == 1, 0, np.where(down == 2, np.where(togo >= 7, 1, 2), np.where(togo <= 3, 3, 4)))
    return np.where(yardline <= togo, 5, out)


def head_coaches():
    """(game_id, team) -> head coach."""
    p = pd.read_parquet("data/pbp.parquet", columns=["game_id", "home_team", "away_team", "home_coach", "away_coach"])
    p = p.drop_duplicates("game_id")
    return pd.concat([p[["game_id", "home_team", "home_coach"]].set_axis(["game_id", "team", "coach"], axis=1),
                      p[["game_id", "away_team", "away_coach"]].set_axis(["game_id", "team", "coach"], axis=1)])


def add_keys(df, team_col="posteam"):
    hc = head_coaches().rename(columns={"team": team_col})
    d = df.merge(hc, on=["game_id", team_col], how="left")
    d["unit"] = d.coach.fillna("?") + " | " + d[team_col]
    return d


def fit(units, buckets, y, P, season, half_life=1.0, K=150, newest=None):
    """Ratio table {(unit, bucket): array over options}. y = option index called, P = league probs."""
    w = weights(season, newest=newest, half_life=half_life)
    k = P.shape[1]
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    d = pd.DataFrame({"unit": units, "b": buckets})
    obs = pd.DataFrame(Y * w[:, None]).groupby([d.unit, d.b]).sum()
    exp = pd.DataFrame(P * w[:, None]).groupby([d.unit, d.b]).sum()
    share = pd.DataFrame(P).groupby(d.b).mean()
    prior = K * share.reindex(obs.index.get_level_values(1)).values
    r = (obs.values + prior) / (exp.values + prior)
    return {idx: r[i] for i, idx in enumerate(obs.index)} | {"_k": k}


def apply(table, units, buckets, P):
    R = np.array([table.get((u, b), np.ones(table["_k"])) for u, b in zip(units, buckets)])
    T = P * R
    return T / T.sum(1, keepdims=True)


def fourth_bucket(togo, yardline):
    togo, yardline = np.asarray(togo), np.asarray(yardline)
    field = np.where(yardline > 60, 0, np.where(yardline > 40, 1, 2))      # own side / midfield / FG range
    return field * 2 + (togo > 2)


FOURTH_BUCKETS = ["Own side, short", "Own side, long", "Midfield, short", "Midfield, long",
                  "Field-goal range, short", "Field-goal range, long"]


def rolling(units, buckets, y, P, t, test, half_life, K):
    """Team-adjusted probabilities for the test rows, each week using only earlier games."""
    out = P.copy()
    for wk in np.unique(t[test]):
        past, now = t < wk, test & (t == wk)
        tab = fit(units[past], buckets[past], y[past], P[past], t[past], half_life, K, newest=wk)
        out[now] = apply(tab, units[now], buckets[now], P[now])
    return out
