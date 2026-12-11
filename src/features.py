"""Turn raw play-by-play into one row per play: pre-snap situation -> play choice -> result.

Only information a coach knows BEFORE the snap goes in as a feature. Team and referee
strength are computed from PRIOR games only, so nothing leaks from the future.
"""
import numpy as np
import pandas as pd

ROLL_GAMES = 10  # team strength = average over the previous 10 games
CREW_GAMES, CREW_SHRINK = 32, 16  # crew tendency: last 32 games, mixed with 16 games of league average

# Post-snap defensive penalties an offense can "draw"
DRAWN_FLAGS = ["Defensive Pass Interference", "Defensive Holding", "Illegal Contact",
               "Roughing the Passer", "Face Mask", "Unnecessary Roughness", "Illegal Use of Hands",
               "Horse Collar Tackle", "Lowering the Head to Initiate Contact"]
# Crew tendencies we tested as stable game to game (see README); pass interference was not.
CREW_FLAGS = {"crew_dpi": "Defensive Pass Interference", "crew_def_hold": "Defensive Holding",
              "crew_off_hold": "Offensive Holding", "crew_roughing": "Roughing the Passer"}


def load_plays() -> pd.DataFrame:
    pbp = pd.read_parquet("data/pbp.parquet")
    part = pd.read_parquet("data/participation.parquet")[
        ["nflverse_game_id", "play_id", "offense_personnel", "defense_personnel",
         "offense_formation", "defenders_in_box"]
    ].rename(columns={"nflverse_game_id": "game_id"})
    pbp = pbp.merge(part, on=["game_id", "play_id"], how="left")

    # Real offensive snaps: designed runs and dropbacks (incl. sacks/scrambles), PLUS plays wiped
    # out by a penalty after the snap ("no_play" with a run/pass flag). Those include every pass
    # interference call, so leaving them out would ignore the flags a play draws.
    snap = pbp.play_type.isin(["run", "pass"]) | (
        (pbp.play_type == "no_play") & ((pbp["pass"] == 1) | (pbp.rush == 1)))
    p = pbp[snap & pbp.down.notna() & pbp.epa.notna() & (pbp.qb_kneel == 0)
            & (pbp.qb_spike == 0) & (pbp.season_type == "REG")].copy()
    p["is_pass"] = ((p.qb_dropback == 1) | ((p.play_type == "no_play") & (p["pass"] == 1))).astype(int)
    # Defense flagged after the snap, in the offense's favor
    p["drew_flag"] = ((p.penalty == 1) & (p.penalty_team == p.defteam)
                      & p.penalty_type.isin(DRAWN_FLAGS)).astype(int)
    return p, pbp


def team_strength(pbp: pd.DataFrame) -> pd.DataFrame:
    """Rolling offense/defense EPA per play by run and pass, using prior games only."""
    plays = pbp[pbp.play_type.isin(["run", "pass"]) & pbp.epa.notna() & (pbp.season_type == "REG")]
    plays = plays.assign(kind=np.where(plays.qb_dropback == 1, "pass", "run"))
    order = plays[["game_id", "game_date"]].drop_duplicates()

    out = []
    for side, team_col in [("off", "posteam"), ("def", "defteam")]:
        g = (plays.groupby(["game_id", team_col, "kind"]).epa.agg(["sum", "count"])
             .unstack("kind").fillna(0))
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g = g.reset_index().rename(columns={team_col: "team"}).merge(order, on="game_id")
        g = g.sort_values(["team", "game_date"])
        for kind in ["pass", "run"]:
            s = g.groupby("team")[f"sum_{kind}"].transform(
                lambda x: x.shift(1).rolling(ROLL_GAMES, min_periods=3).sum())
            c = g.groupby("team")[f"count_{kind}"].transform(
                lambda x: x.shift(1).rolling(ROLL_GAMES, min_periods=3).sum())
            g[f"{side}_{kind}_epa"] = s / c
        out.append(g[["game_id", "team", f"{side}_pass_epa", f"{side}_run_epa"]])
    return out[0], out[1]


def referee_flag_rate(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each referee crew's flags per game over its previous games (prior games only).

    ref_flags_per_game: all accepted penalties, previous 16 games.
    crew_*: specific calls per game, previous 32 games, shrunk toward the league average so a
    crew with few games isn't judged on a handful of flags.
    """
    off = pd.read_parquet("data/officials.parquet")
    refs = off[off.position == "Referee"][["game_id", "official_name"]].drop_duplicates("game_id")
    reg = pbp[pbp.season_type == "REG"]
    agg = {"flags": ("penalty", "sum"), "game_date": ("game_date", "first")}
    agg.update({k: ("penalty_type", lambda s, v=v: (s == v).sum()) for k, v in CREW_FLAGS.items()})
    flags = reg.groupby("game_id").agg(**agg)
    r = refs.merge(flags.reset_index(), on="game_id").sort_values(["official_name", "game_date"])
    by = r.groupby("official_name")
    r["ref_flags_per_game"] = by.flags.transform(lambda x: x.shift(1).rolling(16, min_periods=4).mean())
    for k in CREW_FLAGS:
        mu = r[k].mean()
        s = by[k].transform(lambda x: x.shift(1).rolling(CREW_GAMES, min_periods=1).sum()).fillna(0)
        n = by[k].transform(lambda x: x.shift(1).rolling(CREW_GAMES, min_periods=1).count()).fillna(0)
        r[k] = (s + CREW_SHRINK * mu) / (n + CREW_SHRINK)
    return r[["game_id", "official_name", "ref_flags_per_game"] + list(CREW_FLAGS)]


def personnel_code(s: pd.Series) -> pd.Series:
    """'1 RB, 1 TE, 3 WR' -> '11' (the standard RB+TE shorthand)."""
    rb = s.str.extract(r"(\d) RB")[0].fillna("0")
    te = s.str.extract(r"(\d) TE")[0].fillna("0")
    code = rb + te
    return code.where(s.notna(), "unk")


def build() -> pd.DataFrame:
    p, pbp = load_plays()
    off_str, def_str = team_strength(pbp)
    p = p.merge(off_str.rename(columns={"team": "posteam"}), on=["game_id", "posteam"], how="left")
    p = p.merge(def_str.rename(columns={"team": "defteam"}), on=["game_id", "defteam"], how="left")
    p = p.merge(referee_flag_rate(pbp), on="game_id", how="left")
    pf = pd.read_parquet("data/player_feats.parquet").drop(columns=["qb_id"])
    p = p.merge(pf, on=["game_id", "play_id"], how="left")

    p["off_personnel"] = personnel_code(p.offense_personnel)
    p["def_box"] = p.defenders_in_box
    p["is_home"] = (p.posteam == p.home_team).astype(int)
    p["dome"] = p.roof.isin(["dome", "closed"]).astype(int)
    p["wind"] = p.wind.fillna(0)
    p["success"] = (p.epa > 0).astype(int)
    return p


FEATURES = [
    "down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining",
    "half_seconds_remaining", "qtr", "wp", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "off_personnel", "def_box",
    "off_pass_epa", "off_run_epa", "def_pass_epa", "def_run_epa",
    "ref_flags_per_game", "is_home", "dome", "wind", "spread_line",
    # players on the field (src/players.py)
    "qb_rating", "rb_rating", "rec_rating", "ol_starters", "def_starters",
    # referee crew tendencies
    "crew_dpi", "crew_def_hold", "crew_off_hold", "crew_roughing",
]
OLD_FEATURES = [f for f in FEATURES if not f.startswith(("qb_", "rb_", "rec_", "ol_", "def_starters", "crew_"))]
CATEGORICAL = ["off_personnel"]
MODEL_LAST_SEASON = 2025   # last season with participation data (personnel, box, players on field)

if __name__ == "__main__":
    df = build()
    keep = FEATURES + ["is_pass", "epa", "success", "drew_flag", "wpa", "season", "week", "game_id", "play_id",
                       "posteam", "defteam", "official_name", "desc"]
    # Models train and test on seasons with full "who was on the field" data (through 2025).
    # The current season still feeds team strength, crews and ratings for live use (plays_all).
    df[keep].to_parquet("data/plays_all.parquet")
    df = df[df.season <= MODEL_LAST_SEASON]
    df[keep].to_parquet("data/plays.parquet")
    print(f"{len(df):,} plays for modeling | pass rate {df.is_pass.mean():.1%}")
    print(df[FEATURES].isna().mean().sort_values(ascending=False).head(8).round(3))
