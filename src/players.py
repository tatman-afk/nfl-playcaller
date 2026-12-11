"""Who is on the field, and how good are they? One row of player features per play.

Every rating uses only games BEFORE the play's game (no peeking at the future):
  qb_rating   - QB on the field: EPA per dropback over his previous 16 games
  rb_rating   - lead RB on the field: EPA per carry
  rec_rating  - receivers (WR/TE) on the field: average EPA per target of the top 3
  ol_starters - share of offensive linemen on the field who are regulars (played 60%+ of snaps
                in their previous 8 games). Linemen don't have individual stats, so this
                captures injuries / backups instead.
  def_starters - same for the 11 defenders.
Ratings are shrunk toward league average when a player has few attempts (a rookie with 10
carries isn't rated off those 10 carries alone). Values are relative to league average (0).
"""
import numpy as np
import pandas as pd

SHRINK = {"qb": 150, "rb": 80, "rec": 40}   # attempts of "league average" mixed in
WINDOW = 16                                  # player games used for skill ratings
SNAP_WINDOW = 8                              # player games used for regular/backup status
GROUPS = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "REC", "TE": "REC",
          "OT": "OL", "T": "OL", "G": "OL", "C": "OL", "OL": "OL"}


def skill_ratings(pbp):
    """Per player: rating after each game (rolling, shrunk), with the game date."""
    p = pbp[(pbp.season_type == "REG") & pbp.epa.notna() & pbp.play_type.isin(["pass", "run"])]
    qb = p[p.qb_dropback == 1].assign(pid=lambda d: d.passer_player_id.fillna(d.rusher_player_id))
    rb = p[(p.qb_dropback == 0) & (p.rush_attempt == 1)].assign(pid=lambda d: d.rusher_player_id)
    rec = p[(p.pass_attempt == 1) & p.receiver_player_id.notna()].assign(pid=lambda d: d.receiver_player_id)
    out = {}
    for name, d in [("qb", qb), ("rb", rb), ("rec", rec)]:
        mu = d.epa.mean()
        g = (d.dropna(subset=["pid"]).groupby(["pid", "game_id"])
             .agg(epa=("epa", "sum"), n=("epa", "size"), game_date=("game_date", "first"))
             .reset_index().sort_values(["pid", "game_date"]))
        roll = lambda s: s.groupby(g.pid).transform(lambda x: x.rolling(WINDOW, min_periods=1).sum())
        g["s"], g["c"] = roll(g.epa), roll(g.n)
        k = SHRINK[name]
        g[f"{name}_rating"] = (g.s + k * mu) / (g.c + k) - mu   # value AFTER this game
        g[f"{name}_volume"] = g.c
        out[name] = g[["pid", "game_date", f"{name}_rating", f"{name}_volume"]]
    return out


def main():
    pbp = pd.read_parquet("data/pbp.parquet", columns=[
        "game_id", "play_id", "game_date", "season_type", "epa", "play_type", "qb_dropback",
        "rush_attempt", "pass_attempt", "passer_player_id", "rusher_player_id",
        "receiver_player_id", "posteam", "defteam"])
    pbp["game_date"] = pd.to_datetime(pbp.game_date)
    games = pbp[["game_id", "game_date"]].drop_duplicates("game_id")
    pos = pd.read_parquet("data/players.parquet").set_index("gsis_id").position
    part = pd.read_parquet("data/participation.parquet",
                           columns=["nflverse_game_id", "play_id", "possession_team",
                                    "offense_players", "defense_players"])
    part = part.rename(columns={"nflverse_game_id": "game_id"}).merge(games, on="game_id")

    # Explode to one row per (play, player)
    rows = []
    for side, col in [("off", "offense_players"), ("def", "defense_players")]:
        e = part[["game_id", "play_id", "game_date", "possession_team", col]].dropna(subset=[col])
        e = e.assign(pid=e[col].str.split(";")).explode("pid").drop(columns=col)
        e = e[e.pid.str.len() > 0].assign(side=side)
        rows.append(e)
    e = pd.concat(rows, ignore_index=True)
    e["group"] = e.pid.map(pos).map(GROUPS).where(e.side == "off", "DEF")
    print(f"{len(e):,} player-snaps")

    # Regular vs backup: snap share in the player's previous SNAP_WINDOW games
    # A team's snaps on one side of the ball = plays where it was on offense (or on defense).
    key = ["game_id", "side", "possession_team"]
    team_plays = e.groupby(key).play_id.nunique().rename("team_plays")
    snaps = e.groupby(["pid", "game_date"] + key).size().rename("snaps").reset_index()
    snaps = snaps.join(team_plays, on=key).sort_values(["pid", "game_date"])
    snaps["share"] = snaps.snaps / snaps.team_plays
    snaps["prior_share"] = snaps.groupby("pid").share.transform(
        lambda x: x.shift(1).rolling(SNAP_WINDOW, min_periods=1).mean()).fillna(0)
    snaps = snaps.drop_duplicates(["pid", "game_id"])
    e = e.merge(snaps[["pid", "game_id", "prior_share"]], on=["pid", "game_id"], how="left")
    e["regular"] = (e.prior_share >= 0.6).astype(float)

    feats = pd.DataFrame(index=part.set_index(["game_id", "play_id"]).index).reset_index()
    for grp, name in [("OL", "ol_starters"), ("DEF", "def_starters")]:
        s = e[e.group == grp].groupby(["game_id", "play_id"]).regular.mean().rename(name)
        feats = feats.merge(s.reset_index(), on=["game_id", "play_id"], how="left")

    # Skill ratings, looked up as of the last game BEFORE this one
    ratings = skill_ratings(pbp)
    for name, grp in [("qb", "QB"), ("rb", "RB"), ("rec", "REC")]:
        r = ratings[name].sort_values("game_date")
        on = e[e.group == grp][["game_id", "play_id", "game_date", "pid"]].sort_values("game_date")
        on = pd.merge_asof(on, r, on="game_date", by="pid", allow_exact_matches=False)
        on[f"{name}_rating"] = on[f"{name}_rating"].fillna(0.0)   # no history -> league average
        on[f"{name}_volume"] = on[f"{name}_volume"].fillna(0)
        on = on.sort_values(f"{name}_volume", ascending=False)
        if name == "rec":   # top 3 receivers by prior targets
            agg = on.groupby(["game_id", "play_id"]).head(3).groupby(["game_id", "play_id"]).rec_rating.mean()
        else:               # the main QB / RB on the field
            agg = on.groupby(["game_id", "play_id"])[f"{name}_rating"].first()
        feats = feats.merge(agg.reset_index(), on=["game_id", "play_id"], how="left")
        if name == "qb":
            pid = on.groupby(["game_id", "play_id"]).pid.first().rename("qb_id")
            feats = feats.merge(pid.reset_index(), on=["game_id", "play_id"], how="left")

    feats.to_parquet("data/player_feats.parquet")
    print(feats.describe().T[["count", "mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    main()
