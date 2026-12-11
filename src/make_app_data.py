"""Write slim copies of the data the dashboard reads (data/app/), so the deployed app stays small.
Run after training, and again after src/download.py to bring rosters up to date."""
import os

import pandas as pd

from features import CREW_FLAGS, ROLL_GAMES
from players import skill_ratings

os.makedirs("data/app", exist_ok=True)
plays = pd.read_parquet("data/plays_all.parquet", columns=[
    "season", "week", "posteam", "defteam", "official_name", "ref_flags_per_game", *CREW_FLAGS,
    "ol_starters", "def_starters", "down", "ydstogo", "yardline_100", "is_pass"])
plays.to_parquet("data/app/plays.parquet")
pd.read_parquet("data/plays_concepts.parquet", columns=["down", "ydstogo", "yardline_100", "concept"]) \
    .to_parquet("data/app/plays_concepts.parquet")

pbp = pd.read_parquet("data/pbp.parquet", columns=[
    "game_id", "game_date", "season", "week", "season_type", "epa", "play_type", "qb_dropback",
    "rush_attempt", "pass_attempt", "passer_player_id", "rusher_player_id", "receiver_player_id",
    "posteam", "defteam"])
pbp["game_date"] = pd.to_datetime(pbp.game_date)
CURRENT = int(pbp.season.max())

# ---- Team strength right now: EPA/play over each team's last 10 games, INCLUDING its latest ----
reg = pbp[(pbp.season_type == "REG") & pbp.play_type.isin(["run", "pass"]) & pbp.epa.notna()]
reg = reg.assign(kind=reg.qb_dropback.map({1: "pass"}).fillna("run"))
rows = []
for side, col in [("off", "posteam"), ("def", "defteam")]:
    games = reg[[col, "game_id", "game_date"]].drop_duplicates().sort_values("game_date")
    recent = games.groupby(col).tail(ROLL_GAMES)[["game_id", col]]
    r = reg.merge(recent, on=["game_id", col])
    t = r.groupby([col, "kind"]).epa.mean().unstack()
    t.columns = [f"{side}_{k}_epa" for k in t.columns]
    rows.append(t.rename_axis("team"))
strength = pd.concat(rows, axis=1).reset_index()
strength.to_parquet("data/app/team_strength.parquet")

# ---- Rosters as of this week: who is on each team, depth chart starters, injuries ----------
ratings = {role: r.sort_values("game_date").groupby("pid").tail(1).set_index("pid")
           for role, r in skill_ratings(pbp).items()}
ros = pd.read_parquet("data/rosters_current.parquet")
# Each player's latest entry (teams on bye have no row for the newest week; trades and cuts
# show up as the newest team / status)
ros = ros.sort_values("week").drop_duplicates("gsis_id", keep="last")
ros = ros[ros.status.isin(["ACT", "RES", "INA"]) & ros.gsis_id.notna()]   # 53-man roster + reserve lists
ROLE = {"QB": "qb", "RB": "rb", "FB": "rb", "WR": "rec", "TE": "rec"}
ros = ros[ros.position.isin(ROLE)].assign(role=lambda d: d.position.map(ROLE))

depth = pd.read_parquet("data/depth_current.parquet")
depth = depth[depth.dt == depth.dt.max()]
depth = depth[depth.pos_abb.isin(ROLE) & depth.gsis_id.notna()]
depth_rank = depth.sort_values("pos_rank").drop_duplicates("gsis_id").set_index("gsis_id")
inj = pd.read_parquet("data/injuries_current.parquet")
inj = inj[inj.week == inj.groupby("team").week.transform("max")]       # each team's latest report
inj = inj.drop_duplicates("gsis_id", keep="last").set_index("gsis_id")

def injury_label(r):
    if r.status == "RES":
        return "Injured reserve"
    st = inj.report_status.get(r.gsis_id)
    if isinstance(st, str):
        return st                                   # Out / Doubtful / Questionable
    pr = inj.practice_status.get(r.gsis_id)
    if isinstance(pr, str) and pr.startswith("Did Not"):
        return "DNP in practice"
    if isinstance(pr, str) and pr.startswith("Limited"):
        return "Limited in practice"
    return ""

out = []
for _, r in ros.iterrows():
    rt = ratings[r.role]
    has = r.gsis_id in rt.index
    out.append(dict(pid=r.gsis_id, role=r.role, name=r.full_name, team=r.team, position=r.position,
                    rating=float(rt.loc[r.gsis_id, f"{r.role}_rating"]) if has else 0.0,
                    volume=float(rt.loc[r.gsis_id, f"{r.role}_volume"]) if has else 0.0,
                    depth=float(depth_rank.pos_rank.get(r.gsis_id, 99)),
                    depth_slot=float(depth_rank.pos_slot.get(r.gsis_id, 99)),
                    injury=injury_label(r)))
players = pd.DataFrame(out)
players["available"] = ~players.injury.isin(["Injured reserve", "Out", "Doubtful"])
players.to_parquet("data/app/player_ratings.parquet")
info = dict(season=CURRENT, week=int(pbp[pbp.season == CURRENT].week.max()),
            last_game=str(pbp.game_date.max().date()), roster_week=int(ros.week.max()),
            depth_chart=str(depth.dt.max())[:10], injury_week=int(inj.week.max()) if len(inj) else None)
pd.Series(info).to_json("data/app/data_info.json")
print(info)
print({f: f"{os.path.getsize('data/app/' + f) / 1e6:.1f} MB" for f in os.listdir("data/app")})
print(players.groupby("role").size().to_dict(), "| unavailable:", (~players.available).sum())
