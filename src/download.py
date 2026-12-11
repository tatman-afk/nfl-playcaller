"""Download NFL data from nflverse and save it locally. Re-run any time to get up to date:
it always pulls through the current season (plays, rosters, depth charts, injuries)."""
import nflreadpy as nfl

CURRENT = nfl.get_current_season()
SEASONS = list(range(2016, CURRENT + 1))

pbp = nfl.load_pbp(SEASONS).to_pandas()
pbp.to_parquet("data/pbp.parquet")
print(f"Saved {len(pbp):,} plays, seasons {pbp.season.min()}-{pbp.season.max()}, "
      f"latest game {pbp.game_date.max()}")

# Who was on the field (nflverse has only published this through 2025 so far)
nfl.load_participation([s for s in SEASONS if s <= 2025]).to_pandas().to_parquet("data/participation.parquet")
nfl.load_officials().to_pandas().to_parquet("data/officials.parquet")                  # referees
# play types (one season at a time: 2026's timestamps use a different time zone label)
import pandas as pd
ftn = pd.concat([nfl.load_ftn_charting([s]).to_pandas() for s in range(2022, CURRENT + 1)], ignore_index=True)
ftn.drop(columns=[c for c in ftn.columns if "date" in c or "time" in c.lower()], errors="ignore") \
    .to_parquet("data/ftn.parquet")
nfl.load_players().to_pandas()[["gsis_id", "display_name", "position", "position_group", "latest_team"]] \
    .dropna(subset=["gsis_id"]).to_parquet("data/players.parquet")                     # positions

# Current-season roster state, for the player pickers and default lineups
nfl.load_rosters_weekly([CURRENT]).to_pandas().to_parquet("data/rosters_current.parquet")
nfl.load_depth_charts([CURRENT]).to_pandas().to_parquet("data/depth_current.parquet")
nfl.load_injuries([CURRENT]).to_pandas().to_parquet("data/injuries_current.parquet")
print(f"Saved participation, officials, FTN charting, players, and {CURRENT} rosters, "
      "depth charts and injuries")
