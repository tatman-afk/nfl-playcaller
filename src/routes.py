"""Route groups. nflverse participation charts only the TARGETED receiver's route (the one the QB
threw to), not every route on the play, so we can say which route to feature, not name the full
concept (Mesh, Smash, ...)."""
import pandas as pd

# The charting changed labels in 2023 (FLAT/OUT -> QUICK OUT/DEEP OUT/SWING, HITCH -> HITCH/CURL, ...),
# so routes are grouped into what means the same thing in every season.
ROUTES = {"SLANT": "Slant", "HITCH": "Hitch/curl", "HITCH/CURL": "Hitch/curl",
          "FLAT": "Out/flat", "OUT": "Out/flat", "QUICK OUT": "Out/flat", "DEEP OUT": "Out/flat", "SWING": "Out/flat",
          "IN": "Dig", "IN/DIG": "Dig", "CROSS": "Crosser", "SHALLOW CROSS/DRAG": "Crosser",
          "ANGLE": "Angle", "TEXAS/ANGLE": "Angle", "POST": "Post", "CORNER": "Corner", "GO": "Go",
          "WHEEL": "Wheel"}
ROUTE_LIST = ["Slant", "Hitch/curl", "Out/flat", "Dig", "Crosser", "Angle", "Post", "Corner", "Go", "Wheel"]


def targeted_routes():
    p = pd.read_parquet("data/participation.parquet", columns=["nflverse_game_id", "play_id", "route"])
    p = p[p.route.isin(ROUTES)]
    return p.assign(route=p.route.map(ROUTES)).rename(columns={"nflverse_game_id": "game_id"})
