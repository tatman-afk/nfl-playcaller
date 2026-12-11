"""Recency weights: a season k years older than the newest one counts 0.5 ** (k / half_life)."""
import numpy as np


def weights(season, newest=None, half_life=None):
    s = np.asarray(season, dtype=float)
    if not half_life:
        return np.ones_like(s)
    newest = s.max() if newest is None else newest
    return 0.5 ** ((newest - s) / half_life)
