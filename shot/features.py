"""Events → (sequence of the last 10 events, label: does the team in possession shoot in the next 30 seconds?)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TYPES = ["Pass", "Carry", "Ball Receipt*", "Pressure", "Dribble", "Duel", "Clearance", "Interception", "Ball Recovery",
         "Block", "Foul Committed", "Miscontrol", "Dispossessed", "Goal Keeper", "Shot", "Dribbled Past", "50/50"]
SET = {"From Corner", "From Free Kick", "From Throw In", "From Goal Kick"}
SEQ, HORIZON = 10, 30.0
COLS = [f"type_{t}" for t in TYPES] + ["own_team", "x", "y", "end_x", "end_y", "has_end", "dist_goal", "under_pressure",
                                       "set_piece", "dt"]


def build(stride=3, seed=0):
    """Returns X (n, SEQ, d), y (n,), match ids (n,) and a frame describing each decision point."""
    e = pd.read_csv(DATA / "events.csv.gz").sort_values(["match", "period", "t"], kind="stable").reset_index(drop=True)
    tix = {t: i for i, t in enumerate(TYPES)}
    Xs, ys, ms, meta = [], [], [], []
    for (mid, per), g in e.groupby(["match", "period"], sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        t = g.t.to_numpy(); team = g.team.to_numpy(); poss = g.poss_team.to_numpy()
        shot_t = {tm: g.t[(g.type == "Shot") & (g.team == tm)].to_numpy() for tm in set(team)}
        base = np.zeros((n, len(COLS)))
        base[np.arange(n), [tix[x] for x in g.type]] = 1
        x = g.x.fillna(60).to_numpy() / 120; y = g.y.fillna(40).to_numpy() / 80
        ex = g.end_x.to_numpy() / 120; ey = g.end_y.to_numpy() / 80
        has = ~np.isnan(ex)
        ex = np.where(has, ex, x); ey = np.where(has, ey, y)
        under = g.under_pressure.to_numpy(); setp = g.play_pattern.isin(SET).to_numpy().astype(float)
        for i in range(SEQ, n, stride):
            me = poss[i]
            sl = slice(i - SEQ + 1, i + 1)
            own = team[sl] == me
            F = base[sl].copy()
            xx = np.where(own, x[sl], 1 - x[sl]); yy = np.where(own, y[sl], 1 - y[sl])     # everything from the attacker's view
            exx = np.where(own, ex[sl], 1 - ex[sl]); eyy = np.where(own, ey[sl], 1 - ey[sl])
            k = len(TYPES)
            F[:, k] = own; F[:, k + 1] = xx; F[:, k + 2] = yy; F[:, k + 3] = exx; F[:, k + 4] = eyy; F[:, k + 5] = has[sl]
            F[:, k + 6] = np.hypot(1 - xx, (yy - .5) * 80 / 120); F[:, k + 7] = under[sl]; F[:, k + 8] = setp[sl]
            F[:, k + 9] = np.clip((t[i] - t[sl]) / 30, 0, 2)
            st = shot_t.get(me, np.array([]))
            label = bool(((st > t[i]) & (st <= t[i] + HORIZON)).any())
            Xs.append(F); ys.append(label); ms.append(mid)
            meta.append((mid, per, t[i], me, g.type[i], xx[-1], g.play_pattern[i]))
    X = np.stack(Xs).astype(np.float32); y = np.array(ys, float); m = np.array(ms)
    meta = pd.DataFrame(meta, columns=["match", "period", "t", "team", "type", "x", "play_pattern"])
    return X, y, m, meta


def split(m, seed=0, n_val=40, n_test=40):
    """Split by match, so no match is in two sets. The 10 Boxing Day 2015 matches are always in the test set."""
    dates = pd.read_csv(DATA / "matches.csv").set_index("match").date
    boxing = [i for i in np.unique(m) if dates.get(i) == "2015-12-26"]
    ids = np.array([i for i in np.unique(m) if i not in boxing]); rng = np.random.default_rng(seed); rng.shuffle(ids)
    te = set(boxing) | set(ids[:n_test - len(boxing)]); va = set(ids[n_test - len(boxing):n_test - len(boxing) + n_val])
    return np.array([x not in te and x not in va for x in m]), np.array([x in va for x in m]), np.array([x in te for x in m])
