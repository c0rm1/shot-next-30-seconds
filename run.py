"""Rebuild everything: python run.py   (data/events.csv.gz from prepare.py). About 15 minutes on a laptop CPU."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from shot.features import COLS, DATA, build, split
from shot.nn import CNN, GRU, LSTM, MLP, Transformer, predict, train

ROOT = Path(__file__).parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, PANEL, ORANGE, BLUE, GREY, INK, GREEN, PURPLE = "#0c1522", "#10223a", "#ff5a1f", "#5aa9ff", "#9aa8bd", "#e8edf5", "#3ecf8e", "#c08cff"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def ece(p, y, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[e == b].mean() - y[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))


def metrics(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)), "ece": ece(p, y)}


def main():
    X, y, m, meta = build()
    tr, va, te = split(m)
    Xf = X.reshape(len(X), -1)
    res = {"decision_points": int(len(X)), "matches": int(len(np.unique(m))), "shot_rate": float(y.mean()),
           "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "seq_len": X.shape[1], "features_per_event": X.shape[2],
           "models": {}}
    preds = {"Base rate": np.full(te.sum(), y[tr].mean())}
    # one hand-made rule: is the ball in the final third, in your possession, right now?
    last = X[te][:, -1]
    rule = 0.05 + 0.25 * (last[:, COLS.index("x")] > 2 / 3) * last[:, COLS.index("own_team")]
    preds["Rule: own ball in the final third"] = rule
    tabular = {"Logistic regression": LogisticRegression(max_iter=300, C=1.0),
               "Decision tree (depth 8)": DecisionTreeClassifier(max_depth=8, min_samples_leaf=200, random_state=0),
               "Random forest (200 trees)": RandomForestClassifier(200, max_depth=12, min_samples_leaf=50, n_jobs=-1, random_state=0, max_samples=.3),
               "Gradient boosting (XGBoost-style)": HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, random_state=0)}
    times = {}
    for name, mdl in tabular.items():
        t = time.time(); mdl.fit(Xf[tr], y[tr]); preds[name] = mdl.predict_proba(Xf[te])[:, 1]; times[name] = time.time() - t
    seq = {"MLP (flattened, 64 hidden)": MLP, "1-D CNN (kernel 3)": CNN, "LSTM (32)": LSTM, "GRU (32)": GRU, "Transformer (1 head)": Transformer}
    curves = {}
    Xd = X.astype(np.float64)
    for name, M in seq.items():
        t = time.time(); log = []
        mdl = train(M(X.shape[2], X.shape[1]), Xd[tr], y[tr], Xd[va], y[va], epochs=6, log=log)
        preds[name] = predict(mdl, Xd[te]); times[name] = time.time() - t; curves[name] = log
        if name.startswith("LSTM"):
            lstm = mdl
    for name, p in preds.items():
        res["models"][name] = {**metrics(p, y[te]), "train_seconds": round(times.get(name, 0), 1)}
    res["val_loss_by_epoch"] = curves
    best = max(res["models"].items(), key=lambda kv: kv[1]["auc"])
    res["best"] = {"model": best[0], **best[1]}

    # Boxing Day 2015, live: the LSTM's running probability in each match
    mt = pd.read_csv(DATA / "matches.csv").set_index("match")
    bd = [i for i in np.unique(m[te]) if mt.date.get(i) == "2015-12-26"]
    mtest = meta[te].assign(p=preds["LSTM (32)"], y=y[te])
    res["boxing_day"] = []
    for i in bd:
        g = mtest[mtest.match == i]
        res["boxing_day"].append({"match": f"{mt.home[i]} {mt.home_score[i]}-{mt.away_score[i]} {mt.away[i]}", "auc": float(roc_auc_score(g.y, g.p)) if g.y.nunique() > 1 else None,
                                  "peak_p": float(g.p.max())})
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    figures(res, mtest, mt, bd)
    for k, v in res["models"].items():
        print(f"{k:40s} AUC {v['auc']:.3f}  logloss {v['log_loss']:.4f}  brier {v['brier']:.4f}  ece {v['ece']:.3f}  {v['train_seconds']}s")


def figures(res, mtest, mt, bd):
    M = res["models"]; names = sorted(M, key=lambda k: M[k]["auc"])
    fig, ax = plt.subplots(figsize=(11, 6.5), facecolor=NAVY); ax.set_facecolor(NAVY)
    col = [ORANGE if any(s in n for s in ("LSTM", "GRU", "Transformer", "CNN", "MLP")) else (BLUE if "Base" not in n and "Rule" not in n else GREY) for n in names]
    ax.barh(names, [M[n]["auc"] for n in names], color=col)
    for i, n in enumerate(names):
        ax.text(M[n]["auc"] + .004, i, f"{M[n]['auc']:.3f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(.45, max(M[n]["auc"] for n in names) + .05); ax.tick_params(colors=GREY)
    [s.set_color(GREY) for s in ax.spines.values()]
    ax.set_xlabel("AUC on 40 held-out matches (including all 10 Boxing Day 2015 games)", color=GREY)
    ax.set_title("Shot in the next 30 seconds? Trees (blue) vs neural sequence models (orange)", color=INK, loc="left", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "model_auc.png", dpi=150, facecolor=NAVY); plt.close(fig)

    # one Boxing Day match timeline
    pick = max(bd, key=lambda i: mt.home_score[i] + mt.away_score[i])
    g = mtest[mtest.match == pick].sort_values(["period", "t"])
    fig, ax = plt.subplots(figsize=(13, 4.8), facecolor=NAVY); ax.set_facecolor(NAVY)
    for tm, c in ((mt.home[pick], BLUE), (mt.away[pick], ORANGE)):
        h = g[g.team == tm]; tt = (h.period - 1) * 45 + h.t / 60 - (h.period - 1) * 45 * (h.t.min() > 2700)
        tt = np.where(h.period == 1, h.t / 60, 45 + (h.t - 2700) / 60)
        ax.plot(tt, h.p, color=c, lw=1, alpha=.9, label=f"{tm} in possession")
    ev = pd.read_csv(DATA / "events.csv.gz")
    sh = ev[(ev.match == pick) & (ev.type == "Shot")]
    for r in sh.itertuples():
        tt = r.t / 60 if r.period == 1 else 45 + (r.t - 2700) / 60
        ax.axvline(tt, color=BLUE if r.team == mt.home[pick] else ORANGE, lw=.8, ls=":", alpha=.8)
    ax.set_ylim(0, 1); ax.set_xlabel("minute", color=GREY); ax.set_ylabel("P(shot within 30 s)", color=GREY)
    ax.tick_params(colors=GREY); [s.set_color(GREY) for s in ax.spines.values()]
    ax.legend(facecolor=PANEL, edgecolor=GREY, labelcolor=INK, fontsize=9, loc="upper left")
    ax.set_title(f"Boxing Day 2015, {mt.home[pick]} {mt.home_score[pick]}-{mt.away_score[pick]} {mt.away[pick]}: the LSTM's live read (dotted = actual shots)",
                 color=INK, loc="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "boxing_day_timeline.png", dpi=150, facecolor=NAVY); plt.close(fig)


if __name__ == "__main__":
    main()
