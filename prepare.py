"""StatsBomb open data, Premier League 2015/16 (all 380 matches) → data/events.csv.gz, one compact row per on-ball event.
Run with the path to a clone of github.com/statsbomb/open-data (data/matches/2/27.json and its events)."""
import json, sys
from pathlib import Path
import pandas as pd
SB = Path(sys.argv[1] if len(sys.argv) > 1 else "../open-data") / "data"
KEEP = ["Pass", "Carry", "Ball Receipt*", "Pressure", "Dribble", "Duel", "Clearance", "Interception", "Ball Recovery",
        "Block", "Foul Committed", "Miscontrol", "Dispossessed", "Goal Keeper", "Shot", "Dribbled Past", "50/50"]
rows = []
for m in json.load(open(SB / "matches/2/27.json")):
    mid = m["match_id"]
    for e in json.load(open(SB / f"events/{mid}.json")):
        t = e["type"]["name"]
        if t not in KEEP or e["period"] > 4:
            continue
        mm, ss = e["minute"], e["second"]
        loc = e.get("location") or [None, None]
        end = (e.get("pass") or e.get("carry") or {}).get("end_location") or [None, None]
        rows.append({"match": mid, "period": e["period"], "t": mm * 60 + ss + float(e["timestamp"][-6:]) % 1, "type": t,
                     "team": e["team"]["name"], "poss_team": e["possession_team"]["name"], "possession": e["possession"],
                     "x": loc[0], "y": loc[1], "end_x": end[0], "end_y": end[1],
                     "under_pressure": int(bool(e.get("under_pressure"))),
                     "play_pattern": e["play_pattern"]["name"],
                     "xg": (e.get("shot") or {}).get("statsbomb_xg")})
d = pd.DataFrame(rows)
pd.DataFrame([{"match": m["match_id"], "date": m["match_date"], "home": m["home_team"]["home_team_name"], "away": m["away_team"]["away_team_name"],
               "home_score": m["home_score"], "away_score": m["away_score"]} for m in json.load(open(SB / "matches/2/27.json"))]
             ).to_csv(Path(__file__).parent / "data" / "matches.csv", index=False)
d.to_csv(Path(__file__).parent / "data" / "events.csv.gz", index=False, compression="gzip")
print(len(d), "events", d.match.nunique(), "matches", (d.type == "Shot").sum(), "shots")
