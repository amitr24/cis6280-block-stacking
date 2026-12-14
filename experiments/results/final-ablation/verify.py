"""Check the Experiment A export from this directory with Python 3."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
report = json.loads((root / "report.json").read_text())
expected = {(s,p) for s in report["scenes"] for p in (0,2,3)}
assert report["seeds"] == [0,2,3] and len(expected) == 300
results = report["results"]
assert len(results) == 9 and results.keys() == report["configs"].keys()
rows = {name:{} for name in results}
with (root / "results.csv").open(newline="") as stream:
    for r in csv.DictReader(stream):
        table = rows[r["planner"]]
        key = int(r["scene"]), int(r["seed"])
        peak, time = int(r["peak"]), float(r["agent_s"])
        assert key not in table and key in expected
        assert 0 <= peak <= 4 and math.isfinite(time) and time > 0 and r["source"]
        table[key] = peak,time
assert all(d.keys()==expected for d in rows.values())

for name, d in rows.items():
    v = results[name]
    peaks, times = zip(*d.values())
    reached = [sum(x>=i for x in peaks) for i in range(5)]
    assert v["reached"] == reached and v["n"] == 300
    assert math.isclose(v["mean"], mean(peaks))
    assert v["conversion"] == [reached[i+1]/reached[i] if reached[i] else None for i in (1,2)]
    for field, ref in [("paired", v["reference"]), ("vs_ta", "baseline"), ("vs_top2","alpha50_grad_release_c128")]:
        target = rows[ref]
        paired = v[field]
        assert paired["paired_scenes"] == 100
        delta = mean(d[k][0]-target[k][0] for k in expected)
        assert math.isclose(delta,paired["delta"],abs_tol=1e-10)
        assert math.isclose(mean(times)/mean(t for _,t in target.values()),paired["ratio"])
    print(name, round(mean(peaks),4), reached, round(v["vs_ta"]["ratio"],4),v["reference"],v["paired"]["delta"],v["paired"]["ci95"])
