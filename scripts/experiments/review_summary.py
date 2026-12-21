"""Compact summary of a review JSON: counts by category/action, scene segments, analysis timings.

    python scripts/experiments/review_summary.py REVIEW.json
"""
import collections
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
segs = d["segments"]
f = lambda t: f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:04.1f}"
print("status", d["status"], "segments", len(segs))
print("by category/action:")
for (c, a), n in sorted(collections.Counter((s["category"], s["action"]) for s in segs).items()):
    print(f"  {c:12s} {a:6s} {n}")
nud = [s for s in segs if s["category"] == "nudity"]
print("nudity confirmed:", sum(1 for s in nud if s.get("confirmed", True) is not False and "unconfirmed" not in s["reason"]),
      "unconfirmed:", sum(1 for s in nud if "unconfirmed" in s["reason"]))
print("scene segments:")
for s in segs:
    if s["category"] not in ("profanity", "nudity"):
        print(f"  {f(s['start'])} - {f(s['end'])} {s['action']:5s} (suggested {s.get('suggested_action')}) conf {s['confidence']}: {s['reason'][:110]}")
a = d.get("analysis", {})
print("analysis keys:", list(a.keys()))
for k, v in a.items():
    if isinstance(v, dict):
        print(" ", k, {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))})
