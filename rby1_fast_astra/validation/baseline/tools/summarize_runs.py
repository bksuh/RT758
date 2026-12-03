"""Per-insertion summary of fast_assembly console logs.

An insertion attempt starts at the first hover alignment line (hover-pbvs-*) after a PAIR MATCHED and ends at
DELIVERED / 'attempt failed' / mission end. Outcome:
  flush    DELIVERED seated=True and head-verify ok
  perched  DELIVERED seated=True but head-verify not ok
  lost     peg_missing_from_slot / seated=False
  timeout  mission ended during the attempt
  python3 tools/summarize_runs.py runs/ab2_s*_rp0_console.log -- runs/ab2_s*_rp1_console.log
"""
import re
import sys
from collections import Counter


def parse(path):
    ev = []
    for line in open(path, errors="ignore"):
        m = re.match(r"\[ *([0-9.]+)w +([0-9.]+)s\] +(.*)", line)
        if m:
            ev.append((float(m[1]), float(m[2]), m[3]))
    score = None
    for line in open(path, errors="ignore"):
        if line.startswith("SCORE"):
            score = int(line.split()[1].split("/")[0])
    atts, cur, shape = [], None, None
    for w, s, t in ev:
        if t.startswith("PAIR MATCHED"):
            shape = t.split(":")[1].split("(")[0].strip()
        if cur is None and re.match(r"hover-pbvs-(icp|relpose|vs)\[", t):
            cur = {"shape": shape, "t0": w, "verify": None, "recenters": 0}
        if cur is None:
            continue
        if re.match(r"recenter\d-(icp|relpose)\[0\]", t):
            cur["recenters"] += 1
        if t.startswith("head-verify"):
            cur["verify"] = "ok=True" in t
        if "peg_missing" in t or "peg lost" in t:
            cur["lost"] = True
        if t.startswith("DELIVERED") or "attempt failed" in t:
            if t.startswith("DELIVERED") and "seated=True" in t:
                cur["out"] = "flush" if cur["verify"] else "perched"
            else:
                cur["out"] = "lost"
            cur["dt"] = w - cur["t0"]
            atts.append(cur)
            cur = None
    if cur is not None:
        cur["out"], cur["dt"] = "timeout", None
        atts.append(cur)
    return score, atts


def report(paths, label):
    tot, dts, scores, rec = Counter(), [], [], 0
    for p in paths:
        score, atts = parse(p)
        scores.append(score)
        for a in atts:
            tot[a["out"]] += 1
            rec += a["recenters"]
            if a["dt"] is not None and a["out"] in ("flush", "perched"):
                dts.append(a["dt"])
        print(f"  {p.split('/')[-1]:28s} score={score} " + " ".join(f"{a['shape']}:{a['out']}" for a in atts))
    n = sum(tot.values())
    done = tot["flush"] + tot["perched"]
    print(f"{label}: runs={len(paths)} score_sum={sum(s or 0 for s in scores)} insert attempts={n} "
          f"seated={done} (flush {tot['flush']}, perched {tot['perched']}) lost={tot['lost']} timeout={tot['timeout']} "
          f"recenter cycles={rec} median wall/insert={sorted(dts)[len(dts)//2] if dts else float('nan'):.1f}s")


if __name__ == "__main__":
    args = sys.argv[1:]
    groups, cur = [], []
    for a in args:
        if a == "--":
            groups.append(cur)
            cur = []
        else:
            cur.append(a)
    groups.append(cur)
    for i, g in enumerate(groups):
        report(g, f"group{i}")
