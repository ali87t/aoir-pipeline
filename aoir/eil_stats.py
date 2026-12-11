"""
eil_stats.py — Engineer Interaction Layer effort summary (R1.2).

    python -m aoir --case <name> eil-stats [--bulk 5] [--session-gap 30]

From eil/manual_edits.json (the edits replayed on every Control run) and
eil/manual_edits.log (every save made by a viewer) it reports:

  final EIL     records per operation (add_elements, remove_elements, ...) and per
                authoring tool, from each record's note:
                  crossing split    "crossing half" / "split at crossing"
                  projection split  "target half" / "split by projection"
                  viewer, single    "view add ..." / "view remove ..."
                  supports viewer   "view_bc support"
                  orientation viewer"view_orientation ..."
                  migrated script   "migrated from ..." (legacy patch scripts)
                  automatic         "elem end" (end nodes created with an added element)
  authoring     one action = one viewer save (log line). Records per action:
                  view_control  rm_elem + add (end nodes excluded)
                  view_bc       assign + delete
                  orientation   increase of the orientation total (>= 1)
                single (1 record) / few (2..bulk-1) / bulk (>= --bulk) actions;
                sessions = actions closer than --session-gap minutes; active time =
                sum of session spans (a one-action session counts 1 min).
The log keeps the full history (later deleted edits included), so the action
counts measure effort while the final EIL measures the outcome.

Writes data/logs/eil_stats.json.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime

from aoir import paths

TOOLS = [("crossing split", ("crossing half", "split at crossing")),
         ("projection split", ("target half", "split by projection")),
         ("viewer, single", ("view add", "view remove")),
         ("supports viewer", ("view_bc support",)),
         ("orientation viewer", ("view_orientation",)),
         ("migrated script", ("migrated from",)),
         ("automatic", ("elem end",))]

HDR = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]\s+(\S+)\s*(.*)$")


def tool_of(note: str) -> str:
    n = str(note or "")
    for name, keys in TOOLS:
        if any(n.startswith(k) for k in keys):
            return name
    return "other"


def parse_log(path):
    acts, orient_total = [], 0
    if not os.path.isfile(path):
        return acts
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = HDR.match(ln.rstrip())
        if not m:
            continue
        ts, kind, rest = m.groups()
        t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        kv = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", rest.split("|")[0])}
        if kind == "wrote":
            n, viewer = kv.get("rm_elem", 0) + kv.get("add", 0), "view_control"
        elif kind == "view_bc":
            n, viewer = kv.get("assign", 0) + kv.get("delete", 0), "view_bc"
        elif kind == "set_orientation":
            mt = re.search(r"total (\d+)", rest)
            tot = int(mt.group(1)) if mt else orient_total
            n, viewer = max(tot - orient_total, 1), "view_orientation"
            orient_total = tot
        else:
            n, viewer = 1, kind
        acts.append({"t": t, "viewer": viewer, "records": n})
    return acts


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eil-stats")
    ap.add_argument("--bulk", type=int, default=5, help="records per action counted as bulk")
    ap.add_argument("--session-gap", type=float, default=30.0, help="minutes")
    a = ap.parse_args(argv)

    eil_p = os.path.join(paths.CASE_DIR, "eil", "manual_edits.json")
    log_p = os.path.join(paths.CASE_DIR, "eil", "manual_edits.log")
    eil = json.load(open(eil_p, encoding="utf-8")) if os.path.isfile(eil_p) else {}

    by_op, by_tool, by_op_tool = {}, {}, {}
    for op, recs in eil.items():
        if op.startswith("_") or not isinstance(recs, list):
            continue
        by_op[op] = len(recs)
        for r in recs:
            t = tool_of(r.get("note") if isinstance(r, dict) else "") if isinstance(r, dict) else "other"
            by_tool[t] = by_tool.get(t, 0) + 1
            by_op_tool.setdefault(op, {})[t] = by_op_tool.setdefault(op, {}).get(t, 0) + 1
    n_final = sum(by_op.values())
    n_auto = by_tool.get("automatic", 0)

    acts = parse_log(log_p)
    single = sum(1 for x in acts if x["records"] <= 1)
    bulk = sum(1 for x in acts if x["records"] >= a.bulk)
    few = len(acts) - single - bulk
    per_viewer = {}
    for x in acts:
        v = per_viewer.setdefault(x["viewer"], {"actions": 0, "records": 0})
        v["actions"] += 1
        v["records"] += x["records"]
    sessions, cur = [], []
    for x in sorted(acts, key=lambda x: x["t"]):
        if cur and (x["t"] - cur[-1]["t"]).total_seconds() > a.session_gap * 60:
            sessions.append(cur)
            cur = []
        cur.append(x)
    if cur:
        sessions.append(cur)
    active_min = sum(max((s[-1]["t"] - s[0]["t"]).total_seconds() / 60, 1.0) for s in sessions)
    days = sorted({x["t"].date().isoformat() for x in acts})

    out = {"case": paths.CASE_NAME,
           "final_eil": {"records": n_final, "records_excl_automatic": n_final - n_auto,
                         "by_operation": by_op, "by_tool": by_tool, "by_operation_and_tool": by_op_tool},
           "authoring": {"actions": len(acts), "records_written": sum(x["records"] for x in acts),
                         "single": single, "few": few, "bulk": bulk, "bulk_threshold": a.bulk,
                         "records_in_bulk_actions": sum(x["records"] for x in acts if x["records"] >= a.bulk),
                         "per_viewer": per_viewer, "sessions": len(sessions),
                         "session_gap_min": a.session_gap, "active_minutes": round(active_min, 1),
                         "days": len(days),
                         "first": acts[0]["t"].isoformat() if acts else None,
                         "last": acts[-1]["t"].isoformat() if acts else None}}
    dst = os.path.join(paths.CASE_DIR, "data", "logs", "eil_stats.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)

    print(f"[eil-stats] {paths.CASE_NAME}: final EIL {n_final} records "
          f"({n_final - n_auto} excluding {n_auto} automatic end nodes)")
    for op, n in by_op.items():
        if n:
            tools = ", ".join(f"{t} {k}" for t, k in sorted(by_op_tool.get(op, {}).items(),
                                                             key=lambda kv: -kv[1]))
            print(f"   {op:16s} {n:5d}   [{tools}]")
    au = out["authoring"]
    if acts:
        print(f"\n authoring log: {au['actions']} actions (viewer saves), {au['records_written']} "
              f"records written (history, incl. later-deleted edits)")
        print(f"   single {single}, few (2-{a.bulk - 1}) {few}, bulk (>= {a.bulk}) {bulk}  -> "
              f"{au['records_in_bulk_actions']} of {au['records_written']} records came from bulk actions")
        for v, d in per_viewer.items():
            print(f"   {v:17s} {d['actions']:4d} actions  {d['records']:5d} records")
        print(f"   {len(sessions)} sessions (gap > {a.session_gap:g} min) on {len(days)} days, "
              f"active editing time ~{active_min / 60:.1f} h ({au['first'][:10]} .. {au['last'][:10]})")
    else:
        print("\n no authoring log (eil/manual_edits.log)")
    print(f"\n-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
