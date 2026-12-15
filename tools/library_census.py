#!/usr/bin/env python3
"""Which design points of a library plan are built, and which built objects belong to which design point.

    python tools/library_census.py data/library/nonmesa_20261020.json --stars /Lab_NAS/data/njm/synthstar/stars \
        --out data/library/nonmesa_20261020_built.csv

An object's name is a hash of its exact definition (tools/nonmesa_grid.py item()), so a plan regenerated on another
machine can give the same design point a different name when a value differs in its last binary digit. Objects are
therefore matched to design points by name first, else by equal text keys and numbers equal to REL_TOL. One row per
built object (relation: same name / last-digit twin / second build of a design point already matched) and one per
design point with no object (relation: not built).
"""
import argparse
import csv
import json
import tomllib
from collections import defaultdict
from pathlib import Path

REL_TOL = 1e-12


def same_point(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        if k == "name":
            continue
        x, y = a[k], b[k]
        if isinstance(x, float) or isinstance(y, float):
            if not abs(x - y) <= REL_TOL * max(abs(x), abs(y)):
                return False
        elif x != y:
            return False
    return True


def census(plan_path, stars):
    jobs = json.loads(Path(plan_path).read_text())["jobs"]
    plan = {j["definition"]["name"]: (i, j) for i, j in enumerate(jobs)}
    prefix = {n.rsplit("_", 1)[0] + "_" for n in plan}
    by_family = defaultdict(list)
    for i, j in plan.values():
        by_family[j["family"]].append(j["definition"])
    objects = []
    for star_toml in sorted(Path(stars).glob("*/star.toml")):
        d = tomllib.loads(star_toml.read_text())["star"]
        if any(d["name"].startswith(p) for p in prefix):
            meta = star_toml.with_name("meta.json")
            objects.append((d, json.loads(meta.read_text()).get("built", "") if meta.exists() else ""))
    objects.sort(key=lambda o: o[0]["name"] not in plan)  # same-name objects claim their design point first
    rows, matched = [], set()
    for d, built in objects:
        twin = d["name"] if d["name"] in plan else next(
            (p["name"] for f in by_family.values() for p in f if same_point(d, p)), "")
        relation = "same name" if twin == d["name"] else "last-digit twin" if twin else "not in plan"
        if twin and twin in matched:
            relation = "second build of a matched design point"
        matched.add(twin)
        rows.append(dict(name=d["name"], design_point=twin, plan_index=plan[twin][0] if twin else "",
                         family=plan[twin][1]["family"] if twin else "", relation=relation, built=built))
    for name, (i, j) in plan.items():
        if name not in matched:
            rows.append(dict(name="", design_point=name, plan_index=i, family=j["family"], relation="not built",
                             built=""))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan")
    p.add_argument("--stars", default=Path(__file__).resolve().parents[1] / "stars")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = census(a.plan, a.stars)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r["family"]][r["relation"]] += 1
    for fam, c in sorted(counts.items()):
        print(f"{fam:18s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
