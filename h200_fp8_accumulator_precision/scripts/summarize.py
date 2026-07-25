#!/usr/bin/env python3
import json, sys
from collections import defaultdict

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
groups = defaultdict(list)
for r in rows:
    if r.get("record") == "measurement":
        groups[(r["dtype"], r["case"], r["k"], r["use_fast_accum"])].append(r)
print("dtype,case,k,fast,max_abs_error,max_rel_error,rmse")
for key, vals in sorted(groups.items()):
    print(",".join(map(str, (*key,
        max(x["max_abs_error"] for x in vals),
        max(x["max_rel_error"] for x in vals),
        max(x["rmse"] for x in vals)))))

