"""Patch the scatter charts of an already-unzipped AutoInsight_PBIP project in place.
Run from anywhere:  python fix_scatter.py "C:\\path\\to\\AutoInsight_PBIP"
"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("AutoInsight_PBIP")
files = list(root.rglob("visual.json"))
if not files:
    sys.exit(f"No visual.json files found under {root.resolve()}")
patched = 0
for f in files:
    d = json.loads(f.read_text(encoding="utf-8"))
    v = d.get("visual", {})
    if v.get("visualType") != "scatterChart":
        continue
    for role in ("X", "Y"):
        for p in v["query"]["queryState"][role]["projections"]:
            fld = p["field"]
            if "Column" in fld:  # raw column -> Sum aggregation
                t = fld["Column"]["Expression"]["SourceRef"]["Entity"]
                c = fld["Column"]["Property"]
                p["field"] = {"Aggregation": {"Expression": fld, "Function": 0}}
                p["queryRef"] = f"Sum({t}.{c})"
                p["nativeQueryRef"] = f"Sum of {c}"
                patched += 1
    f.write_text(json.dumps(d, indent=2), encoding="utf-8")
print(f"Patched {patched} fields in scatter charts.")
