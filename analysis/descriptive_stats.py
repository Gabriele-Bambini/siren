#!/usr/bin/env python3
"""Descriptive structure of the two benchmark files (counts and cluster sizes; no model outputs)."""
import importlib.util
import json
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("rag", os.path.join(root, "analysis", "run_audit_guarantee.py"))
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)

data, out = sys.argv[1], sys.argv[2]
res = {}
for name, fn in (("K562_train", rag.TRAIN_F), ("heldout", rag.HELD_F)):
    d = rag.load(os.path.join(data, fn))
    sz = d.groupby("comp").size().sort_values(ascending=False)
    block = {"pairs": int(len(d)), "elements": int(d.eid.nunique()),
             "genes": int(d.measuredGeneEnsemblId.nunique()), "clusters": int(len(sz)),
             "largest_cluster_pairs": int(sz.iloc[0]), "largest_cluster_share": float(sz.iloc[0] / len(d)),
             "singleton_clusters": int((sz == 1).sum()), "by_cell_type": {}}
    for c, g in d.groupby("CellType"):
        s = g.groupby("comp").size().sort_values(ascending=False)
        block["by_cell_type"][c] = {"pairs": int(len(g)), "clusters": int(len(s)),
                                    "largest_cluster_share": float(s.iloc[0] / len(g))}
    res[name] = block
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1)[:1500])
