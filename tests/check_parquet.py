#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
# Read a file written by tests/parquet.rs and recompute every expected value.
import sys
import pyarrow.parquet as pq

path, row_groups = sys.argv[1], int(sys.argv[2])
pf = pq.ParquetFile(path)
assert pf.metadata.num_row_groups == row_groups, pf.metadata.num_row_groups
t = pf.read().to_pydict()
exp = {k: [] for k in ["t_ns", "v", "ok", "label", "kind", "q"]}
for b in range(row_groups):
    kinds = [["Sync", None, "Enqueue"], ["Announce", "Pdelay_Req", None], ["Sync", None, "Enqueue"]][b]
    for r in range(3):
        exp["t_ns"].append(b * 1000 + r)
        exp["v"].append(None if r == 1 else b + r / 4)
        exp["ok"].append((b + r) % 2 == 0)
        exp["label"].append(None if r == 2 else f"b{b}r{r}")
        exp["kind"].append(kinds[r])
        exp["q"].append(r * 3)
bad = [k for k in exp if t.get(k) != exp[k]]
for k in bad:
    print(f"{k}: got {t.get(k)} expected {exp[k]}")
# A second, independent reader when it is installed.
try:
    import duckdb
except ImportError:
    duckdb = None
if duckdb is not None:
    rows = duckdb.sql(f"SELECT * FROM read_parquet('{path}')").fetchall()
    got = [list(r) for r in zip(*rows)] if rows else [[] for _ in exp]
    names = [d[0] for d in duckdb.sql(f"SELECT * FROM read_parquet('{path}') LIMIT 0").description]
    for name, col in zip(names, got):
        if col != exp[name]:
            bad.append(name)
            print(f"duckdb {name}: got {col} expected {exp[name]}")
sys.exit(1 if bad else 0)
