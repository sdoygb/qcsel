#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Print the determinant-count table (README Table 1) from bench/bench_results.json.

Usage: python examples/reproduce_tables.py
Regenerate the JSON first with: python bench/run_benchmarks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "bench" / "bench_results.json").read_text())

NAMES = {"N2_R3.0": "N$_2$, $R=3.0$ A", "C2": "C$_2$", "H2O_6-31G": "H$_2$O/6-31G"}
ORDER = ["N2_R3.0", "C2", "H2O_6-31G"]


def main():
    print("| System | PT2 | residual | exact gain | channel-dressed |")
    print("|:--|--:|--:|--:|--:|")
    for k in ORDER:
        v = DATA[k]["V_chem"]
        vals = [v["pt2"], v["res"], v["gain"], v["dress"]]
        best = min(x for x in vals if x > 0)
        cells = [f"**{x}**" if x == best else str(x) for x in vals]
        print(f"| {NAMES[k]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
