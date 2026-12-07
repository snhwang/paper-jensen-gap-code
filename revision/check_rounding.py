"""Print, at full precision, numbers that the text rounds at a half-way point.

Why: the provenance audit of 2026-12-07 found two printed numbers whose source prints exactly the
half-way digit, so the committed outputs cannot say which way they round:
  - Supplementary S3: the partial r of FA with age, adjusted for ln SNR, corona radiata, b=1500,
    printed "-0.27". sensitivity.txt prints -0.265.
  - Supplementary S4: the directional null's error in the corona radiata, printed "0.9" (points).
    floor_null_sim.txt prints +0.85.

How: runs a copy of each source script with more digits in its printout and with every write sent
to a temporary folder, so no committed output changes. sensitivity.py runs whole (seconds).
floor_null_sim.py runs with --sample 300 --stored, which rebuilds its report from the stored
participant-level out/floor_null_sim.csv without simulating. Both read the same local inputs as
the pipeline (config.py).

Usage:  python revision/check_rounding.py      (from the repository root)
Output: printed only.
"""
import os
import re
import runpy
import sys
import tempfile
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS))
os.chdir(ANALYSIS)
tmp = Path(tempfile.mkdtemp(prefix="check_rounding_"))


def run_patched(script, argv, edits):
    src = (ANALYSIS / script).read_text(encoding="utf-8")
    for old, new in edits:
        assert old in src, f"{script}: expected text not found: {old!r}"
        src = src.replace(old, new)
    path = tmp / script
    path.write_text(src, encoding="utf-8")
    sys.argv = [str(path)] + argv
    runpy.run_path(str(path), run_name="__main__")


# 1. sensitivity.py: SNR lines with 5 decimals, writes to the temporary folder.
run_patched("sensitivity.py", [], [
    ('from config import HCP, OUT, TABLES', f'from config import HCP, OUT\nTABLES = __import__("pathlib").Path(r"{tmp}")'),
    ('(OUT / "sensitivity.txt")', f'(__import__("pathlib").Path(r"{tmp}") / "sensitivity.txt")'),
    ('to_csv(OUT / "sensitivity.csv"', f'to_csv(__import__("pathlib").Path(r"{tmp}") / "sensitivity.csv"'),
    (':+.3f} -> "', ':+.5f} -> "'),
    ('q.male.values, q.lnSNR.values]):+.3f}"', 'q.male.values, q.lnSNR.values]):+.5f}"'),
])
for line in (tmp / "sensitivity.txt").read_text(encoding="utf-8").splitlines():
    if "b=1500:" in line and "FA" in line:
        print("S3, FA with ln SNR, b=1500:", re.search(r"FA [^,]+", line).group(0))

# 2. floor_null_sim.py --stored: the null table with 4 decimals.
run_patched("floor_null_sim.py", ["--sample", "300", "--stored"], [
    ('T.round(2).to_string()', 'T.round(4).to_string()'),
    ('(OUT / "floor_null_sim.txt")', f'(__import__("pathlib").Path(r"{tmp}") / "floor_null_sim.txt")'),
])
for line in (tmp / "floor_null_sim.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("CR_all"):
        print("S4, corona radiata row (excess_D_exact is the 6th value):", line.split())
        break
