"""Create a SYNTHETIC XRD pattern to test the XRD tools (not a real measurement).

It simulates a cubic perovskite with a = 3.885 Å plus one extra impurity peak,
with noise and a background. Output: data/xrd/example_pattern.csv
"""
import math

import numpy as np

from config import DATA

rng = np.random.default_rng(0)
wl, a = 1.5406, 3.885
tt = np.arange(10, 80, 0.02)
y = 200 + 300 * np.exp(-tt / 25) + rng.normal(0, 8, tt.size)          # background + noise
heights = {1: 20, 2: 100, 3: 15, 4: 35, 5: 8, 6: 40, 8: 22, 9: 6, 10: 18}  # made-up intensities
for n, h in heights.items():
    pos = math.degrees(2 * math.asin(wl * math.sqrt(n) / (2 * a)))
    if pos < 80:
        y += 30 * h * np.exp(-0.5 * ((tt - pos) / 0.06) ** 2)
y += 30 * 12 * np.exp(-0.5 * ((tt - 27.45) / 0.06) ** 2)               # extra "impurity" peak

out = DATA / "xrd" / "example_pattern.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    f.write("# SYNTHETIC EXAMPLE PATTERN - not a real measurement\n2theta,intensity\n")
    for x, v in zip(tt, y):
        f.write(f"{x:.2f},{v:.1f}\n")
print(f"saved {out}")
