"""Bayesian optimisation: suggest which compositions to test next.

A Gaussian process learns log10(conductivity) from measured compositions.
Expected improvement scores each candidate, and a simple diversity rule
picks a batch that is not just near-copies of one composition.
"""
import csv
import math
import warnings

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from config import DATA
from tools.rule_check import parse_formula

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_measurements(path=None):
    """Read rows of (formula, conductivity_S_cm). Lines starting with # are comments."""
    path = path or (DATA / "measurements.csv" if (DATA / "measurements.csv").exists()
                    else DATA / "example_measurements.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    for r in csv.DictReader(lines):
        try:
            sigma = float(r["conductivity_S_cm"])
            if sigma > 0:
                rows.append((r["formula"].strip(), sigma))
        except (KeyError, ValueError):
            continue
    return rows, path


def featurise(formulas, elements):
    """Element amounts per formula, normalised to 3 oxygens."""
    X = []
    for f in formulas:
        a = parse_formula(f)
        scale = 3.0 / a.get("O", 3.0)
        X.append([a.get(el, 0.0) * scale for el in elements])
    return np.array(X)


def expected_improvement(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-9)
    z = (mu - best - xi) / sd
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    return (mu - best - xi) * cdf + sd * pdf


def suggest_next(candidates, batch_size=8, min_distance=0.05, path=None):
    """Rank candidate formulas. Returns a list of dicts and a short note."""
    rows, used = load_measurements(path)
    if len(rows) < 3:
        return [], f"Only {len(rows)} measurements in {used.name}: need at least 3."
    known = [r[0] for r in rows]
    elements = sorted({el for f in known + list(candidates) for el in parse_formula(f) if el != "O"})
    X = featurise(known, elements)
    y = np.log10([r[1] for r in rows])

    kernel = ConstantKernel(1.0) * Matern(length_scale=0.5, nu=2.5) + WhiteKernel(1e-3)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3,
                                  random_state=0).fit(X, y)

    Xc = featurise(candidates, elements)
    mu, sd = gp.predict(Xc, return_std=True)
    ei = expected_improvement(mu, sd, y.max())

    chosen = []
    for i in np.argsort(-ei):                       # greedy, diverse batch
        if all(np.linalg.norm(Xc[i] - Xc[j]) >= min_distance for j in chosen):
            chosen.append(i)
        if len(chosen) == batch_size:
            break
    results = [{"formula": candidates[i],
                "predicted_log10_sigma": round(float(mu[i]), 2),
                "uncertainty": round(float(sd[i]), 2),
                "expected_improvement": round(float(ei[i]), 3)} for i in chosen]
    return results, f"GP trained on {len(rows)} rows from {used.name}."


if __name__ == "__main__":
    cands = ["Li0.33La0.56TiO3", "Li0.3La0.5Sr0.1TiO3", "Li0.35La0.55Ti0.95Al0.05O3",
             "Li0.4La0.53Ti0.95Nb0.05O3", "Li0.3La0.57TiO3"]
    res, note = suggest_next(cands, batch_size=3)
    print(note)
    for r in res:
        print(r)
