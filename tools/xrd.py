"""XRD analysis without an LLM: read a pattern, find peaks, assign them to reference phases.

Reference phases are listed in data/xrd_references.json. Three types are supported:
- "cubic": a lattice parameter a (Å). Peak positions come from Bragg's law for a
  primitive cubic cell, and a is refined from the data. Positions only, no intensities.
- "peaks": a list of 2θ positions (and optional intensities) typed in from a
  literature or database card.
- "cif": a CIF file. Needs `pip install pymatgen`; gives positions and intensities.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

from config import DATA, ROOT

REF_FILE = DATA / "xrd_references.json"


# ---------- reading and peak finding ----------

def read_pattern(path):
    """Read a two-column file (2θ, intensity). Accepts commas, semicolons, tabs or spaces."""
    tt, inten = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line or line[0] in "#;!":
            continue
        if ";" in line:                       # European CSV: decimal comma, ; separator
            line = line.replace(",", ".").replace(";", " ")
        else:
            line = line.replace(",", " ")
        parts = line.split()
        try:
            tt.append(float(parts[0]))
            inten.append(float(parts[1]))
        except (ValueError, IndexError):
            continue                          # header line
    if len(tt) < 50:
        raise ValueError(f"{path}: found only {len(tt)} data points")
    order = np.argsort(tt)
    return np.array(tt)[order], np.array(inten)[order]


def d_spacing(two_theta, wavelength):
    return wavelength / (2 * np.sin(np.radians(np.asarray(two_theta) / 2)))


def two_theta_from_d(d, wavelength):
    s = wavelength / (2 * d)
    return math.degrees(2 * math.asin(s)) if s < 1 else None


def remove_background(y, window):
    """Subtract a slowly varying background (rolling 10th percentile, then smoothed)."""
    half = window // 2
    padded = np.pad(y, half, mode="edge")
    base = np.array([np.percentile(padded[i:i + window], 10) for i in range(len(y))])
    base = savgol_filter(base, window if window % 2 else window + 1, 2)
    return np.clip(y - base, 0, None)


def find_xrd_peaks(tt, y, wavelength, min_height=2.0, min_prominence=1.5):
    """Find peaks. Heights are % of the strongest peak after background removal."""
    step = float(np.median(np.diff(tt)))
    win = max(7, int(round(0.12 / step)) | 1)            # smoothing over about 0.12°
    smooth = savgol_filter(y, win, 3) if len(y) > win else y
    clean = remove_background(smooth, max(31, int(round(4.0 / step)) | 1))
    norm = 100 * clean / clean.max()
    idx, _ = find_peaks(norm, height=min_height, prominence=min_prominence,
                        distance=max(1, int(0.1 / step)))
    widths = peak_widths(norm, idx, rel_height=0.5)[0] * step
    return [{"two_theta": round(float(tt[i]), 3),
             "d_A": round(float(d_spacing(tt[i], wavelength)), 4),
             "intensity": round(float(norm[i]), 1),
             "fwhm_deg": round(float(w), 3)} for i, w in zip(idx, widths)]


# ---------- reference phases ----------

def cubic_lines(a, wavelength, lo, hi):
    """Bragg positions of a primitive cubic cell: one line per h²+k²+l²."""
    lines, seen = [], set()
    for h in range(0, 8):
        for k in range(0, h + 1):
            for l in range(0, k + 1):
                n = h * h + k * k + l * l
                if n == 0 or n in seen:
                    continue
                tt = two_theta_from_d(a / math.sqrt(n), wavelength)
                if tt and lo <= tt <= hi:
                    seen.add(n)
                    lines.append({"two_theta": tt, "hkl": f"{h}{k}{l}", "n": n, "rel_int": None})
    return sorted(lines, key=lambda x: x["two_theta"])


def reference_lines(phase, wavelength, lo, hi):
    kind = phase.get("type")
    if kind == "cubic":
        return cubic_lines(phase["a"], wavelength, lo, hi)
    if kind == "peaks":
        ints = phase.get("intensity") or [None] * len(phase["two_theta"])
        hkls = phase.get("hkl") or [""] * len(phase["two_theta"])
        return [{"two_theta": t, "hkl": h, "rel_int": i}
                for t, i, h in zip(phase["two_theta"], ints, hkls) if lo <= t <= hi]
    if kind == "cif":
        try:
            from pymatgen.analysis.diffraction.xrd import XRDCalculator
            from pymatgen.core import Structure
        except ImportError:
            print(f"  skipping {phase['name']}: run `pip install pymatgen` to use CIF files")
            return []
        path = ROOT / phase["path"]
        if not path.exists():
            print(f"  skipping {phase['name']}: {path} not found")
            return []
        pat = XRDCalculator(wavelength=wavelength).get_pattern(
            Structure.from_file(str(path)), two_theta_range=(lo, hi))
        return [{"two_theta": float(t), "rel_int": float(i),
                 "hkl": "".join(str(x) for x in hk[0]["hkl"])}
                for t, i, hk in zip(pat.x, pat.y, pat.hkls)]
    raise ValueError(f"unknown reference type: {kind}")


def strong_lines(lines, n=6):
    """The lines we expect to see: the strongest ones, or the first n if no intensities."""
    if lines and lines[0].get("rel_int") is not None:
        return [l for l in lines if (l["rel_int"] or 0) >= 10]
    return lines[:n]


def match(peaks, lines, tol):
    """For each experimental peak, the closest reference line within tol degrees."""
    out = {}
    for i, p in enumerate(peaks):
        best = min(lines, key=lambda l: abs(l["two_theta"] - p["two_theta"]), default=None)
        if best and abs(best["two_theta"] - p["two_theta"]) <= tol:
            out[i] = best
    return out


def refine_cubic(phase, peaks, wavelength, lo, hi, tol):
    """Scan a ±3 % to find the cell that matches most peaks, then refine a by least squares."""
    a0, best = phase["a"], (-1, 0.0, phase["a"])
    for a in np.arange(a0 * 0.97, a0 * 1.03, 0.0005):
        m = match(peaks, cubic_lines(a, wavelength, lo, hi), tol)
        score = (len(m), sum(peaks[i]["intensity"] for i in m))
        if score > best[:2]:
            best = (score[0], score[1], float(a))
    a = best[2]
    m = match(peaks, cubic_lines(a, wavelength, lo, hi), tol)
    if m:
        a = float(np.mean([peaks[i]["d_A"] * math.sqrt(l["n"]) for i, l in m.items()]))
    return round(a, 4)


# ---------- full analysis ----------

def analyse_pattern(path, refs_path=REF_FILE):
    refs = json.loads(Path(refs_path).read_text(encoding="utf-8"))
    wl, tol = refs.get("wavelength_A", 1.5406), refs.get("tolerance_deg", 0.15)
    tt, y = read_pattern(path)
    lo, hi = float(tt.min()), float(tt.max())
    peaks = find_xrd_peaks(tt, y, wl)
    if not peaks:
        return {"file": str(path), "verdict": "unclear", "peaks": [], "phases": [],
                "notes": ["no peaks found: amorphous sample or very noisy data?"]}

    phases = []
    for ph in refs["phases"]:
        ph = dict(ph)
        if ph.get("type") == "cubic":
            ph["a_refined"] = refine_cubic(ph, peaks, wl, lo, hi, tol)
            lines = cubic_lines(ph["a_refined"], wl, lo, hi)
        else:
            lines = reference_lines(ph, wl, lo, hi)
        if lines:
            phases.append((ph, lines))

    # assign each peak to the closest line of any phase
    for p in peaks:
        best = None
        for ph, lines in phases:
            for l in lines:
                diff = abs(l["two_theta"] - p["two_theta"])
                if diff <= tol and (best is None or diff < best[0]):
                    best = (diff, ph["name"], l["hkl"])
        p["phase"], p["hkl"] = (best[1], best[2]) if best else ("unassigned", "")
        p["delta_deg"] = round(best[0], 3) if best else None

    total = sum(p["intensity"] for p in peaks)
    stats = []
    for ph, lines in phases:
        expected = strong_lines(lines)
        found = [l for l in expected if any(abs(l["two_theta"] - p["two_theta"]) <= tol
                                            and p["phase"] == ph["name"] for p in peaks)]
        share = sum(p["intensity"] for p in peaks if p["phase"] == ph["name"]) / total
        s = {"name": ph["name"], "coverage": round(len(found) / max(1, len(expected)), 2),
             "intensity_share": round(share, 2), "n_peaks": sum(p["phase"] == ph["name"] for p in peaks)}
        if "a_refined" in ph:
            s.update({"a_reference": ph["a"], "a_refined": ph["a_refined"],
                      "a_change_percent": round(100 * (ph["a_refined"] / ph["a"] - 1), 2)})
        stats.append(s)
    stats.sort(key=lambda s: -s["intensity_share"])

    unassigned = [p for p in peaks if p["phase"] == "unassigned"]
    other = round(sum(p["intensity"] for p in unassigned) / total, 2)
    main = stats[0] if stats else None
    minor = [s for s in stats[1:] if s["n_peaks"] > 0]
    big_unassigned = [p for p in unassigned if p["intensity"] >= 5]
    if main and main["coverage"] >= 0.6 and not big_unassigned and not minor:
        verdict = "single-phase"
    elif main and main["coverage"] >= 0.6:
        verdict = "mixed"
    else:
        verdict = "unclear"
    notes = []
    for s in minor:
        if s["coverage"] < 0.5:
            notes.append(f"{s['name']}: only {s['n_peaks']} peak(s) match, so this phase is tentative")
    if unassigned:
        notes.append("unassigned peaks can be impurities, superstructure reflections, "
                     "Cu K-alpha2 shoulders or the sample holder")
    return {"file": Path(path).name, "wavelength_A": wl, "tolerance_deg": tol,
            "verdict": verdict, "main_phase": main["name"] if main else None,
            "unassigned_intensity_share": other, "phases": stats, "peaks": peaks, "notes": notes}


def to_markdown(r, max_peaks=20):
    lines = [f"### XRD: {r['file']}", "", f"- **Verdict:** {r['verdict']}",
             f"- **Main phase:** {r.get('main_phase')}",
             f"- **Unassigned intensity:** {round(100 * r.get('unassigned_intensity_share', 0))} %"]
    for s in r["phases"]:
        extra = (f", a = {s['a_refined']} Å (reference {s['a_reference']} Å, {s['a_change_percent']:+} %)"
                 if "a_refined" in s else "")
        lines.append(f"- {s['name']}: {s['n_peaks']} peaks, {round(100 * s['intensity_share'])} % of intensity, "
                     f"{round(100 * s['coverage'])} % of expected strong lines found{extra}")
    lines += [f"- Note: {n}" for n in r.get("notes", [])]
    lines += ["", "| 2θ (°) | d (Å) | Intensity (%) | FWHM (°) | Phase | hkl |", "|---|---|---|---|---|---|"]
    for p in r["peaks"][:max_peaks]:
        lines.append(f"| {p['two_theta']} | {p['d_A']} | {p['intensity']} | {p['fwhm_deg']} | "
                     f"{p['phase']} | {p['hkl']} |")
    return "\n".join(lines)
