"""Hard rules that every proposed composition must pass. Plain Python, no LLM."""
import re

# One fixed oxidation state per allowed element (a simple, transparent assumption).
OXIDATION = {
    "Li": 1, "Na": 1, "K": 1,
    "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2,
    "La": 3, "Pr": 3, "Nd": 3, "Sm": 3, "Y": 3, "Al": 3, "Ga": 3, "Sc": 3,
    "Ti": 4, "Zr": 4, "Hf": 4, "Sn": 4,
    "Nb": 5, "Ta": 5,
    "W": 6, "Mo": 6,
    "O": -2,
}


def parse_formula(formula: str) -> dict:
    """'Li0.33La0.56TiO3' -> {'Li': 0.33, 'La': 0.56, 'Ti': 1.0, 'O': 3.0}. No brackets."""
    clean = formula.replace(" ", "")
    parts = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", clean)
    if not parts or "".join(e + n for e, n in parts) != clean:
        raise ValueError(f"cannot read formula '{formula}' (use e.g. Li0.33La0.56TiO3)")
    amounts = {}
    for el, num in parts:
        amounts[el] = amounts.get(el, 0) + (float(num) if num else 1.0)
    return amounts


def check(formula: str) -> dict:
    """Check one formula. Returns ok, a list of issues and the formula normalised to O3."""
    issues = []
    try:
        amounts = parse_formula(formula)
    except ValueError as err:
        return {"formula": formula, "ok": False, "issues": [str(err)]}

    unknown = [el for el in amounts if el not in OXIDATION]
    if unknown:
        issues.append(f"elements not allowed in this lab: {', '.join(unknown)}")
    if "O" not in amounts:
        return {"formula": formula, "ok": False, "issues": issues + ["no oxygen: not an oxide"]}
    if "Li" not in amounts:
        issues.append("no lithium: cannot be a Li-ion conductor")

    scale = 3.0 / amounts["O"]                       # normalise to ABO3
    norm = {el: round(n * scale, 3) for el, n in amounts.items()}
    cations = sum(n for el, n in norm.items() if el != "O")
    if not 1.5 <= cations <= 2.05:
        issues.append(f"{cations:.2f} cations per 3 O: not an ABO3 perovskite (expected about 2)")

    charge = None
    if not unknown:
        charge = sum(OXIDATION[el] * n for el, n in norm.items())
        if abs(charge) > 0.1:
            issues.append(f"not charge balanced (net charge {charge:+.2f})")

    return {"formula": formula, "ok": not issues, "issues": issues,
            "normalised": norm, "net_charge": charge}


if __name__ == "__main__":
    for f in ["Li0.33La0.56TiO3", "Li0.5La0.5TiO3", "LiNbO3", "Li0.3La0.6CoO3", "LaTiO3"]:
        print(check(f))
