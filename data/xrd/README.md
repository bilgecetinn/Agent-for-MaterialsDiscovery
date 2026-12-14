# XRD data

Put your XRD patterns here: one file per sample, two columns, 2θ (degrees) and intensity.
Separators can be commas, semicolons (with decimal commas), tabs or spaces. Header lines
are skipped.

To create a synthetic test pattern (not a real measurement):

    python make_example_xrd.py

Reference phases for peak assignment are in `data/xrd_references.json`.
