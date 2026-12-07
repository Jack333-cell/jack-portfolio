# Radiocarbon results from a raw AMS wheel

An accelerator mass spectrometer (AMS) measured one wheel of graphite targets for radiocarbon: four OxII standards, four process blanks of different sizes and four unknowns (U1 charcoal, U2 marine shell carbonate, U3 a small bone collagen sample and U4 subfossil wood). The raw records are in `/app/data`:

- `wheel.csv` lists each wheel position with its target id, material, the mass of carbon in the target (mg C) and, for the unknowns and standards, the δ¹³C (‰ VPDB) of the material measured by IRMS on a separate split of the material.
- `standards.txt` gives the reference values of the OxII standard (NIST SRM 4990C) and describes the blanks.
- `cycles.csv` holds every measurement cycle in measurement order: the pass through the wheel, the wheel position, the cycle number, the start time and duration of the cycle (s), the mean ¹²C⁻ current (µA) and ¹³C⁻ current (nA) measured in Faraday cups during the cycle, and the number of ¹⁴C ions counted in the detector during the cycle.

All targets, standards and blanks included, went through the same combustion (or hydrolysis) and graphitisation line. That line adds the same small, unknown mass of modern carbon ($ F^{14}\mathrm{C} = 1 $) to every target whatever its size; the blank material itself is free of ¹⁴C.

For each unknown report F¹⁴C as defined by Reimer, Brown and Reimer (2004, Radiocarbon 46, 1299) and the conventional radiocarbon age in years BP as defined by Stuiver and Polach (1977, Radiocarbon 19, 355). Apply no reservoir correction to the marine shell. Report both quantities for the material of the unknown before preparation, that is, without the carbon added by the preparation line.

Deliver two files in `/app/output`:

- `analyze.py`, a program that is run as `python3 /app/output/analyze.py DATA_DIR OUT_JSON`, where `DATA_DIR` and `OUT_JSON` are absolute paths; the same file may also be run unchanged from a copy in another directory. It reads a data directory with the layout described above and writes to `OUT_JSON` a JSON object with exactly the keys `U1`, `U2`, `U3` and `U4`, each mapping to an object with exactly the keys `F14C` and `age_BP`, each a number. It must work on `/app/data` and on other wheels measured on the same spectrometer with the same wheel layout and the same materials on other days, in which U1 has F¹⁴C between 0.50 and 0.80, U2 between 0.75 and 0.92, U3 between 0.30 and 0.65 with 0.045 to 0.080 mg C, and U4 between 0.005 and 0.020, and in which the amount of added carbon, the spectrometer background, transmission and isotope fractionation differ from those of this wheel. The program runs with Python 3.12 whose only installed packages are numpy, scipy, pandas and matplotlib (with their own dependencies), without network access, and must finish within 300 seconds per run. It must not write anywhere except `OUT_JSON` and its own working directory; `HOME` holds the absolute path of that working directory and `TMPDIR` holds the absolute path of a temporary-files subdirectory inside it.
- `results.json`, the output of that program for `/app/data`.

Each reported F¹⁴C must agree with the true value within a relative 0.60 % for U1 and U2 and 2.0 % for U3, and within 0.00066 (absolute) for U4. Each reported age must agree with the true conventional age within 40 years for U1, 50 years for U2, 160 years for U3 and 400 years for U4. The deliverables must satisfy all of these requirements simultaneously; a set of deliverables that misses any one of them does not satisfy the task.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
