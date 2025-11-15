"""
cgyro_parser.py

Simple parser for CGYRO-style input files (input.cgyro).
Parses lines of the form KEY = VALUE and returns a dict.
Also provides helpers to get magnetic shear and base KY.
"""

import re


def parse_input_cgyro(path):
    """Parse a CGYRO input file (input.cgyro) into a dict."""
    params = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line == "...":
                continue
            if "=" not in line:
                continue

            key, val = line.split("=", 1)
            key = key.strip().upper()
            val = val.strip()

            # Strip trailing comments
            if "#" in val:
                val = val.split("#", 1)[0].strip()
            if not val:
                continue

            # Handle Fortran-like D exponents
            val_clean = val.replace("D", "E")

            # Try int, then float, else string
            parsed = val_clean
            try:
                if re.match(r"^[+-]?\d+$", val_clean):
                    parsed = int(val_clean)
                else:
                    parsed = float(val_clean)
            except ValueError:
                parsed = val  # leave as string

            params[key] = parsed

    return params


def get_magnetic_shear(params):
    """Extract magnetic shear from parsed parameters."""
    for k in ("SHAT", "SHAT0", "S", "SHEAR"):
        if k in params:
            return float(params[k])
    raise KeyError("Could not find magnetic shear (SHAT/SHAT0/S/SHEAR) in input.cgyro")


def get_base_ky(params):
    """Extract base binormal wavenumber KY from parsed parameters."""
    for k in ("KY", "KY0", "KY_MIN"):
        if k in params:
            return float(params[k])
    raise KeyError("Could not find KY base mode (KY/KY0/KY_MIN) in input.cgyro")
