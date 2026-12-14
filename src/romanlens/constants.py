"""Physical constants used across the package."""

KAPPA_MAS_PER_MSUN = 8.144          # kappa = 4 G / (c^2 AU), in mas / M_sun
AU_KM = 1.495978707e8
KPC_AU = 2.0626480624709636e8       # 1 kpc in AU
DAYS_PER_YEAR = 365.25
SCHWARZSCHILD_KM_PER_MSUN = 2.953250   # 2 G M_sun / c^2
M_SUN_IN_M_EARTH = 332946.0487
M_SUN_IN_M_JUP = 1047.5655

# Integer labels of the classifier head.
CLASS_NONE, CLASS_SINGLE, CLASS_BINARY = 0, 1, 2
CLASS_NAMES = ("none", "single", "binary")

LENS_SINGLE_CLASSES = ("stellar", "bh", "ffp", "nearby")
LENS_CLASSES = LENS_SINGLE_CLASSES + ("binary",)
NONLENS_CLASSES = ("control", "flare", "outburst", "glitch", "variable")
ALL_SOURCE_CLASSES = NONLENS_CLASSES + LENS_CLASSES


def head_label(source_class: str) -> int:
    """Map a simulated source class to the classifier label."""
    if source_class in LENS_SINGLE_CLASSES:
        return CLASS_SINGLE
    if source_class == "binary":
        return CLASS_BINARY
    if source_class in NONLENS_CLASSES:
        return CLASS_NONE
    raise ValueError(f"unknown source class {source_class!r}")
