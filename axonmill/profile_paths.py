"""Resolve strategy data from the installed wheel or the source tree."""
from pathlib import Path

PROFILES = Path(__file__).resolve().with_name("_profiles")
if not PROFILES.is_dir():
    PROFILES = PROFILES.parent.parent / "profiles"
