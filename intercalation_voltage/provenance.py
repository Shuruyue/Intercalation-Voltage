"""Metadata written into every extension result: package versions, commit, date."""

import datetime as _dt
import importlib.metadata as _md
import platform
import subprocess

from . import paths

PACKAGES = ("numpy", "scikit-learn", "pymatgen", "chgnet", "torch", "gpaw")


def versions(chgnet_model=None, gpaw=None):
    """Installed versions of the packages the work order lists; None when a package is not installed here.

    chgnet_model: version of the CHGNet weights, when a model was loaded. gpaw: the version used in WSL, when GPAW ran
    there (the Windows environment has no GPAW).
    """
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = _md.version(p)
        except _md.PackageNotFoundError:
            out[p] = None
    out["chgnet_model"] = chgnet_model
    if gpaw is not None:
        out["gpaw"] = gpaw
    return out


def commit():
    """HEAD of the repository and whether the working tree had uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(paths.ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "uncommitted_changes": None}
    return {"head": head, "uncommitted_changes": dirty}


def now():
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
