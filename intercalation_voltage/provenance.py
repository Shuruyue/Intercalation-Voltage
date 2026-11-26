"""Metadata written into every extension result: package versions, commit, date."""

import datetime as _dt
import importlib.metadata as _md
import platform
import subprocess

from . import paths

PACKAGES = ("numpy", "scikit-learn", "pymatgen", "chgnet", "torch", "gpaw")


def versions(chgnet_model=None, gpaw=None):
    """Installed versions of the packages behind the results; None when a package is not installed here.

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


CODE = (".py", ".sh", ".yml", ".toml", ".txt")  # code, workflows and the pinned environment


def commit():
    """HEAD of the repository and the files of code that differed from it when the result was written.

    Only code counts: results and energies written by the steps of a run change the working tree as it goes, and
    would otherwise mark every later step of a clean run as uncommitted.
    """
    try:
        head = subprocess.run(
            ["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(paths.ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "uncommitted_code_changes": None}
    changed = sorted(line[3:].strip('"') for line in status.splitlines() if line[3:].strip('"').endswith(CODE))
    return {"head": head, "uncommitted_code_changes": changed}


def now():
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
