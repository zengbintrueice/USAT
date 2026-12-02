"""Per-run provenance manifest.

Every experiment writes one JSON record next to its results, so that a number
in a table can be traced back to the exact code, configuration and command that
produced it.  The project has no version control history, and several earlier
result sets were produced by ad-hoc scripts that were never saved; this module
is the fix for that, not a nicety.

What is recorded
----------------
- timestamp, host, Python and package versions
- the full command line and every experiment-relevant environment variable
- SHA-256 of the simulation code (``src/``), the drivers (``experiments/``),
  the configs (``config/``) and the mask data actually read
- optionally a zip snapshot of code + configs, so a run stays reconstructible
  even after the working tree moves on

Usage
-----
    from src.utils.provenance import write_manifest
    write_manifest(out_dir, "fig2_traces", note="belief traces for fig:belief")

The function never raises: provenance must not be able to kill a long run.
"""
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Environment variables that change what an experiment computes.  Unlisted
# variables are omitted on purpose: HOME, PATH and the like carry no evidence.
ENV_PREFIXES = (
    "SCEN", "PRIOR_", "ADD_", "WIND_", "SCALE_RUN", "HORIZON", "SEED0",
    "MATRIX", "SWEEP", "ONLY_ADD", "METHODS", "VMAX", "OUT_CSV", "TEMPLATE_",
    "CENTER_PRIOR", "START_AT_REPORT", "DRIFT_", "OFFSET_", "S1_", "S2_",
    "USV_CONFIG", "FLOW_", "MIN_", "RESERVE", "SHEAR",
)

CODE_DIRS = ("src", "experiments", "config")
DATA_FILES = (
    os.path.join("data", "real", "mask_fields.npz"),
    os.path.join("data", "real", "mask_fields_scale.npz"),
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_tree(rel_dir):
    """Map relative path -> sha256 for every tracked file under one directory."""
    out = {}
    base = os.path.join(ROOT, rel_dir)
    for dirpath, _, files in os.walk(base):
        for name in sorted(files):
            if name.endswith((".py", ".yaml", ".yml")):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, ROOT).replace("\\", "/")
                out[rel] = _sha256(full)
    return out


def _env_record():
    return {k: os.environ[k] for k in sorted(os.environ)
            if k.startswith(ENV_PREFIXES)}


def _git_state():
    """Commit id when the project is under git; None otherwise."""
    try:
        cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
        if cp.returncode == 0:
            return cp.stdout.strip()
    except Exception:
        pass
    return None


def _snapshot(out_dir, tag):
    """Zip the simulation code and configs next to the results."""
    path = os.path.join(out_dir, f"code_snapshot_{tag}.zip")
    try:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in CODE_DIRS:
                base = os.path.join(ROOT, rel)
                for dirpath, _, files in os.walk(base):
                    for name in sorted(files):
                        if name.endswith((".py", ".yaml", ".yml")):
                            full = os.path.join(dirpath, name)
                            z.write(full, os.path.relpath(full, ROOT))
            z.write(os.path.join(ROOT, "requirements.txt"), "requirements.txt")
        return path
    except Exception:
        return None


def write_manifest(out_dir, name, note="", snapshot=True, extra=None):
    """Write ``manifest_<name>.json`` (and a code zip) into ``out_dir``."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        code = {}
        for rel in CODE_DIRS:
            code.update(_hash_tree(rel))
        data = {}
        for rel in DATA_FILES:
            full = os.path.join(ROOT, rel)
            if os.path.exists(full):
                data[rel] = _sha256(full)
        digest = hashlib.sha256(
            "".join(code[k] for k in sorted(code)).encode()).hexdigest()[:16]

        rec = {
            "name": name,
            "note": note,
            "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "root": ROOT,
            "git_commit": _git_state(),
            "code_digest": digest,
            "command": sys.argv,
            "cwd": os.getcwd(),
            "host": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "packages": _packages(),
            "env": _env_record(),
            "code_sha256": code,
            "data_sha256": data,
            "extra": extra or {},
        }
        if snapshot:
            z = _snapshot(out_dir, name)
            if z:
                rec["code_snapshot"] = os.path.basename(z)
        path = os.path.join(out_dir, f"manifest_{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print(f"manifest -> {path} (code {digest})")
        return path
    except Exception as exc:                      # provenance must not kill a run
        print(f"manifest skipped: {exc}")
        return None


def _packages():
    out = {}
    for mod in ("numpy", "pandas", "scipy", "matplotlib", "netCDF4", "rasterio"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def compare_manifests(a, b):
    """Print which code or data files differ between two manifests."""
    ma = json.load(open(a, encoding="utf-8")) if isinstance(a, str) else a
    mb = json.load(open(b, encoding="utf-8")) if isinstance(b, str) else b
    for key in ("code_sha256", "data_sha256", "env"):
        sa, sb = ma.get(key, {}), mb.get(key, {})
        diff = [k for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)]
        print(f"{key}: {len(diff)} differing")
        for k in diff:
            print(f"  {k}: {sa.get(k)} != {sb.get(k)}")


if __name__ == "__main__":
    print(json.dumps({"root": ROOT, "code_digest":
                      hashlib.sha256("".join(
                          _hash_tree("src")[k] for k in sorted(_hash_tree("src"))
                      ).encode()).hexdigest()[:16]}, indent=1))
