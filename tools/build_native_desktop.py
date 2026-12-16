"""Build the native NetSec Windows application (Rust + egui) from approved local assets.

Python orchestrates developer tooling only. It is never copied into the app.
Model export/training and network downloads are not performed by this command;
the Rust crates must already be in the project's cargo cache (.tools/cargo).

Output: artifacts/application/package_root (bin/NetSec.exe, the sealed runtime
resources and the VC runtime DLLs). The language model is not part of the app;
NetSec downloads it as a language pack on first launch.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
VCVARS = TOOLS / "BuildTools/VC/Auxiliary/Build/vcvars64.bat"


def msvc_environment() -> dict[str, str]:
    """The environment vcvars64.bat sets up (MSVC linker and Windows SDK), plus the project's cargo cache."""
    if not VCVARS.is_file():
        raise SystemExit(f"Visual Studio Build Tools are missing: {VCVARS}. See docs/NATIVE_APP.md.")
    # A fixed project path, passed as one Windows command line (no shell=True; cmd needs the /s quoting form).
    listing = subprocess.run(f'cmd /d /s /c ""{VCVARS}" >nul 2>nul && set"', capture_output=True, text=True, check=True).stdout
    environment = dict(line.split("=", 1) for line in listing.splitlines() if "=" in line and not line.startswith("="))
    environment["CARGO_HOME"] = str(TOOLS / "cargo")
    environment.pop("CARGO_TARGET_DIR", None)
    return environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installer", action="store_true", help="Not available yet: the native installer is pending the owner's decision")
    args = parser.parse_args()
    if args.installer:
        raise SystemExit("The native installer is not set up yet (pending the owner's choice of installer). Build without --installer.")
    cargo = Path(os.environ["USERPROFILE"]) / ".cargo/bin/cargo.exe"
    if not cargo.is_file():
        raise SystemExit("Install the pinned Rust MSVC toolchain first; see docs/NATIVE_APP.md.")
    environment = msvc_environment()

    def run(command, cwd=ROOT, env=None):
        subprocess.run([str(value) for value in command], cwd=cwd, check=True, env=env)

    # netsec-runtime stays buildable for the HTTP verification tools (tools/verify_native_app.py, red-team replay).
    run([cargo, "build", "--locked", "--offline", "--release", "-p", "netsec-desktop", "-p", "netsec-runtime"], ROOT / "rust/netsec", environment)
    run([sys.executable, ROOT / "tools/stage_native_app.py", "--seal-only"])
    run([sys.executable, ROOT / "tools/stage_native_app.py"])


if __name__ == "__main__":
    main()
