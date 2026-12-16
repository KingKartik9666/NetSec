"""Developer convenience launcher for the native NetSec app; the installed app needs no Python."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    staged = ROOT / "artifacts/application/package_root/bin/NetSec.exe"
    built = ROOT / "rust/netsec/target/release/NetSec.exe"
    binary = staged if staged.is_file() else built
    if not binary.is_file():
        raise SystemExit("Build the app first: .venv\\Scripts\\python.exe tools/build_native_desktop.py (see docs/NATIVE_APP.md).")
    return subprocess.call([str(binary)], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
