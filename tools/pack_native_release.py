"""Pack the staged native app for the online installer (NetSec-Setup.exe) and the GitHub release.

Input: the sealed package from tools/stage_native_app.py (artifacts/application/package_root).
Output, in artifacts/desktop/releases/<version>/:
  NetSec-<version>-x64.zip.001 ...   the package as one standard ZIP, split into parts below GitHub's 2 GiB limit
                                      (7-Zip opens the split set directly; `copy /b` joins it)
  payload.json                        part names, sizes and SHA-256 digests; compiled into setup.exe
  NetSec-Setup-<version>.exe          after `finish`, the installer built with that payload.json
  SHA256SUMS-<version>.txt            after `finish`, digests of every file to upload

The language model (artifacts/llm/*.gguf) is left out: the app downloads it from the language-pack release.
Nothing here downloads, trains or scores anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "artifacts/application/package_root"
RELEASES = ROOT / "artifacts/desktop/releases"
REPOSITORY = "KingKartik9666/NetSec"
PART_BYTES = 512 * 1024 * 1024
# A fixed timestamp keeps the ZIP byte-for-byte reproducible from the same package.
STAMP = (2026, 1, 1, 0, 0, 0)


def version() -> str:
    text = (ROOT / "rust/netsec/Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^\[workspace\.package\][^\[]*?^version\s*=\s*"([0-9.]+)"', text, re.M | re.S)
    if not match:
        raise SystemExit("rust/netsec/Cargo.toml has no [workspace.package] version")
    return match.group(1)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packaged_files(package: Path) -> list[Path]:
    """Every sealed file except the optional language model, in a fixed order."""
    seal = json.loads((package / "runtime_assets.json").read_text(encoding="utf-8"))
    paths = []
    for entry in seal["files"]:
        relative = Path(entry["path"])
        if relative.parent == Path("artifacts/llm") and relative.suffix == ".gguf":
            continue
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Sealed path escapes the package: {relative.as_posix()}")
        if not (package / relative).is_file():
            raise ValueError(f"Sealed file is missing from the package: {relative.as_posix()}")
        paths.append(relative)
    paths.append(Path("runtime_assets.json"))
    return sorted(set(paths), key=lambda p: p.as_posix())


def write_zip(package: Path, target: Path, level: int = 6) -> tuple[int, int]:
    """Writes the package as a ZIP; returns (file count, unpacked bytes)."""
    files = packaged_files(package)
    unpacked = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=level) as archive:
        for relative in files:
            source = package / relative
            size = source.stat().st_size
            info = zipfile.ZipInfo(relative.as_posix(), date_time=STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with source.open("rb") as reader, archive.open(info, "w", force_zip64=size >= 2**31) as writer:
                shutil.copyfileobj(reader, writer, 1 << 20)
            unpacked += size
    return len(files), unpacked


def split(archive: Path, part_bytes: int = PART_BYTES) -> list[Path]:
    """Splits `archive` into `<name>.001`, `.002`, ... and removes the whole file."""
    parts = []
    with archive.open("rb") as reader:
        index = 1
        while True:
            chunk = reader.read(part_bytes)
            if not chunk:
                break
            part = archive.with_name(f"{archive.name}.{index:03d}")
            part.write_bytes(chunk)
            parts.append(part)
            index += 1
    archive.unlink()
    return parts


def make_payload(package: Path, out: Path, app_version: str, part_bytes: int = PART_BYTES) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    name = f"NetSec-{app_version}-x64.zip"
    for stale in out.glob(f"{name}*"):
        stale.unlink()
    archive = out / name
    count, unpacked = write_zip(package, archive)
    whole, size = digest(archive), archive.stat().st_size
    parts = split(archive, part_bytes)
    payload = {
        "version": 1, "app_version": app_version, "tag": f"v{app_version}-windows", "repository": REPOSITORY,
        "archive": {"name": name, "bytes": size, "sha256": whole},
        "unpacked_bytes": unpacked, "files": count,
        "parts": [{"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in parts],
    }
    (out / "payload.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def finish(out: Path, app_version: str, setup_exe: Path) -> Path:
    """Copies the built installer next to the parts and writes SHA256SUMS for everything to upload."""
    payload = json.loads((out / "payload.json").read_text(encoding="utf-8"))
    if payload["app_version"] != app_version:
        raise SystemExit(f"payload.json is for {payload['app_version']}, not {app_version}")
    installer = out / f"NetSec-Setup-{app_version}.exe"
    shutil.copy2(setup_exe, installer)
    uploads = [installer] + [out / p["name"] for p in payload["parts"]]
    for part, recorded in zip(uploads[1:], payload["parts"]):
        if digest(part) != recorded["sha256"]:
            raise SystemExit(f"{part.name} no longer matches payload.json; run `payload` again")
    sums = out / f"SHA256SUMS-{app_version}.txt"
    sums.write_text("".join(f"{digest(p)}  {p.name}\n" for p in uploads), encoding="utf-8", newline="\n")
    return sums


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("payload", help="ZIP and split the staged package, write payload.json")
    done = sub.add_parser("finish", help="copy the built installer and write SHA256SUMS")
    done.add_argument("--setup", type=Path, default=ROOT / "rust/netsec/target/release/NetSec-Setup.exe")
    args = parser.parse_args()
    app_version = version()
    out = RELEASES / app_version
    if args.command == "payload":
        payload = make_payload(PACKAGE, out, app_version)
        print(json.dumps({"out": str(out), "parts": len(payload["parts"]), "bytes": payload["archive"]["bytes"],
                          "unpacked_bytes": payload["unpacked_bytes"], "files": payload["files"]}))
    else:
        print(finish(out, app_version, args.setup))


if __name__ == "__main__":
    main()
