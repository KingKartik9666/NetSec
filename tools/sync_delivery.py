"""Copy an explicit, reviewed allowlist of workspace paths into the source-delivery checkout.

The project root is a research workspace, not a Git repository. Source is delivered through the separate
checkout ``artifacts/github_delivery/NetSec``; the workspace must never be synced into it wholesale. This tool
copies only the paths listed in ``tools/delivery_paths.txt`` (or ``--allowlist``) and refuses anything else.

Rules (any violation stops the run before a single byte is written):

* a requested path must be an allowlisted file or lie under an allowlisted directory (entries ending in "/");
* nothing under the top-level ``artifacts/``, ``data/``, ``dataset/``, ``external/`` or ``.tools/``, and no
  ``target/``, ``.git``, ``.venv`` or ``node_modules`` component anywhere;
* no model, data, binary, log or secret files (``.gguf``, ``.ubj``, ``.npz``, ``.csv``, ``.exe``, ``.env`` ...);
* no file over 5 MB and no symbolic links;
* the destination must be a Git checkout (it has ``.git``).

``__pycache__``/``.pyc`` noise, and ``target/`` or ``node_modules/`` folders met while walking an allowlisted
directory, are skipped and reported. Files that exist in the checkout under an allowlisted directory but no
longer exist in the workspace are reported as stale and never deleted (remove them with ``git rm``).

Line endings: when a text file already exists in the checkout and uses one line ending throughout, the
workspace copy is written with that line ending, so a review diff shows content changes only. New files, and
files with mixed endings, are copied byte for byte.

Nothing is staged, committed or pushed. Usage::

    .venv\\Scripts\\python.exe tools/sync_delivery.py --dry-run
    .venv\\Scripts\\python.exe tools/sync_delivery.py
    .venv\\Scripts\\python.exe tools/sync_delivery.py rust/netsec/crates/desktop/src/app.rs
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALLOWLIST = Path("tools/delivery_paths.txt")
MAX_BYTES = 5 * 1024 * 1024

# Forbidden as the first path component (workspace-level data, artifacts and tool installs).
FORBIDDEN_TOP = {"artifacts", "data", "dataset", "external", ".tools"}
# Forbidden anywhere in a path (build output, VCS and environments).
FORBIDDEN_ANYWHERE = {"target", ".git", ".venv", "venv", "node_modules"}
# Pruned quietly while walking an allowlisted directory (build output, caches).
PRUNED_DIRS = {"target", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
NOISE_SUFFIXES = {".pyc", ".pyo"}
# Models, data, binaries, logs and key material never enter the delivery repository through this tool.
FORBIDDEN_SUFFIXES = {
    ".gguf", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".joblib", ".pkl", ".pickle", ".ubj", ".npy", ".npz",
    ".parquet", ".feather", ".h5", ".hdf5", ".csv", ".pcap", ".pcapng", ".log", ".exe", ".dll", ".pdb", ".lib",
    ".bin", ".zip", ".7z", ".tar", ".gz", ".sqlite", ".db", ".pem", ".key", ".pfx", ".p12",
}
FORBIDDEN_NAMES = {"credentials.json", "settings.local.json", "id_rsa", "id_ed25519", ".netrc"}


class Refused(Exception):
    """A rule was violated; nothing is written."""


@dataclass(frozen=True)
class Entry:
    path: PurePosixPath
    directory: bool


@dataclass
class Change:
    relative: PurePosixPath
    action: str          # "add", "update", "same" or "same-eol" (differs only in line endings)
    data: bytes


def parse_entry(text: str) -> Entry:
    """A relative POSIX path; a trailing "/" marks a directory. Absolute, "..", "." and empty paths are refused."""
    raw = text.strip().replace("\\", "/")
    directory = raw.endswith("/")
    raw = raw.rstrip("/")
    if not raw or raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
        raise Refused(f"not a relative project path: {text.strip()!r}")
    path = PurePosixPath(raw)
    if any(part in ("", ".", "..") for part in raw.split("/")):
        raise Refused(f"path must not contain '.', '..' or empty parts: {text.strip()!r}")
    return Entry(path, directory)


def load_allowlist(path: Path) -> list[Entry]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.append(parse_entry(line))
    if not entries:
        raise Refused(f"allowlist is empty: {path}")
    return entries


def forbidden_reason(relative: PurePosixPath) -> str | None:
    """Why `relative` may never be delivered, or None."""
    parts = [part.lower() for part in relative.parts]   # Windows paths are case-insensitive
    if parts and parts[0] in FORBIDDEN_TOP:
        return f"under {parts[0]}/"
    for part in parts:
        if part in FORBIDDEN_ANYWHERE:
            return f"contains {part}/"
    name = parts[-1] if parts else ""
    if name in FORBIDDEN_NAMES or (name.startswith(".env") and name != ".env.example"):
        return "secret or local settings file"
    suffix = PurePosixPath(name).suffix
    if suffix in FORBIDDEN_SUFFIXES:
        return f"{suffix} files (models, data, binaries, logs, keys) are not delivered"
    if suffix in NOISE_SUFFIXES:
        return "compiled Python is not delivered"
    return None


def allowed(requested: Entry, entries: list[Entry]) -> bool:
    """True when `requested` is an allowlisted file, an allowlisted directory, or lies under one."""
    for entry in entries:
        if requested.path == entry.path:
            return True
        if entry.directory and entry.path in requested.path.parents:
            return True
    return False


def _check_file(root: Path, relative: PurePosixPath) -> None:
    reason = forbidden_reason(relative)
    if reason:
        raise Refused(f"{relative}: {reason}")
    source = root / relative
    if source.is_symlink():
        raise Refused(f"{relative}: symbolic links are not delivered")
    if not source.is_file():
        raise Refused(f"{relative}: missing in the workspace")
    size = source.stat().st_size
    if size > MAX_BYTES:
        raise Refused(f"{relative}: {size} bytes is over the 5 MB limit")


def collect(root: Path, entries: list[Entry]) -> tuple[list[PurePosixPath], list[tuple[PurePosixPath, str]]]:
    """The files to deliver and the pruned (skipped) paths. Raises Refused on the first problem."""
    files: list[PurePosixPath] = []
    skipped: list[tuple[PurePosixPath, str]] = []
    for entry in entries:
        reason = forbidden_reason(entry.path)
        if reason:
            raise Refused(f"{entry.path}: {reason}")
        if not entry.directory:
            _check_file(root, entry.path)
            files.append(entry.path)
            continue
        base = root / entry.path
        if base.is_symlink() or not base.is_dir():
            raise Refused(f"{entry.path}/: missing directory in the workspace")
        for folder, dirs, names in os.walk(base):
            here = PurePosixPath(Path(folder).relative_to(root).as_posix())
            for name in sorted(dirs):
                if name.lower() in PRUNED_DIRS:
                    skipped.append((here / name, "build output or cache folder"))
                elif (Path(folder) / name).is_symlink():
                    raise Refused(f"{here / name}: symbolic links are not delivered")
            dirs[:] = sorted(d for d in dirs if d.lower() not in PRUNED_DIRS)
            for name in sorted(names):
                relative = here / name
                if PurePosixPath(name).suffix.lower() in NOISE_SUFFIXES:
                    skipped.append((relative, "compiled Python"))
                    continue
                _check_file(root, relative)
                files.append(relative)
    return sorted(set(files), key=str), skipped


def _is_text(data: bytes) -> bool:
    if b"\0" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _with_line_endings_of(source: bytes, existing: bytes) -> bytes:
    """`source` rewritten with `existing`'s line ending when `existing` uses one style throughout (all CRLF or all
    LF). Mixed, empty or binary files are left as they are, so a second run never rewrites them again."""
    if source == existing or not (_is_text(source) and _is_text(existing)):
        return source
    crlf = existing.count(b"\r\n")
    lf = existing.count(b"\n") - crlf
    if (crlf == 0) == (lf == 0):          # no line breaks, or mixed endings: keep the workspace bytes
        return source
    unix = source.replace(b"\r\n", b"\n")
    return unix.replace(b"\n", b"\r\n") if crlf else unix


def plan(root: Path, destination: Path, files: list[PurePosixPath]) -> list[Change]:
    changes = []
    resolved = destination.resolve()
    for relative in files:
        data = (root / relative).read_bytes()
        target = destination / relative
        if target.is_symlink() or (target.exists() and resolved not in target.resolve().parents):
            raise Refused(f"{relative}: the checkout path is a link or resolves outside the checkout")
        if target.exists() and not target.is_file():
            raise Refused(f"{relative}: the checkout has a non-file at this path")
        if not target.exists():
            changes.append(Change(relative, "add", data))
            continue
        existing = target.read_bytes()
        converted = _with_line_endings_of(data, existing)
        if converted == existing:
            changes.append(Change(relative, "same" if data == existing else "same-eol", converted))
        else:
            changes.append(Change(relative, "update", converted))
    return changes


def stale(root: Path, destination: Path, entries: list[Entry]) -> list[PurePosixPath]:
    """Checkout files under allowlisted directories that no longer exist in the workspace (reported, not deleted)."""
    found = []
    for entry in entries:
        base = destination / entry.path
        if not entry.directory or not base.is_dir():
            continue
        for folder, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in PRUNED_DIRS]
            for name in names:
                relative = PurePosixPath((Path(folder) / name).relative_to(destination).as_posix())
                if PurePosixPath(name).suffix not in NOISE_SUFFIXES and not (root / relative).exists():
                    found.append(relative)
    return sorted(found, key=str)


def run(root: Path, destination: Path, allowlist: Path, requested: list[str], dry_run: bool, verbose: bool = False,
        out=None) -> int:
    out = out or sys.stdout
    root = root.resolve()
    destination = destination.resolve()
    if not (destination / ".git").exists():
        raise Refused(f"destination is not a Git checkout (no .git): {destination}")
    if destination == root or destination in root.parents:
        raise Refused("destination must not be the workspace itself or one of its parents")
    entries = load_allowlist(allowlist)
    if requested:
        wanted = [parse_entry(text) for text in requested]
        outside = [str(e.path) for e in wanted if not allowed(e, entries)]
        if outside:
            raise Refused("not in the allowlist: " + ", ".join(outside))
        selected = [Entry(e.path, (root / e.path).is_dir()) for e in wanted]
    else:
        selected = entries
    files, skipped = collect(root, selected)
    changes = plan(root, destination, files)
    gone = stale(root, destination, selected)
    for change in changes:
        if change.action in ("add", "update") or verbose:
            print(f"{change.action:<9}{change.relative}", file=out)
    for relative, reason in skipped:
        print(f"skipped  {relative} ({reason})", file=out)
    for relative in gone:
        print(f"stale    {relative} (in the checkout, not in the workspace; not deleted)", file=out)
    if not dry_run:
        for change in changes:
            if change.action in ("add", "update"):
                target = destination / change.relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(change.data)
    count = {a: sum(c.action == a for c in changes) for a in ("add", "update", "same", "same-eol")}
    print(f"{count['add']} to add, {count['update']} to update, {count['same'] + count['same-eol']} unchanged "
          f"({count['same-eol']} differ only in line endings), {len(skipped)} skipped, {len(gone)} stale; "
          + ("dry run: nothing written" if dry_run else "written to the working tree (not staged or committed)"),
          file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="Sync only these allowlisted paths (default: the whole allowlist)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change; write nothing")
    parser.add_argument("--verbose", action="store_true", help="Also list unchanged files")
    parser.add_argument("--root", type=Path, default=ROOT, help="Workspace root (default: this project)")
    parser.add_argument("--destination", type=Path, default=None,
                        help="Delivery checkout (default: <root>/artifacts/github_delivery/NetSec)")
    parser.add_argument("--allowlist", type=Path, default=None, help="Allowlist file (default: <root>/tools/delivery_paths.txt)")
    args = parser.parse_args(argv)
    root = args.root
    destination = args.destination or root / "artifacts/github_delivery/NetSec"
    allowlist = args.allowlist or root / DEFAULT_ALLOWLIST
    try:
        return run(root, destination, allowlist, args.paths, args.dry_run, args.verbose)
    except Refused as error:
        print(f"refused: {error}; nothing was written", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
