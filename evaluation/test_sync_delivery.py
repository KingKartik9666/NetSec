"""Offline checks for tools/sync_delivery.py. Every test builds its own workspace and checkout under tmp_path;
nothing touches the real delivery checkout."""
from __future__ import annotations

import io
from pathlib import Path, PurePosixPath

import pytest

from tools import sync_delivery
from tools.sync_delivery import MAX_BYTES, Refused, forbidden_reason, load_allowlist, main, run


def _write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


@pytest.fixture
def layout(tmp_path):
    """A workspace with an allowlisted crate and tool, and an empty Git checkout."""
    root = tmp_path / "workspace"
    destination = tmp_path / "checkout"
    (destination / ".git").mkdir(parents=True)
    _write(root / "crates/app/src/main.rs", "fn main() {}\n")
    _write(root / "crates/app/Cargo.toml", "[package]\nname = \"app\"\n")
    _write(root / "tools/build.py", "print('build')\n")
    _write(root / "tools/secret_notes.py", "print('not allowlisted')\n")
    allowlist = _write(root / "tools/delivery_paths.txt", "# reviewed\ncrates/app/\ntools/build.py\n")
    return root, destination, allowlist


def _run(layout, *paths, dry_run=False, allowlist=None):
    root, destination, default = layout
    out = io.StringIO()
    code = run(root, destination, allowlist or default, list(paths), dry_run, out=out)
    return code, out.getvalue()


def _files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and ".git" not in p.parts}


def test_dry_run_reports_and_writes_nothing(layout):
    _, destination, _ = layout
    code, output = _run(layout, dry_run=True)
    assert code == 0
    assert "add      crates/app/src/main.rs" in output and "add      tools/build.py" in output
    assert "dry run: nothing written" in output
    assert _files(destination) == set()


def test_sync_copies_only_the_allowlist_and_is_idempotent(layout):
    root, destination, _ = layout
    code, _ = _run(layout)
    assert code == 0
    assert _files(destination) == {"crates/app/src/main.rs", "crates/app/Cargo.toml", "tools/build.py"}
    assert (destination / "crates/app/src/main.rs").read_bytes() == (root / "crates/app/src/main.rs").read_bytes()
    _write(root / "tools/build.py", "print('build 2')\n")
    code, output = _run(layout)
    assert "update   tools/build.py" in output and "0 to add, 1 to update, 2 unchanged" in output
    code, output = _run(layout)
    assert "0 to add, 0 to update, 3 unchanged" in output


def test_requested_paths_must_be_inside_the_allowlist(layout):
    _, destination, _ = layout
    with pytest.raises(Refused, match="not in the allowlist: tools/secret_notes.py"):
        _run(layout, "tools/secret_notes.py")
    with pytest.raises(Refused, match="not in the allowlist: tools"):
        _run(layout, "tools/")
    assert _files(destination) == set()
    code, output = _run(layout, "crates/app/src/main.rs")
    assert code == 0 and _files(destination) == {"crates/app/src/main.rs"}
    code, _ = _run(layout, "crates/app")          # an allowlisted directory, named without its trailing "/"
    assert code == 0 and "crates/app/Cargo.toml" in _files(destination)


@pytest.mark.parametrize("entry", ["artifacts/llm/model.json", "data/x.txt", "dataset/demo/", ".tools/wip/a.rs",
                                   "rust/netsec/target/release/NetSec.exe", "crates/app/target/", "external/HEM/",
                                   "models/m.gguf", "fixtures/m.ubj", "logs/run.log", ".env", "config/.env.local",
                                   "net/capture.pcapng", "keys/server.pem", "src/settings.local.json"])
def test_forbidden_allowlist_entries_are_refused(layout, entry):
    root, destination, _ = layout
    allowlist = _write(root / "tools/bad.txt", f"crates/app/\n{entry}\n")
    with pytest.raises(Refused):
        _run(layout, allowlist=allowlist)
    assert _files(destination) == set(), "a refused run writes nothing, not even the valid entries"


def test_forbidden_reason_keeps_source_folders_named_data():
    assert forbidden_reason(PurePosixPath("framework/data/loader.py")) is None
    assert forbidden_reason(PurePosixPath("rust/netsec/crates/runtime/src/language/testdata/a.json")) is None
    assert forbidden_reason(PurePosixPath(".env.example")) is None
    assert forbidden_reason(PurePosixPath("Artifacts/x.json")) == "under artifacts/"
    assert forbidden_reason(PurePosixPath("crates/app/TARGET/x.rs")) == "contains target/"


def test_large_file_in_an_allowlisted_folder_stops_the_whole_run(layout):
    root, destination, _ = layout
    with (root / "crates/app/assets.txt").open("wb") as stream:
        stream.truncate(MAX_BYTES + 1)
    with pytest.raises(Refused, match="over the 5 MB limit"):
        _run(layout)
    assert _files(destination) == set()


def test_model_file_in_an_allowlisted_folder_is_refused(layout):
    root, destination, _ = layout
    _write(root / "crates/app/assets/model.gguf", b"weights")
    with pytest.raises(Refused, match="model.gguf"):
        _run(layout)
    assert _files(destination) == set()


def test_build_output_and_caches_are_skipped_not_copied(layout):
    root, destination, _ = layout
    _write(root / "crates/app/target/debug/app.exe", b"MZ")
    _write(root / "crates/app/src/__pycache__/x.cpython-311.pyc", b"\0")
    _write(root / "crates/app/node_modules/pkg/index.js", "x")
    code, output = _run(layout)
    assert code == 0
    assert "skipped  crates/app/target (build output or cache folder)" in output
    assert "skipped  crates/app/src/__pycache__ (build output or cache folder)" in output
    assert _files(destination) == {"crates/app/src/main.rs", "crates/app/Cargo.toml", "tools/build.py"}


def test_existing_checkout_line_endings_are_kept(layout):
    root, destination, _ = layout
    _write(destination / "tools/build.py", b"print('build')\r\n")
    _write(destination / "crates/app/src/main.rs", b"fn old() {}\r\n")
    code, output = _run(layout)
    assert "update   crates/app/src/main.rs" in output and "update   tools/build.py" not in output
    assert "(1 differ only in line endings)" in output
    assert (destination / "crates/app/src/main.rs").read_bytes() == b"fn main() {}\r\n"
    assert (destination / "tools/build.py").read_bytes() == b"print('build')\r\n"
    # Binary files are never rewritten.
    _write(root / "crates/app/icon.dat", b"\x89PNG\r\n\x00\n")
    _write(destination / "crates/app/icon.dat", b"\r\n")
    _run(layout)
    assert (destination / "crates/app/icon.dat").read_bytes() == b"\x89PNG\r\n\x00\n"


def test_mixed_line_endings_are_copied_as_is_and_stay_unchanged(layout):
    root, destination, _ = layout
    mixed = b"fn a() {}\r\nfn b() {}\n"
    _write(root / "crates/app/src/mixed.rs", mixed)
    _run(layout)
    assert (destination / "crates/app/src/mixed.rs").read_bytes() == mixed
    code, output = _run(layout)
    assert "0 to add, 0 to update" in output, "a second run must not rewrite a mixed-ending file"
    _write(destination / "crates/app/src/mixed.rs", b"old\r\nold\n")
    _run(layout)
    assert (destination / "crates/app/src/mixed.rs").read_bytes() == mixed, "a mixed checkout file takes the workspace bytes"


def test_stale_checkout_files_are_reported_not_deleted(layout):
    _, destination, _ = layout
    _write(destination / "crates/app/src/removed.rs", "// gone from the workspace\n")
    code, output = _run(layout)
    assert "stale    crates/app/src/removed.rs" in output
    assert (destination / "crates/app/src/removed.rs").is_file()


def test_destination_must_be_a_git_checkout(layout, tmp_path):
    root, _, allowlist = layout
    with pytest.raises(Refused, match="not a Git checkout"):
        run(root, tmp_path / "elsewhere", allowlist, [], dry_run=True, out=io.StringIO())


@pytest.mark.parametrize("entry", ["../outside.py", "/etc/passwd", "C:/Windows/x.dll", "tools/./build.py", ""])
def test_entries_must_be_plain_relative_paths(entry):
    with pytest.raises(Refused):
        sync_delivery.parse_entry(entry if entry else "   ")


def test_main_returns_2_and_prints_the_refusal(layout, capsys):
    root, destination, allowlist = layout
    code = main(["--root", str(root), "--destination", str(destination), "--allowlist", str(allowlist), "tools/secret_notes.py"])
    assert code == 2
    assert "refused: not in the allowlist" in capsys.readouterr().err
    assert _files(destination) == set()


def test_project_allowlist_lists_only_existing_deliverable_paths():
    """The reviewed allowlist must parse, contain nothing forbidden, and name paths that exist here."""
    entries = load_allowlist(sync_delivery.ROOT / sync_delivery.DEFAULT_ALLOWLIST)
    for entry in entries:
        assert forbidden_reason(entry.path) is None, entry.path
        target = sync_delivery.ROOT / entry.path
        assert (target.is_dir() if entry.directory else target.is_file()), entry.path
