"""The release packer: a reproducible ZIP of the sealed package without the language model, split into parts."""
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pack_native_release", ROOT / "tools/pack_native_release.py")
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def package(root: Path) -> Path:
    files = {"bin/NetSec.exe": b"exe" * 400, "artifacts/llm/model.json": b"{}", "artifacts/llm/m.gguf": b"weights",
             "licenses/x.txt": b"licence text " * 50}
    records = []
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
        records.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "verification": "startup"})
    (root / "runtime_assets.json").write_text(json.dumps({"version": 1, "files": records}), encoding="utf-8")
    return root


def test_payload_parts_join_into_a_zip_without_the_model(tmp_path):
    pkg = package(tmp_path / "pkg")
    out = tmp_path / "out"
    payload = pack.make_payload(pkg, out, "0.7.0", part_bytes=700)
    assert payload["tag"] == "v0.7.0-windows" and payload["repository"] == "KingKartik9666/NetSec"
    assert len(payload["parts"]) >= 2 and not (out / payload["archive"]["name"]).exists()
    joined = b"".join((out / p["name"]).read_bytes() for p in payload["parts"])
    assert len(joined) == payload["archive"]["bytes"]
    assert hashlib.sha256(joined).hexdigest() == payload["archive"]["sha256"]
    for part in payload["parts"]:
        assert hashlib.sha256((out / part["name"]).read_bytes()).hexdigest() == part["sha256"]
        assert part["name"].startswith(payload["archive"]["name"] + ".")
    (tmp_path / "joined.zip").write_bytes(joined)
    with zipfile.ZipFile(tmp_path / "joined.zip") as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert "artifacts/llm/m.gguf" not in names, "the language model is a separate download"
        assert {"bin/NetSec.exe", "runtime_assets.json", "licenses/x.txt"} <= set(names)
        assert archive.read("bin/NetSec.exe") == b"exe" * 400
    assert payload["files"] == len(names)
    assert payload["unpacked_bytes"] == sum((pkg / n).stat().st_size for n in names)
    assert json.loads((out / "payload.json").read_text(encoding="utf-8")) == payload


def test_zip_is_reproducible(tmp_path):
    pkg = package(tmp_path / "pkg")
    first = pack.make_payload(pkg, tmp_path / "a", "0.7.0")
    second = pack.make_payload(pkg, tmp_path / "b", "0.7.0")
    assert first["archive"]["sha256"] == second["archive"]["sha256"]


def test_finish_writes_sums_and_rejects_changed_parts(tmp_path):
    pkg = package(tmp_path / "pkg")
    out = tmp_path / "out"
    payload = pack.make_payload(pkg, out, "0.7.0", part_bytes=700)
    setup = tmp_path / "NetSec-Setup.exe"
    setup.write_bytes(b"MZ setup")
    raw = pack.finish(out, "0.7.0", setup).read_bytes()
    assert b"\r" not in raw, "SHA256SUMS must use LF so `sha256sum -c` works on every platform"
    sums = raw.decode("utf-8").splitlines()
    assert sums[0] == f"{hashlib.sha256(b'MZ setup').hexdigest()}  NetSec-Setup-0.7.0.exe"
    assert len(sums) == 1 + len(payload["parts"])
    (out / payload["parts"][0]["name"]).write_bytes(b"changed")
    try:
        pack.finish(out, "0.7.0", setup)
    except SystemExit as error:
        assert "no longer matches" in str(error)
    else:
        raise AssertionError("a changed part must stop the release")


def test_missing_sealed_file_stops_packing(tmp_path):
    pkg = package(tmp_path / "pkg")
    (pkg / "licenses/x.txt").unlink()
    try:
        pack.make_payload(pkg, tmp_path / "out", "0.7.0")
    except ValueError as error:
        assert "licenses/x.txt" in str(error)
    else:
        raise AssertionError("a missing sealed file must stop packing")


def test_version_comes_from_the_workspace():
    assert pack.version().count(".") == 2
