import csv
import errno
import importlib.util
import json
import types
from email.parser import Parser
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("behavior_compatibility", ROOT / "docker/behavior-compatibility.py")
COMPAT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPAT)


@pytest.fixture
def installed(tmp_path):
    binary = tmp_path / "sdk.so"
    binary.write_bytes(b"unchanged SDK binary")
    directory = tmp_path / "isaacsim_core-5.1.0.0.dist-info"
    directory.mkdir()
    (directory / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: isaacsim-core\nVersion: 5.1.0.0\n"
        "Requires-Dist: packaging==23.0\nRequires-Dist: numpy==1.26.0\n\nDescription\n")
    (directory / "WHEEL").write_text("Wheel-Version: 1.0\nRoot-Is-Purelib: false\n")
    with (directory / "RECORD").open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ("sdk.so", *COMPAT.fingerprint(binary)),
            (directory.name + "/METADATA", *COMPAT.fingerprint(directory / "METADATA")),
            (directory.name + "/WHEEL", *COMPAT.fingerprint(directory / "WHEEL")),
            (directory.name + "/RECORD", "", ""),
        ])
    return directory


def test_sdk_patch_is_versioned_recorded_and_preserves_code_and_other_requirements(installed):
    receipt = COMPAT.patch_sdk_metadata(installed, "isaacsim-core", COMPAT.SDK_PATCHES["isaacsim-core"])
    destination = installed.with_name("isaacsim_core-5.1.0.0+capx.1.dist-info")
    metadata = Parser().parsestr((destination / "METADATA").read_text())
    assert metadata["Version"] == "5.1.0.0+capx.1"
    assert "packaging==25.0" in metadata.get_all("Requires-Dist")
    assert "numpy==1.26.0" in metadata.get_all("Requires-Dist")
    assert receipt == json.loads((destination / "capx-compatibility.json").read_text())
    assert receipt["sdk_code_and_binaries_modified"] is False
    assert (destination.parent / "sdk.so").read_bytes() == b"unchanged SDK binary"
    assert Requirement("isaacsim-core==5.1.0.0").specifier.contains(metadata["Version"])
    with (destination / "RECORD").open(newline="") as stream:
        records = list(csv.reader(stream))
    for name, digest, size in records:
        if name.endswith("/RECORD"):
            assert (digest, size) == ("", "")
        else:
            assert COMPAT.fingerprint(destination.parent / name) == (digest, size)


@pytest.mark.parametrize("old,new", [
    ("packaging==23.0", "packaging==24.0"),
    ("Name: isaacsim-core", "Name: other"),
    ("Version: 5.1.0.0", "Version: 5.2.0.0"),
    ("Requires-Dist: packaging==23.0\n", ""),
    ("packaging==23.0", "packaging==23.0; python_version>'3.9'"),
])
def test_changed_vendor_metadata_fails_without_modification(installed, old, new):
    path = installed / "METADATA"
    path.write_text(path.read_text().replace(old, new))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        COMPAT.patch_sdk_metadata(installed, "isaacsim-core", COMPAT.SDK_PATCHES["isaacsim-core"])
    assert path.read_bytes() == before
    assert (installed.parent / "sdk.so").read_bytes() == b"unchanged SDK binary"


def test_omnigibson_patch_changes_only_pillow_requirement_and_local_version(tmp_path):
    directory = tmp_path / "OmniGibson"
    directory.mkdir()
    path = directory / "setup.py"
    path.write_text('version="3.9.2"\n"pillow~=11.0.0"\n"numpy<2"\n')
    COMPAT.patch_omnigibson_source(tmp_path)
    assert path.read_text() == 'version="3.9.2+capx.1"\n"pillow==11.3.0"\n"numpy<2"\n'


def test_sdk_patch_handles_overlayfs_cross_device_directory_move(installed, monkeypatch):
    def cross_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link")
    with monkeypatch.context() as patch:
        patch.setattr(COMPAT.shutil.os, "rename", cross_device)
        receipt = COMPAT.patch_sdk_metadata(installed, "isaacsim-core", COMPAT.SDK_PATCHES["isaacsim-core"])
    assert receipt["version"] == "5.1.0.0+capx.1"
    assert not installed.exists()
    assert (installed.parent / "sdk.so").read_bytes() == b"unchanged SDK binary"


def test_embedded_vendor_metadata_is_not_mistaken_for_the_sdk_distribution(installed, monkeypatch):
    distribution = types.SimpleNamespace(
        files=[Path(installed.name) / "METADATA", Path("sdk/vendor/example.dist-info/METADATA")],
        locate_file=lambda path: installed.parent / path)
    monkeypatch.setattr(COMPAT.importlib.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(COMPAT, "SDK_PATCHES", {"isaacsim-core": COMPAT.SDK_PATCHES["isaacsim-core"]})
    source = installed.parent / "source/OmniGibson"
    source.mkdir(parents=True)
    (source / "setup.py").write_text('version="3.9.2"\n"pillow~=11.0.0"\n')
    COMPAT.main(source.parent)
    assert installed.with_name("isaacsim_core-5.1.0.0+capx.1.dist-info").is_dir()


def test_image_checks_dependencies_and_imports_source_without_training_distribution():
    base = (ROOT / "docker/Dockerfile.behavior-base").read_text()
    backend = (ROOT / "docker/Dockerfile.env-behavior").read_text()
    assert "python /tmp/behavior-compatibility.py /behavior-src" in base
    assert "python -m pip check" in base
    assert "python -m pip check" in backend
    assert "pip install --no-deps -e ." not in backend
    assert "PYTHONPATH=/workspace/capx" in backend


def test_cffi_cleanup_removes_only_orphaned_receipts(tmp_path):
    orphan = tmp_path / "cffi-2.1.1.dist-info"
    orphan.mkdir()
    (orphan / "direct_url.json").write_text("{}")
    valid = tmp_path / "cffi-1.17.1.dist-info"
    valid.mkdir()
    (valid / "METADATA").write_text("Name: cffi\nVersion: 1.17.1\n")
    other = tmp_path / "other-1.dist-info"
    other.mkdir()
    assert COMPAT.clean_orphaned_cffi(tmp_path) == [
        {"directory": orphan.name, "missing_metadata": True, "receipt_files": ["direct_url.json"]}]
    assert valid.is_dir() and other.is_dir() and not orphan.exists()
