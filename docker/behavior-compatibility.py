"""Build-local dependency corrections; SDK Python code and binaries stay untouched.

Upstream setup.sh upgrades websockets beyond the SDK's old exact pin and removes
its bundled packaging. LeRobot needs packaging >=24.2; Pydantic needs newer
typing_extensions. Give the tested declarations a local version and retain an
explicit receipt and valid RECORD rather than discarding requirements.
"""

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import shutil
import sysconfig
from email.parser import Parser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

SDK_VERSION = "5.1.0.0"
SDK_PATCHES = {
    "isaacsim-core": {"packaging": ("==23.0", "packaging==25.0")},
    "isaacsim-kernel": {
        "websockets": ("==12.0", "websockets==15.0.1"),
        "typing-extensions": ("==4.12.2", "typing_extensions==4.16.0"),
    },
}


def fingerprint(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + digest.decode(), str(len(data))


def patch_sdk_metadata(directory: Path, package: str, changes: dict) -> dict:
    original = (directory / "METADATA").read_bytes()
    message = Parser().parsestr(original.decode("utf-8"))
    if canonicalize_name(message["Name"]) != package or message["Version"] != SDK_VERSION:
        raise ValueError(f"Unexpected SDK distribution: {directory}")
    requires = message.get_all("Requires-Dist", [])
    corrected, applied = [], {}
    for text in requires:
        requirement = Requirement(text)
        name = canonicalize_name(requirement.name)
        if name in changes:
            expected, replacement = changes[name]
            if (str(requirement.specifier) != expected or requirement.marker is not None
                    or requirement.url or requirement.extras or name in applied):
                raise ValueError(f"Unexpected SDK requirement: {text}")
            applied[name] = {"original": text, "replacement": replacement}
            text = replacement
        corrected.append(text)
    if applied.keys() != changes.keys():
        raise ValueError(f"Missing SDK requirements: {changes.keys() - applied.keys()}")
    with (directory / "RECORD").open(newline="") as stream:
        rows = list(csv.reader(stream))
    version = SDK_VERSION + "+capx.1"
    destination = directory.with_name(directory.name.replace(SDK_VERSION, version, 1))
    if destination == directory or destination.exists():
        raise ValueError(f"Unexpected SDK metadata destination: {destination}")
    message.replace_header("Version", version)
    del message["Requires-Dist"]
    for requirement in corrected:
        message["Requires-Dist"] = requirement
    receipt = {"package": package, "original_version": SDK_VERSION, "version": version,
               "original_metadata_sha256": hashlib.sha256(original).hexdigest(),
               "requirements": applied, "sdk_code_and_binaries_modified": False}
    # Docker overlayfs can return EXDEV for a directory inherited from a lower layer.
    shutil.move(str(directory), str(destination))
    (destination / "METADATA").write_text(message.as_string(maxheaderlen=0), encoding="utf-8")
    (destination / "capx-compatibility.json").write_text(json.dumps(receipt, indent=2) + "\n")
    records = {}
    for name, digest, size in rows:
        if name.startswith(directory.name + "/"):
            name = destination.name + name[len(directory.name):]
        records[name] = (digest, size)
    for name in ("METADATA", "capx-compatibility.json"):
        records[destination.name + "/" + name] = fingerprint(destination / name)
    records[destination.name + "/RECORD"] = ("", "")
    with (destination / "RECORD").open("w", newline="") as stream:
        csv.writer(stream).writerows((name, *values) for name, values in sorted(records.items()))
    return receipt


def patch_omnigibson_source(source: Path) -> None:
    path = source / "OmniGibson/setup.py"
    text = path.read_text()
    replacements = {'version="3.9.2"': 'version="3.9.2+capx.1"',
                    '"pillow~=11.0.0"': '"pillow==11.3.0"'}
    for old in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected OmniGibson metadata: {old}")
    for old, new in replacements.items():
        text = text.replace(old, new)
    path.write_text(text)


def clean_orphaned_cffi(site: Path) -> list[dict]:
    """Conda leaves receipt-only directories that pip mistakes for installed CFFI."""
    removed = []
    for directory in site.glob("cffi-*.dist-info"):
        if directory.is_dir() and not directory.is_symlink() and not (directory / "METADATA").exists():
            removed.append({"directory": directory.name, "missing_metadata": True,
                            "receipt_files": sorted(path.name for path in directory.iterdir())})
            shutil.rmtree(directory)
    return removed


def main(source: Path) -> None:
    receipts = []
    for name, changes in SDK_PATCHES.items():
        distribution = importlib.metadata.distribution(name)
        files = [file for file in distribution.files
                 if len(file.parts) == 2 and str(file).endswith(".dist-info/METADATA")]
        if len(files) != 1:
            raise ValueError(f"Ambiguous SDK metadata: {name}")
        directory = Path(distribution.locate_file(files[0])).parent
        receipts.append(patch_sdk_metadata(directory, name, changes))
    patch_omnigibson_source(source)
    print(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--clean-cffi-receipts", action="store_true")
    args = parser.parse_args()
    if args.clean_cffi_receipts:
        removed = clean_orphaned_cffi(Path(sysconfig.get_path("purelib")))
        receipt = Path("/opt/behavior-build-records/orphaned-cffi.json")
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(removed, indent=2) + "\n")
        print(receipt.read_text())
    elif args.source is not None:
        main(args.source)
    else:
        parser.error("source or --clean-cffi-receipts is required")
