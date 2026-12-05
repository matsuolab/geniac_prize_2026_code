"""Dependency guards for the CPU-only BEHAVIOR image build."""

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pin_behavior_source", ROOT / "docker/pin-behavior-source.py")
PIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIN)
MOVING = "lerobot[dataset] @ git+https://github.com/wensi-ai/lerobot@release/b1k"
CUROBO = "nvidia-curobo @ git+https://github.com/StanfordVL/curobo@78612f45cef52c3fa0298de243a54cd7ca614414"


@pytest.fixture
def source(tmp_path):
    for relative in PIN.REQUIREMENT_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    (tmp_path / "OmniGibson/setup.py").write_text(repr(MOVING) + "\n" + repr(CUROBO))
    return tmp_path


def test_pin_preserves_dataset_extra_and_existing_immutable_dependencies(source):
    PIN.pin_source(source)
    text = (source / "OmniGibson/setup.py").read_text()
    assert PIN.LEROBOT_REQUIREMENT in text
    assert CUROBO in text
    assert "release/b1k" not in text


@pytest.mark.parametrize("replacement", ["", repr(MOVING) * 2, "lerobot==0.6.2"])
def test_changed_upstream_requirement_fails_before_writing(source, replacement):
    setup = source / "OmniGibson/setup.py"
    setup.write_text(replacement)
    with pytest.raises(ValueError, match="Expected exactly one"):
        PIN.pin_source(source)
    assert setup.read_text() == replacement


@pytest.mark.parametrize("relative", PIN.REQUIREMENT_FILES)
@pytest.mark.parametrize("revision", ["main", "release/b1k", "v1.0", "abcdef0", ""])
def test_other_moving_git_dependencies_are_rejected_before_writing(source, relative, revision):
    setup = source / "OmniGibson/setup.py"
    with (source / relative).open("a") as stream:
        stream.write('\n"other @ git+https://example.org/other@' + revision + '"')
    before = setup.read_bytes()
    with pytest.raises(ValueError, match="Unpinned Git requirement"):
        PIN.pin_source(source)
    assert setup.read_bytes() == before


def test_missing_upstream_metadata_fails_before_writing(source):
    setup = source / "OmniGibson/setup.py"
    before = setup.read_bytes()
    (source / "joylo/pyproject.toml").unlink()
    with pytest.raises(FileNotFoundError):
        PIN.pin_source(source)
    assert setup.read_bytes() == before


def test_compose_applies_local_pins_before_running_upstream_setup():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    build = services["behavior-base"]["build"]
    assert build["context"] == "."
    upstream = build["additional_contexts"]["behavior-src"]
    assert re.search(r"\$\{CAPX_BEHAVIOR_COMMIT:-[0-9a-f]{40}\}$", upstream)
    dockerfile = (ROOT / build["dockerfile"]).read_text()
    assert "COPY --from=behavior-src / /behavior-src" in dockerfile
    assert dockerfile.index("RUN python /tmp/pin-behavior-source.py") < dockerfile.index("./setup.sh --new-env")
    assert dockerfile.index("PIP_CONSTRAINT=/opt/behavior-constraints.txt") < dockerfile.index("./setup.sh --new-env")
    assert "ENV PIP_BUILD_CONSTRAINT=" not in dockerfile
    assert "    PIP_BUILD_CONSTRAINT=" not in dockerfile
    assert "COPY docker/behavior-constraints.txt /opt/behavior-constraints.txt" in dockerfile
    assert dockerfile.index("COPY docker/behavior-runtime-constraints.txt") > dockerfile.index("./setup.sh --new-env")
    assert "cat /tmp/behavior-runtime-constraints.txt >> /opt/behavior-constraints.txt" in dockerfile
    assert "import pyarrow; from lerobot.datasets.lerobot_dataset import LeRobotDataset" in dockerfile
    assert services["env-behavior"]["build"]["additional_contexts"]["behavior-base"] == "service:behavior-base"


def test_constraints_keep_the_cuda_stack_and_numpy_compatible_with_opencv():
    from packaging.requirements import Requirement

    requirements = {
        req.name: req.specifier
        for line in (ROOT / "docker/behavior-constraints.txt").read_text().splitlines()
        if line and not line.startswith("#")
        for req in [Requirement(line)]
    }
    for name, version in {"torch": "2.7.0+cu128", "torchvision": "0.22.0+cu128",
                          "torchaudio": "2.7.0+cu128", "torchcodec": "0.5+cu128"}.items():
        assert str(requirements[name]) == "==" + version
    assert "1.26.0" in requirements["numpy"]
    assert "2.0.0" not in requirements["numpy"]
    for name in ["opencv-python", "opencv-python-headless"]:
        assert "4.11.0.86" in requirements[name]
        assert "4.12.0.88" not in requirements[name]
    assert "81.0.0" not in requirements["setuptools"]
    assert "2.0.0" not in requirements["huggingface-hub"]
    # Upstream's Isaac Sim wheel install selects packaging 23.0.
    assert "23.0" in requirements["packaging"]
    assert "25.0" in requirements["packaging"]
    assert "26.0" not in requirements["packaging"]


def test_dataset_runtime_stays_on_the_numpy_one_compatible_arrow_release():
    from packaging.requirements import Requirement

    requirements = {
        req.name: str(req.specifier)
        for line in (ROOT / "docker/behavior-runtime-constraints.txt").read_text().splitlines()
        if line and not line.startswith("#")
        for req in [Requirement(line)]
    }
    assert requirements["pyarrow"] == "==25.0.1"
    assert requirements["datasets"] == "==4.8.5"
    assert requirements["virtualenv"] == "==20.26.6"
    assert requirements["filelock"] == "==3.13.1"
    assert requirements["pyyaml"] == "==6.0.2"
