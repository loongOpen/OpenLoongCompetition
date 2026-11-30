"""Flat source mapping keeps robot resources and build cleanup in their scopes."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import openloong.config as config


ROOT = Path(__file__).resolve().parents[1]


def model_directory(root, name="fixture"):
    path = root / name
    path.mkdir(parents=True)
    (path / "layout.json").write_text("{}", encoding="utf-8")
    return path


def test_checkout_resources_use_authoritative_robot_directory(tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.mkdir()
    (tmp_path / "pyproject.toml").touch()
    authoritative = model_directory(tmp_path / "robot")
    model_directory(source / "_robots")
    monkeypatch.setattr(config, "__file__", str(source / "config.py"))
    assert config.robot_directory("fixture") == authoritative
    shutil.rmtree(authoritative)
    with pytest.raises(config.ModelPackageError, match="unavailable"):
        config.robot_directory("fixture")


def test_installed_resources_ignore_neighboring_robot_directories(tmp_path, monkeypatch):
    package = tmp_path / "lib" / "site-packages" / "openloong"
    package.mkdir(parents=True)
    model_directory(package.parent / "robot")
    model_directory(package.parent.parent / "robot")
    private = model_directory(package / "_robots")
    monkeypatch.setattr(config, "__file__", str(package / "config.py"))
    assert config.robot_directory("fixture") == private
    shutil.rmtree(private)
    with pytest.raises(config.ModelPackageError, match="unavailable"):
        config.robot_directory("fixture")


@pytest.mark.parametrize("build_directory", ["src", "src/control", "src/openloong", ".", "absolute-src"])
def test_build_output_cannot_overlap_source_root(tmp_path, build_directory):
    project = tmp_path / "project"
    project.mkdir()
    for name in ("setup.py", "pyproject.toml", "README.md"):
        shutil.copy2(ROOT / name, project / name)
    shutil.copytree(ROOT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    before = {path.relative_to(project / "src"): path.read_bytes()
              for path in (project / "src").rglob("*") if path.is_file()}
    build_lib = str(project / "src") if build_directory == "absolute-src" else build_directory
    result = subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", build_lib],
        cwd=project, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "build_lib must not overlap the source root" in result.stdout + result.stderr
    after = {path.relative_to(project / "src"): path.read_bytes()
             for path in (project / "src").rglob("*") if path.is_file()}
    assert after == before


def test_model_policy_config_is_packaged_without_local_weights(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    for name in ("setup.py", "pyproject.toml", "README.md"):
        shutil.copy2(ROOT / name, project / name)
    shutil.copytree(ROOT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    model = model_directory(project / "robot")
    policy = model / "policies"
    policy.mkdir()
    config_bytes = b"model_path: local.onnx\ninput_size: 2\noutput_size: 3\n"
    (policy / "example.yaml").write_bytes(config_bytes)
    (policy / "local.onnx").write_bytes(b"local deployment weight sentinel")
    output = tmp_path / "installed"
    result = subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", str(output)],
        cwd=project, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    resources = output / "openloong" / "_robots" / "fixture" / "policies"
    assert (resources / "example.yaml").read_bytes() == config_bytes
    assert not (resources / "local.onnx").exists()
    assert (policy / "local.onnx").read_bytes() == b"local deployment weight sentinel"
