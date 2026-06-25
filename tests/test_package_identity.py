import importlib
import tomllib
from pathlib import Path


def test_package_identity_is_biotrainkit() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["name"] == "biotrainkit"
    assert pyproject["project"]["scripts"]["biotrainkit"] == "biotrainkit.cli:main"
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["include"] == ["biotrainkit*"]
    assert importlib.import_module("biotrainkit").__name__ == "biotrainkit"
