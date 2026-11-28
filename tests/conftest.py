"""Shared test fixtures.

The step scripts start with a digit (01_..., 05_...), so they cannot be imported with a
normal import statement. load_step() loads one by file name; its main() is not run.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import utils  # noqa: E402  (needs SRC_DIR on the path first)


@pytest.fixture(scope="session")
def config():
    return utils.load_config()


@pytest.fixture(scope="session")
def load_step():
    def load(file_stem):
        spec = importlib.util.spec_from_file_location(file_stem, SRC_DIR / f"{file_stem}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return load


@pytest.fixture(scope="session")
def processed_dir(config):
    return utils.get_path(config, "processed_dir")
