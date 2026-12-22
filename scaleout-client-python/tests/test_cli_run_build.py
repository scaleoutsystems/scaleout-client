"""How `scaleout run build` picks the environment the build entry point runs in, and where its output goes."""

import os
import sys
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from scaleout.cli.run_cmd import build_cmd

# A dependency no environment has, so the active environment never matches python_env.
PYTHON_ENV = """name: .venv
dependencies:
  - scaleout-package-that-does-not-exist==0.0.0
"""

# A module name no installed package uses, so importing it loads this file.
BUILD_MODULE = "scaleout_run_build_test_entrypoint"

BUILD_PY = """import os
from pathlib import Path


def build():
    Path(os.environ.get("SCALEOUT_BUILD_OUTPUT_DIR", ".")).joinpath("built").write_text("ok")
"""


@pytest.fixture
def package(tmp_path):
    pkg = tmp_path / "package"
    pkg.mkdir()
    (pkg / "scaleout.yaml").write_text(f"python_env: python_env.yaml\nentry_points:\n  build: {BUILD_MODULE}.py\n")
    (pkg / "python_env.yaml").write_text(PYTHON_ENV)
    (pkg / f"{BUILD_MODULE}.py").write_text(BUILD_PY)
    # The in-process build sets the output directory in this process's environment.
    with patch.dict(os.environ):
        yield pkg
    sys.modules.pop(BUILD_MODULE, None)


@pytest.fixture
def output(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    return out


def test_disable_managed_env_runs_build_in_active_env(package, output):
    with patch("scaleout.cli.run_cmd.ImporterPackageRuntime.create_runtime_env") as create_env:
        result = CliRunner().invoke(build_cmd, ["-p", str(package), "-o", str(output), "--disable-managed-env"])
    assert result.exit_code == 0, result.output
    assert (output / "built").read_text() == "ok"
    create_env.assert_not_called()


def test_without_flag_creates_managed_env_when_active_env_does_not_match(package, output):
    with (
        patch("scaleout.cli.run_cmd.ImporterPackageRuntime.create_runtime_env") as create_env,
        patch("scaleout.cli.run_cmd.ImporterPackageRuntime.dispatch_entrypoint") as dispatch,
    ):
        result = CliRunner().invoke(build_cmd, ["-p", str(package), "-o", str(output)])
    assert result.exit_code == 0, result.output
    create_env.assert_called_once()
    dispatch.assert_called_once_with("build", extra_env={"SCALEOUT_BUILD_OUTPUT_DIR": str(output)})
    assert not (output / "built").exists()


def test_disable_managed_env_and_dispatch_are_exclusive(package):
    result = CliRunner().invoke(build_cmd, ["-p", str(package), "--disable-managed-env", "--dispatch"])
    assert result.exit_code != 0
    assert "cannot be used together" in result.output
