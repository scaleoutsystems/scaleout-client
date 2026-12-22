"""Unit tests for `scaleout client enroll`.

Regression coverage for a bug where an enrollment failure (e.g. an invalid/expired
enrollment token) was swallowed and the command exited 0 anyway, which let CI's
`subprocess.run([...], check=True)` calls sail past a broken enrollment.
"""

import logging
import sys
import unittest
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from scaleout.cli.client_cmd import enroll_client
from scaleoututil.auth.token_cache import TokenCache
from scaleoututil.logging import ScaleoutLogger


class TestEnrollClient(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    @patch("scaleout.cli.client_cmd._enroll_client")
    def test_enrollment_failure_exits_nonzero(self, mock_enroll):
        mock_enroll.side_effect = RuntimeError("Enrollment token is invalid or expired")

        result = self.runner.invoke(enroll_client, ["--enrollment-token", "bad-token", "-u", "http://localhost:8092", "--no-config"])

        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Enrollment failed", result.output)

    @patch("scaleout.cli.client_cmd.TokenCache")
    @patch("scaleout.cli.client_cmd._enroll_client")
    def test_enrollment_success_exits_zero(self, mock_enroll, mock_cache_class):
        mock_enroll.return_value = ("client-123", "access-tok", "refresh-tok")
        mock_cache_class.return_value.save_problem.return_value = None

        result = self.runner.invoke(enroll_client, ["--enrollment-token", "good-token", "-u", "http://localhost:8092", "--no-config"])

        self.assertEqual(result.exit_code, 0, msg=result.output)
        self.assertEqual(result.stdout.strip(), "client-123")


def test_token_storage_warning_goes_to_stderr(tmp_path, monkeypatch, capsys):
    """Stdout must hold only the client_id, even when console logging is on and the
    token cache warns about storing tokens unencrypted.
    Regression for CLIENT_ID=$(scaleout client enroll ...) capturing that warning.
    """
    monkeypatch.setenv("SCALEOUT_TOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("scaleoututil.auth.token_cache.SCALEOUT_PERSIST_TOKENS", True)
    monkeypatch.setattr(TokenCache, "_security_warning_shown", False)

    # A console handler on stdout, as SCALEOUT_LOG_LEVEL/SCALEOUT_LOG_CONSOLE would add.
    logger = ScaleoutLogger().logger
    handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(handler)
    try:
        with patch("scaleout.cli.client_cmd._enroll_client", return_value=("client-123", "access-tok", "refresh-tok")):
            enroll_client.main(["--enrollment-token", "good-token", "-u", "http://localhost:8092", "--no-config"], standalone_mode=False)
    finally:
        logger.removeHandler(handler)

    captured = capsys.readouterr()
    assert captured.out == "client-123\n"
    assert "Storing tokens unencrypted" in captured.err


def test_config_holds_no_secret_and_credential_path_is_printed(tmp_path, monkeypatch, capsys):
    """The enroll config holds no refresh token, and enroll prints where the credential is stored."""
    cache_dir = tmp_path / "tokens"
    config_dir = tmp_path / "configs"
    monkeypatch.setenv("SCALEOUT_TOKEN_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr("scaleoututil.auth.token_cache.SCALEOUT_PERSIST_TOKENS", True)

    with patch("scaleout.cli.client_cmd._enroll_client", return_value=("client-123", "access-tok", "refresh-tok")):
        enroll_client.main(["--enrollment-token", "good-token", "-u", "http://localhost:8092", "--config-dir", str(config_dir)], standalone_mode=False)

    with open(config_dir / "client-123.yaml") as f:
        config = yaml.safe_load(f)
    assert config == {"client_id": "client-123", "discover_host": "http://localhost:8092", "name": "client-client-1"}

    cache_file = cache_dir / "client-123.json"
    assert TokenCache(cache_id="client-123", cache_dir=str(cache_dir)).get_refresh_token() == "refresh-tok"
    captured = capsys.readouterr()
    assert captured.out == "client-123\n"
    assert f"Client credential stored in: {cache_file}" in captured.err


ENROLL_ARGS = ["--enrollment-token", "good-token", "-u", "http://localhost:8092", "--no-config"]


def test_enroll_refuses_when_persistence_is_disabled(tmp_path, monkeypatch, capsys):
    """With persistence disabled, enroll refuses before the server registers the client."""
    monkeypatch.setenv("SCALEOUT_TOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("scaleoututil.auth.token_cache.SCALEOUT_PERSIST_TOKENS", False)

    with patch("scaleout.cli.client_cmd._enroll_client") as mock_enroll, pytest.raises(SystemExit) as exc:
        enroll_client.main(ENROLL_ARGS, standalone_mode=False)

    assert exc.value.code == 1
    mock_enroll.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SCALEOUT_PERSIST_TOKENS=false" in captured.err
    assert "scaleout client start --token <enrollment-token>" in captured.err


def test_enroll_refuses_when_cache_directory_is_unusable(tmp_path, monkeypatch, capsys):
    """When the cache directory cannot be created, enroll refuses before the server registers the client."""
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    monkeypatch.setenv("SCALEOUT_TOKEN_CACHE_DIR", str(blocker / "tokens"))
    monkeypatch.setattr("scaleoututil.auth.token_cache.SCALEOUT_PERSIST_TOKENS", True)

    with patch("scaleout.cli.client_cmd._enroll_client") as mock_enroll, pytest.raises(SystemExit) as exc:
        enroll_client.main(ENROLL_ARGS, standalone_mode=False)

    assert exc.value.code == 1
    mock_enroll.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"the token cache directory {blocker / 'tokens'} cannot be created" in captured.err


def test_enroll_save_failure_exits_nonzero_and_says_how_to_retry(tmp_path, monkeypatch, capsys):
    """A write failure after the server enrolled the client exits 1 with no traceback and no client_id on stdout."""
    monkeypatch.setenv("SCALEOUT_TOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("scaleoututil.auth.token_cache.SCALEOUT_PERSIST_TOKENS", True)

    with (
        patch("scaleout.cli.client_cmd._enroll_client", return_value=("client-123", "access-tok", "refresh-tok")),
        patch.object(TokenCache, "save", side_effect=OSError("No space left on device")),
        pytest.raises(SystemExit) as exc,
    ):
        enroll_client.main(ENROLL_ARGS, standalone_mode=False)

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Enrolled as client-123, but the client credential could not be stored" in captured.err
    assert "No space left on device" in captured.err
    assert "--client-id client-123" in captured.err


if __name__ == "__main__":
    unittest.main()
