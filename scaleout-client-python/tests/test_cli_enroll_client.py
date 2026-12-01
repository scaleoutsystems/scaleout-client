"""Unit tests for `scaleout client enroll`.

Regression coverage for a bug where an enrollment failure (e.g. an invalid/expired
enrollment token) was swallowed and the command exited 0 anyway, which let CI's
`subprocess.run([...], check=True)` calls sail past a broken enrollment.
"""

import logging
import sys
import unittest
from unittest.mock import patch

from click.testing import CliRunner

from scaleout.cli.client_cmd import enroll_client
from scaleoututil.auth.token_cache import TokenCache
from scaleoututil.logging import ScaleoutLogger


class TestEnrollClient(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    @patch('scaleout.cli.client_cmd._enroll_client')
    def test_enrollment_failure_exits_nonzero(self, mock_enroll):
        mock_enroll.side_effect = RuntimeError("Enrollment token is invalid or expired")

        result = self.runner.invoke(enroll_client, ["--enrollment-token", "bad-token", "-u", "http://localhost:8092", "--no-config"])

        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Enrollment failed", result.output)

    @patch('scaleout.cli.client_cmd.TokenCache')
    @patch('scaleout.cli.client_cmd._enroll_client')
    def test_enrollment_success_exits_zero(self, mock_enroll, mock_cache_class):
        mock_enroll.return_value = ("client-123", "access-tok", "refresh-tok")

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


if __name__ == '__main__':
    unittest.main()
