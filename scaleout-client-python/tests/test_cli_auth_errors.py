"""The CLI says why a token or login does not work instead of a generic or internal error."""

import time
import unittest
from unittest.mock import patch

import click
import jwt
from click.testing import CliRunner

from scaleout.cli.client_cmd import _expired_at, client_start_cmd
from scaleout.cli.shared import build_client

START_ARGS = ["-u", "http://localhost:8092", "--client-id", "c1"]


def _jwt(**claims) -> str:
    return jwt.encode(claims, "s" * 32, algorithm="HS256")


class TestCliAuthErrors(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        persist_tokens = patch("scaleout.cli.client_cmd.SCALEOUT_PERSIST_TOKENS", False)
        persist_tokens.start()
        self.addCleanup(persist_tokens.stop)

    @patch("scaleout.cli.shared.complement_with_context", return_value=(None, None))
    def test_build_client_without_login_says_not_logged_in(self, mock_complement):
        with self.assertRaisesRegex(click.ClickException, "Not logged in. Run 'scaleout login'"):
            build_client(None, None, None, None)

    def test_start_with_expired_token_says_expired(self):
        token = _jwt(exp=int(time.time()) - 3600)
        result = self.runner.invoke(client_start_cmd, START_ARGS + ["--token", token])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("The token expired at", result.output)

    def test_expired_at_allows_clock_skew_and_ignores_unusable_exp(self):
        self.assertIsNone(_expired_at(_jwt(exp=int(time.time()) - 60)))
        self.assertIsNone(_expired_at(_jwt(exp="soon")))
        self.assertIsNone(_expired_at(_jwt(exp=10**20)))
        self.assertIsNone(_expired_at(_jwt(sub="no-exp")))
        self.assertIsNotNone(_expired_at(_jwt(exp=int(time.time()) - 3600)))

    def test_start_with_expired_enrollment_token_says_create_a_new_one(self):
        token = _jwt(role="enrollment", exp=int(time.time()) - 3600)
        result = self.runner.invoke(client_start_cmd, START_ARGS + ["--token", token])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("The enrollment token expired at", result.output)
        self.assertIn("create-enrollment-token", result.output)

    @patch("scaleout.cli.client_cmd._enroll_client", side_effect=RuntimeError("Enrollment token is invalid or expired"))
    def test_start_with_rejected_enrollment_token_does_not_use_it_as_credential(self, mock_enroll):
        token = _jwt(role="enrollment", exp=int(time.time()) + 3600)
        result = self.runner.invoke(client_start_cmd, START_ARGS + ["--token", token])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("cannot be used as a client credential", result.output)
        self.assertIn("--api-url", result.output)


if __name__ == "__main__":
    unittest.main()
