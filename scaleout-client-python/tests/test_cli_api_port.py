"""How `scaleout client start` combines --api-url with --api-port and the config file's api_port."""

import unittest
from unittest.mock import patch

import yaml
from click.testing import CliRunner

from scaleout.cli.client_cmd import client_start_cmd


@patch("scaleout.cli.client_cmd.TokenCache")
@patch("scaleout.cli.client_cmd.ImporterClient")
class TestClientStartApiPort(unittest.TestCase):
    def _start(self, args, init_config=None):
        runner = CliRunner()
        with runner.isolated_filesystem():
            if init_config is not None:
                with open("client.yaml", "w") as f:
                    yaml.dump(init_config, f)
                args = args + ["--init", "client.yaml"]
            return runner.invoke(client_start_cmd, ["--client-id", "c1", "--token", "t"] + args)

    def _api_url(self, mock_client, result):
        self.assertTrue(mock_client.called, f"client was not started: exit {result.exit_code}, output {result.output!r}")
        return mock_client.call_args.kwargs["api_url"]

    def test_port_added_to_url_with_scheme(self, mock_client, mock_cache):
        result = self._start(["-u", "http://example.com", "-p", "8092"])
        self.assertEqual(self._api_url(mock_client, result), "http://example.com:8092")

    def test_port_added_to_url_without_scheme(self, mock_client, mock_cache):
        result = self._start(["-u", "localhost", "-p", "8092"])
        self.assertEqual(self._api_url(mock_client, result), "http://localhost:8092")

    def test_port_443_picks_https(self, mock_client, mock_cache):
        result = self._start(["-u", "localhost", "-p", "443"])
        self.assertEqual(self._api_url(mock_client, result), "https://localhost:443")

    def test_path_kept(self, mock_client, mock_cache):
        result = self._start(["-u", "https://example.com/prefix", "-p", "8443"])
        self.assertEqual(self._api_url(mock_client, result), "https://example.com:8443/prefix")

    def test_matching_port_accepted(self, mock_client, mock_cache):
        result = self._start(["-u", "http://example.com:8092", "-p", "8092"])
        self.assertEqual(self._api_url(mock_client, result), "http://example.com:8092")

    def test_conflicting_port_fails(self, mock_client, mock_cache):
        result = self._start(["-u", "http://example.com:8092", "-p", "9000"])
        self.assertNotEqual(result.exit_code, 0, f"expected failure, got output {result.output!r}")
        self.assertIn("8092", result.output)
        self.assertIn("9000", result.output)
        self.assertFalse(mock_client.called)

    def test_url_without_port_unchanged(self, mock_client, mock_cache):
        result = self._start(["-u", "https://example.com"])
        self.assertEqual(self._api_url(mock_client, result), "https://example.com")

    def test_file_port_added_to_file_url(self, mock_client, mock_cache):
        result = self._start([], init_config={"discover_host": "http://example.com", "discover_port": 8092})
        self.assertEqual(self._api_url(mock_client, result), "http://example.com:8092")

    def test_url_port_wins_over_file_port(self, mock_client, mock_cache):
        result = self._start(["-u", "https://example.com:8443"], init_config={"api_url": "http://old", "api_port": 8092})
        self.assertEqual(self._api_url(mock_client, result), "https://example.com:8443")

    def test_cli_port_wins_over_file_port(self, mock_client, mock_cache):
        result = self._start(["-u", "http://example.com", "-p", "9000"], init_config={"api_port": 8092})
        self.assertEqual(self._api_url(mock_client, result), "http://example.com:9000")


if __name__ == "__main__":
    unittest.main()
