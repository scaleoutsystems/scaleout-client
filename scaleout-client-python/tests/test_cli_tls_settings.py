"""Tests for how the CLI reports invalid TLS settings."""

from click.testing import CliRunner

from scaleout.cli.main import main


def test_missing_ca_file_from_the_environment_is_a_clean_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALEOUT_TLS_CA_PATH", str(tmp_path / "missing.pem"))
    result = CliRunner().invoke(main, ["login", "https://edge.example.com"])
    assert result.exit_code == 1, result.output
    assert "Error: The CA certificate (--tls-ca or SCALEOUT_TLS_CA_PATH) file" in result.output, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
