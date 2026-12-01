"""Tests for 'scaleout get-ca'."""

import datetime
from unittest.mock import patch

from click.testing import CliRunner
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from scaleout.cli.main import main
from scaleoututil.tls_get_ca import FoundCa, fingerprint, pem


def _self_signed(name: str) -> x509.Certificate:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .sign(key, hashes.SHA256())
    )


def test_saves_self_signed_certificate(tmp_path):
    certificate = _self_signed("edge.example.com")
    output = tmp_path / "ca.pem"
    with patch("scaleout.cli.main.find_ca", return_value=FoundCa(certificate, certificate, "self-signed", None)) as find_ca:
        result = CliRunner().invoke(main, ["get-ca", "https://edge.example.com:8443", str(output)])
    assert result.exit_code == 0, result.output
    assert find_ca.call_args[0][:2] == ("edge.example.com", 8443)
    assert output.read_bytes() == pem(certificate)
    assert fingerprint(certificate) in result.output, result.output
    assert f"scaleout --tls-ca {output} <command>" in result.output, result.output


def test_host_without_scheme_uses_port_443(tmp_path):
    certificate = _self_signed("edge.example.com")
    with patch("scaleout.cli.main.find_ca", return_value=FoundCa(certificate, certificate, "self-signed", None)) as find_ca:
        result = CliRunner().invoke(main, ["get-ca", "edge.example.com", str(tmp_path / "ca.pem")])
    assert result.exit_code == 0, result.output
    assert find_ca.call_args[0][:2] == ("edge.example.com", 443)


def test_ca_not_found_names_the_issuer_and_saves_nothing(tmp_path):
    server = _self_signed("edge.example.com")
    issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Example Root CA")])
    output = tmp_path / "ca.pem"
    with patch("scaleout.cli.main.find_ca", return_value=FoundCa(server, None, None, issuer)):
        result = CliRunner().invoke(main, ["get-ca", "edge.example.com", str(output)])
    assert result.exit_code == 1, result.output
    assert "CN=Example Root CA" in result.output, result.output
    assert not output.exists()


def test_refuses_http_url(tmp_path):
    result = CliRunner().invoke(main, ["get-ca", "http://edge.example.com", str(tmp_path / "ca.pem")])
    assert result.exit_code != 0
    assert "https://" in result.output, result.output
