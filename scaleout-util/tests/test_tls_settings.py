from unittest.mock import patch

import grpc
import pytest
import requests

from scaleoututil import tls_settings
from scaleoututil.tls_settings import TlsSettings


@pytest.fixture
def ca_file(certs):
    return certs("ca", is_ca=True).cert_file


@pytest.fixture
def client_cert(certs):
    client = certs("client")
    return client.cert_file, client.key_file


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        "SCALEOUT_TLS_CA_PATH",
        "SCALEOUT_TLS_CERT_PATH",
        "SCALEOUT_TLS_KEY_PATH",
        "SCALEOUT_TLS_MODE",
        "SCALEOUT_CONNECT_API_SECURE",
        "SCALEOUT_GRPC_ROOT_CERT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def logger():
    """The logger tls_settings logs through, with nothing logged yet in this process."""
    tls_settings._warned.clear()
    with patch.object(tls_settings, "ScaleoutLogger") as logger_class:
        yield logger_class.return_value


def test_defaults_use_system_trust_store():
    assert TlsSettings.from_env().requests_kwargs() == {"verify": True}


def test_ca_path_from_env(monkeypatch, ca_file):
    monkeypatch.setenv("SCALEOUT_TLS_CA_PATH", ca_file)
    assert TlsSettings.from_env().requests_kwargs() == {"verify": ca_file}


def test_explicit_ca_path_overrides_env(monkeypatch, ca_file, tmp_path):
    other = tmp_path / "other.crt"
    other.write_text("")
    monkeypatch.setenv("SCALEOUT_TLS_CA_PATH", str(other))
    assert TlsSettings.from_env(ca_path=ca_file).ca_path == ca_file


def test_missing_ca_file_fails_early_naming_the_setting(tmp_path):
    with pytest.raises(ValueError, match=r"CA certificate \(--tls-ca or SCALEOUT_TLS_CA_PATH\) file .*missing.crt does not exist"):
        TlsSettings(ca_path=str(tmp_path / "missing.crt"))


def test_damaged_ca_file_fails_early_naming_the_setting(ca_file, tmp_path):
    damaged = tmp_path / "damaged.crt"
    # A PEM file with one line removed, as when a copy goes wrong.
    with open(ca_file) as f:
        lines = f.read().splitlines()
    damaged.write_text("\n".join(lines[:2] + lines[3:]) + "\n")
    with pytest.raises(ValueError, match=r"CA certificate \(--tls-ca or SCALEOUT_TLS_CA_PATH\) file .*damaged.crt holds no valid PEM certificate"):
        TlsSettings(ca_path=str(damaged))


def test_client_cert_from_env(monkeypatch, client_cert):
    cert, key = client_cert
    monkeypatch.setenv("SCALEOUT_TLS_CERT_PATH", cert)
    monkeypatch.setenv("SCALEOUT_TLS_KEY_PATH", key)
    assert TlsSettings.from_env().requests_kwargs() == {"verify": True, "cert": (cert, key)}


def test_client_cert_without_key_fails_early(client_cert):
    cert, _ = client_cert
    with pytest.raises(ValueError, match="together"):
        TlsSettings(cert_path=cert)


def test_missing_client_key_file_fails_early(client_cert, tmp_path):
    cert, _ = client_cert
    with pytest.raises(ValueError, match="client key .* does not exist"):
        TlsSettings(cert_path=cert, key_path=str(tmp_path / "missing.key"))


def test_tls_mode_defaults_to_auto_and_accepts_http():
    settings = TlsSettings.from_env()
    assert settings.mode == "auto"
    settings.check_url("http://localhost:8092")


def test_tls_mode_required_from_env_refuses_http(monkeypatch):
    monkeypatch.setenv("SCALEOUT_TLS_MODE", "required")
    settings = TlsSettings.for_edge_client()
    settings.check_url("https://scaleout.example.com")
    with pytest.raises(ValueError, match="does not use https"):
        settings.check_url("http://scaleout.example.com")


def test_unknown_tls_mode_fails():
    with pytest.raises(ValueError, match="TLS mode"):
        TlsSettings(mode="strict")


def test_new_settings_do_not_warn(logger, ca_file):
    TlsSettings.for_edge_client(ca_path=ca_file, mode="required")
    logger.warning.assert_not_called()


# Deprecated settings.


def test_connect_api_secure_false_turns_rest_verification_off_with_help(monkeypatch, logger, ca_file):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", "false")
    TlsSettings.for_edge_client(ca_path=ca_file)
    assert TlsSettings.for_edge_client(ca_path=ca_file).requests_kwargs() == {"verify": False}
    logger.warning.assert_called_once()
    message = logger.warning.call_args[0][0]
    assert "SCALEOUT_CONNECT_API_SECURE=false is deprecated" in message, message
    assert "scaleout get-ca" in message, message
    assert "SCALEOUT_TLS_CA_PATH" in message, message


@pytest.mark.parametrize("value", ["true", "1", "Yes", " on "])
def test_connect_api_secure_true_does_not_warn(monkeypatch, logger, value):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", value)
    assert TlsSettings.for_edge_client().requests_kwargs() == {"verify": True}
    logger.warning.assert_not_called()


@pytest.mark.parametrize("value", ["0", "no", "OFF"])
def test_connect_api_secure_false_spellings_turn_rest_verification_off(monkeypatch, logger, value):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", value)
    assert TlsSettings.for_edge_client().requests_kwargs() == {"verify": False}


def test_unrecognized_connect_api_secure_keeps_verification_on(monkeypatch, logger):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", "maybe")
    with pytest.warns(UserWarning, match="SCALEOUT_CONNECT_API_SECURE"):
        settings = TlsSettings.for_edge_client()
    assert settings.requests_kwargs() == {"verify": True}


def test_sdk_and_admin_commands_ignore_connect_api_secure(monkeypatch, ca_file):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", "false")
    assert TlsSettings.from_env(ca_path=ca_file).requests_kwargs() == {"verify": ca_file}


def test_rest_verify_off_keeps_client_cert(client_cert):
    cert, key = client_cert
    settings = TlsSettings(cert_path=cert, key_path=key).with_rest_verify_off("--no-verify-tls")
    assert settings.requests_kwargs() == {"verify": False, "cert": (cert, key)}


def test_deprecated_grpc_ca_names_the_file_to_use(monkeypatch, logger, ca_file):
    monkeypatch.setenv("SCALEOUT_GRPC_ROOT_CERT_PATH", ca_file)
    settings = TlsSettings.from_env()
    TlsSettings.from_env()
    assert settings.legacy_grpc_ca_path == ca_file
    assert settings.requests_kwargs() == {"verify": True}
    logger.warning.assert_called_once()
    message = logger.warning.call_args[0][0]
    assert f"Set SCALEOUT_TLS_CA_PATH={ca_file} instead." in message, message


# Connections and the help for a failed certificate check.


def _grpc_error(settings: TlsSettings, port: int):
    """The error from a call on a channel to 127.0.0.1:port, or None when it connects."""
    with settings.grpc_secure_channel("127.0.0.1", port, []) as channel:
        try:
            grpc.channel_ready_future(channel).result(timeout=3)
            return None
        except grpc.FutureTimeoutError:
            pass
        # The channel did not connect: a call says why.
        try:
            channel.unary_unary("/scaleout.Test/Call")(b"", timeout=3)
        except grpc.RpcError as e:
            return e
        return None


def test_grpc_trusts_self_signed_certificate_given_as_ca(certs, servers):
    server = certs("combiner", ip=True)
    port = servers.grpc(server)
    assert _grpc_error(TlsSettings(ca_path=server.cert_file), port) is None


def test_grpc_trusts_private_ca(certs, servers):
    ca = certs("ca", is_ca=True)
    port = servers.grpc(certs("combiner", issuer=ca, ip=True))
    assert _grpc_error(TlsSettings(ca_path=ca.cert_file), port) is None


def test_grpc_unknown_certificate_explains_how_to_trust_it(certs, servers, logger):
    port = servers.grpc(certs("combiner", ip=True))
    settings = TlsSettings()
    error = _grpc_error(settings, port)
    assert error is not None
    assert error.code() == grpc.StatusCode.UNAVAILABLE
    assert settings.report_certificate_error(error, f"https://127.0.0.1:{port}")
    message = logger.error.call_args[0][0]
    assert f"Could not verify the certificate of https://127.0.0.1:{port}: self signed certificate." in message, message
    assert f"scaleout get-ca https://127.0.0.1:{port} ca.pem" in message, message


def test_grpc_wrong_host_name_says_so(certs, servers, logger):
    server = certs("combiner", dns_names=["combiner.example.com"])
    port = servers.grpc(server)
    settings = TlsSettings(ca_path=server.cert_file)
    error = _grpc_error(settings, port)
    assert error is not None
    assert settings.report_certificate_error(error, f"https://127.0.0.1:{port}")
    message = logger.error.call_args[0][0]
    assert "does not name the host" in message, message


def test_rest_unknown_certificate_explains_how_to_trust_it_once(certs, servers, logger):
    port = servers.https(certs("api", ip=True))
    settings = TlsSettings()
    with pytest.raises(requests.exceptions.SSLError) as error:
        requests.get(f"https://127.0.0.1:{port}/api/v1/clients", timeout=3, **settings.requests_kwargs())
    assert settings.report_certificate_error(error.value, f"https://127.0.0.1:{port}/api/v1/clients")
    assert settings.report_certificate_error(error.value, f"https://127.0.0.1:{port}/api/v1/clients")
    logger.error.assert_called_once()
    message = logger.error.call_args[0][0]
    assert f"Could not verify the certificate of https://127.0.0.1:{port}: self-signed certificate." in message, message
    assert "The client only trusts the system's CA certificates." in message, message


def test_rest_trusts_self_signed_certificate_given_as_ca(certs, servers):
    server = certs("api", ip=True)
    port = servers.https(server)
    settings = TlsSettings(ca_path=server.cert_file)
    assert requests.get(f"https://127.0.0.1:{port}/", timeout=3, **settings.requests_kwargs()).text == "ok"


def test_other_errors_are_not_explained(logger):
    assert not TlsSettings().report_certificate_error(requests.exceptions.ConnectionError("Connection refused"), "https://127.0.0.1:1")
    logger.error.assert_not_called()


def test_connect_api_secure_false_keeps_the_combiner_verified(monkeypatch, certs, servers):
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", "false")
    port = servers.grpc(certs("combiner", ip=True))
    settings = TlsSettings.for_edge_client()
    assert settings.requests_kwargs() == {"verify": False}
    assert _grpc_error(settings, port) is not None


def test_rest_wrong_host_name_says_so(certs, servers, logger):
    server = certs("api", dns_names=["api.example.com"])
    port = servers.https(server)
    settings = TlsSettings(ca_path=server.cert_file)
    with pytest.raises(requests.exceptions.SSLError) as error:
        requests.get(f"https://127.0.0.1:{port}/", timeout=3, **settings.requests_kwargs())
    assert settings.report_certificate_error(error.value, f"https://127.0.0.1:{port}")
    message = logger.error.call_args[0][0]
    assert "IP address mismatch, certificate is not valid for '127.0.0.1'." in message, message
    assert "does not name the host" in message, message


def test_old_settings_together_still_connect(monkeypatch, certs, servers):
    server = certs("deployment", ip=True)
    monkeypatch.setenv("SCALEOUT_CONNECT_API_SECURE", "false")
    monkeypatch.setenv("SCALEOUT_GRPC_ROOT_CERT_PATH", server.cert_file)
    settings = TlsSettings.for_edge_client()
    assert requests.get(f"https://127.0.0.1:{servers.https(server)}/", timeout=3, **settings.requests_kwargs()).text == "ok"
    assert _grpc_error(settings, servers.grpc(server)) is None
