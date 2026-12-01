"""TLS settings for a client's connections to a Scaleout Edge deployment.

The client always verifies the deployment's certificate. A deployment with a
self-signed or private-CA certificate is trusted by passing that CA
certificate, which ``scaleout get-ca`` can save.

Environment variables, read by :meth:`TlsSettings.from_env` and
:meth:`TlsSettings.for_edge_client`:

- ``SCALEOUT_TLS_CA_PATH``: Path to the CA certificate (PEM) that signed the
  deployment's certificate. For a self-signed certificate, the certificate
  itself. When unset, the public CA certificates in the system trust store are
  used.
- ``SCALEOUT_TLS_MODE``: Whether plaintext connections are allowed. ``auto``
  (the default) uses TLS when the deployment does: an ``https://`` API URL,
  and a combiner that reports TLS or reports nothing. ``required`` uses TLS
  for every connection and refuses an ``http://`` API URL.
- ``SCALEOUT_TLS_CERT_PATH`` and ``SCALEOUT_TLS_KEY_PATH``: A client
  certificate (PEM) and its unencrypted private key, for a deployment that
  requires one.

Deprecated, still followed:

- ``SCALEOUT_CONNECT_API_SECURE``: Set to false to turn verification off for
  an edge client's REST connections. The combiner connection is still
  verified. Only :meth:`TlsSettings.for_edge_client` reads it.
- ``SCALEOUT_GRPC_ROOT_CERT_PATH``: Path to a CA certificate (PEM) trusted for
  the combiner connection only, when ``SCALEOUT_TLS_CA_PATH`` is unset.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Union
from urllib.parse import urlsplit

import grpc
from cryptography import x509

from scaleoututil.env import env_bool
from scaleoututil.logging import ScaleoutLogger

TLS_MODE_CHOICES = ("auto", "required")

# The file settings, and how a user sets each one.
_FILE_SETTINGS = {
    "ca_path": "CA certificate (--tls-ca or SCALEOUT_TLS_CA_PATH)",
    "cert_path": "client certificate (--tls-cert or SCALEOUT_TLS_CERT_PATH)",
    "key_path": "client key (--tls-key or SCALEOUT_TLS_KEY_PATH)",
    "legacy_grpc_ca_path": "CA certificate (SCALEOUT_GRPC_ROOT_CERT_PATH)",
}

# Settings warned about, and servers whose certificate failure was explained, in this process.
_warned: set = set()

# Error text from Python's ssl module (REST) and from gRPC for a certificate that fails verification.
_CERTIFICATE_ERROR_MARKERS = ("certificate verify failed: ", "CERTIFICATE_VERIFY_FAILED: ", "Hostname Verification Check failed")


@dataclass(frozen=True)
class TlsSettings:
    """TLS settings for a client's connections to a Scaleout Edge deployment.

    One object covers every connection to the deployment: the REST API,
    enrollment, token refresh, package download and the gRPC connection to the
    combiner.

    Build it with :meth:`from_env`. Each setting is taken from the explicit
    argument, then from its environment variable, then from the default.

    :param ca_path: Path to the CA certificate (PEM) that signed the
        deployment's certificate. Only this CA is trusted for the deployment.
        None uses the public CA certificates in the system trust store.
    :param mode: ``auto`` uses TLS when the deployment does. ``required`` uses
        TLS for every connection and refuses a plaintext URL.
    :param cert_path: Path to a client certificate (PEM), for a deployment
        that requires one. None sends no client certificate.
    :param key_path: Path to the unencrypted private key (PEM) of the client
        certificate. Required when cert_path is set.
    :param legacy_grpc_ca_path: Path to a CA certificate (PEM) trusted for the
        gRPC connection only, when ca_path is None. It holds the deprecated
        SCALEOUT_GRPC_ROOT_CERT_PATH.
    :param legacy_rest_verify_off: Whether verification is off for the REST
        connections. Only the deprecated settings turn it on.
    """

    ca_path: Optional[str] = None
    cert_path: Optional[str] = None
    key_path: Optional[str] = None
    mode: str = "auto"
    legacy_grpc_ca_path: Optional[str] = field(default=None, repr=False)
    legacy_rest_verify_off: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in TLS_MODE_CHOICES:
            raise ValueError(f"TLS mode must be one of {', '.join(TLS_MODE_CHOICES)}, not {self.mode!r}")
        if (self.cert_path is None) != (self.key_path is None):
            raise ValueError("A client certificate and its private key must be given together.")
        for name, setting in _FILE_SETTINGS.items():
            _check_file(getattr(self, name), setting)

    @classmethod
    def from_env(
        cls,
        *,
        ca_path: Optional[str] = None,
        cert_path: Optional[str] = None,
        key_path: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> "TlsSettings":
        """Build settings from explicit values, falling back to the environment.

        A value left as None is taken from its environment variable (see the module
        docstring). The environment is read when this is called, so the object holds the
        values at that time.
        """
        if mode is None:
            mode = os.environ.get("SCALEOUT_TLS_MODE") or "auto"
        if ca_path is None:
            ca_path = os.environ.get("SCALEOUT_TLS_CA_PATH") or None
        if cert_path is None:
            cert_path = os.environ.get("SCALEOUT_TLS_CERT_PATH") or None
        if key_path is None:
            key_path = os.environ.get("SCALEOUT_TLS_KEY_PATH") or None
        legacy_grpc_ca_path = os.environ.get("SCALEOUT_GRPC_ROOT_CERT_PATH") or None
        if legacy_grpc_ca_path:
            warn_once(
                "SCALEOUT_GRPC_ROOT_CERT_PATH",
                f"SCALEOUT_GRPC_ROOT_CERT_PATH is deprecated and will be removed. Set SCALEOUT_TLS_CA_PATH={legacy_grpc_ca_path} instead.",
            )
        return cls(ca_path=ca_path, cert_path=cert_path, key_path=key_path, mode=mode, legacy_grpc_ca_path=legacy_grpc_ca_path)

    @classmethod
    def for_edge_client(
        cls,
        *,
        ca_path: Optional[str] = None,
        cert_path: Optional[str] = None,
        key_path: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> "TlsSettings":
        """Build settings for an edge client, as :meth:`from_env` does.

        The deprecated ``SCALEOUT_CONNECT_API_SECURE=false``, which only edge clients follow,
        turns verification off for the REST connections.
        """
        settings = cls.from_env(ca_path=ca_path, cert_path=cert_path, key_path=key_path, mode=mode)
        # An unrecognized value warns and keeps verification on.
        if env_bool("SCALEOUT_CONNECT_API_SECURE", True, strict=False):
            return settings
        return settings.with_rest_verify_off("SCALEOUT_CONNECT_API_SECURE=false")

    def with_rest_verify_off(self, setting: str) -> "TlsSettings":
        """These settings with verification off for the REST connections, asked for by a deprecated setting."""
        warn_once(setting, verify_off_deprecation(setting))
        return TlsSettings(
            ca_path=self.ca_path,
            cert_path=self.cert_path,
            key_path=self.key_path,
            mode=self.mode,
            legacy_grpc_ca_path=self.legacy_grpc_ca_path,
            legacy_rest_verify_off=True,
        )

    def check_url(self, url: str) -> None:
        """Refuse a URL to the deployment that does not use TLS, when the TLS mode is required."""
        # In auto mode the URL decides whether TLS is used.
        if self.mode != "required":
            return
        # In required mode only an https:// URL is accepted.
        if not url.lower().startswith("https://"):
            raise ValueError(f"TLS mode is required, but {url} does not use https://")

    def requests_kwargs(self) -> dict:
        """Keyword arguments for a ``requests`` call to the deployment."""
        kwargs = {"verify": self._requests_verify()}
        if self.cert_path:
            kwargs["cert"] = (self.cert_path, self.key_path)
        return kwargs

    def _requests_verify(self) -> Union[bool, str]:
        if self.legacy_rest_verify_off:
            return False
        if self.ca_path:
            return self.ca_path
        # True, not a bundle path, so that requests still honours REQUESTS_CA_BUNDLE.
        return True

    def grpc_secure_channel(self, host: str, port: int, options: list) -> grpc.Channel:
        """A TLS gRPC channel to the combiner at host:port, trusting the configured CA or else the system trust store."""
        credentials = grpc.ssl_channel_credentials(
            root_certificates=_read_file(self.ca_path or self.legacy_grpc_ca_path),
            private_key=_read_file(self.key_path),
            certificate_chain=_read_file(self.cert_path),
        )
        return grpc.secure_channel(f"{host}:{port}", credentials, options=options)

    def report_certificate_error(self, error: BaseException, url: str) -> bool:
        """Log how to trust the deployment when error is a failed certificate check. Whether it was one.

        The help is logged once per URL in this process, so a client that retries does not repeat it.
        """
        reason = _certificate_error_reason(str(error))
        if reason is None:
            return False
        # Name the server, not the endpoint.
        parts = urlsplit(url)
        if parts.scheme and parts.netloc:
            url = f"{parts.scheme}://{parts.netloc}"
        warn_once(f"certificate:{url}", self.certificate_error_help(url, reason), level="error")
        return True

    def certificate_error_help(self, url: str, reason: str) -> str:
        """What a failed certificate check of url means, and how to trust the deployment."""
        trusted = "the system's CA certificates"
        ca_path = self.ca_path or self.legacy_grpc_ca_path
        if ca_path:
            trusted = f"the CA certificate in {ca_path}"
        # The certificate is trusted but names another host.
        if "Hostname" in reason or "mismatch" in reason:
            return (
                f"Could not verify the certificate of {url}: {reason}\n"
                "The certificate does not name the host the client connects to. Connect with a host name the certificate names,\n"
                "or ask the deployment's operator for a certificate that names this host. To see the names it has:\n"
                f"  scaleout get-ca {url} ca.pem"
            )
        return f"Could not verify the certificate of {url}: {reason}\nThe client only trusts {trusted}.\n" + trust_steps(url)


def trust_steps(url: str = "<api-url>") -> str:
    """How to trust a deployment with a self-signed or private-CA certificate."""
    return (
        "To trust this deployment, save its CA certificate and pass it to the client:\n"
        f"  scaleout get-ca {url} ca.pem\n"
        "  scaleout --tls-ca ca.pem <command>    (or set SCALEOUT_TLS_CA_PATH=ca.pem)"
    )


def verify_off_deprecation(setting: str) -> str:
    """The warning for a deprecated setting that turns certificate verification off."""
    return (
        f"{setting} is deprecated and will be removed.\n"
        "It turns certificate verification off for only some of the client's connections, so connecting can still fail.\n" + trust_steps()
    )


def warn_once(key: str, message: str, level: str = "warning") -> None:
    """Log message once per process for key."""
    if key in _warned:
        return
    _warned.add(key)
    getattr(ScaleoutLogger(), level)(message)


def _certificate_error_reason(text: str) -> Optional[str]:
    """Why the certificate failed verification, from an error's text. None when it is another error."""
    for marker in _CERTIFICATE_ERROR_MARKERS:
        start = text.find(marker)
        if start < 0:
            continue
        if marker.endswith(": "):
            start += len(marker)
        reason = text[start:]
        # The reason ends where Python's or gRPC's trailing detail starts.
        for end in (" (_ssl", ": OK", '"', "\n"):
            reason = reason.split(end)[0]
        return reason.rstrip(". ") + "."
    return None


def _check_file(path: Optional[str], setting: str) -> None:
    """Refuse a TLS file that is missing, or a certificate file without a PEM certificate."""
    if path is None:
        return
    if not os.path.isfile(path):
        raise ValueError(f"The {setting} file {path} does not exist.")
    # The key file is read when the client connects.
    if "key" in setting:
        return
    try:
        x509.load_pem_x509_certificates(_read_file(path))
    except ValueError:
        raise ValueError(f"The {setting} file {path} holds no valid PEM certificate. Save it again, with scaleout get-ca for a CA certificate.") from None


def _read_file(path: Optional[str]) -> Optional[bytes]:
    """The file's contents, or None when no path is set."""
    if not path:
        return None
    with open(path, "rb") as f:
        return f.read()
