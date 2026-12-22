"""Certificates and TLS servers on 127.0.0.1 for the TLS tests."""

import datetime
import http.server
import ipaddress
import ssl
import threading
from concurrent import futures
from dataclasses import dataclass
from typing import List, Optional

import grpc
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


@dataclass
class Issued:
    """A certificate, its key, and the PEM files they are written to."""

    certificate: x509.Certificate
    key: ec.EllipticCurvePrivateKey
    cert_file: str
    key_file: str


def issue(
    tmp_path,
    name: str,
    *,
    issuer: Optional[Issued] = None,
    is_ca: bool = False,
    dns_names: List[str] = (),
    ip: bool = False,
    issuer_url: Optional[str] = None,
) -> Issued:
    """A certificate for name, self-signed when issuer is None."""
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer.certificate.subject if issuer else subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
    )
    alt_names = [x509.DNSName(dns) for dns in dns_names]
    if ip:
        alt_names.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
    if alt_names:
        builder = builder.add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
    if issuer_url:
        access = x509.AccessDescription(x509.oid.AuthorityInformationAccessOID.CA_ISSUERS, x509.UniformResourceIdentifier(issuer_url))
        builder = builder.add_extension(x509.AuthorityInformationAccess([access]), critical=False)
    certificate = builder.sign(issuer.key if issuer else key, hashes.SHA256())
    cert_file = tmp_path / f"{name}.crt"
    key_file = tmp_path / f"{name}.key"
    cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return Issued(certificate, key, str(cert_file), str(key_file))


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    """Connect to the test servers directly, whatever proxy the environment names."""
    for name in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


def start_grpc_server(server_cert: Issued) -> int:
    """A gRPC server on 127.0.0.1 presenting server_cert. Returns its port."""
    with open(server_cert.key_file, "rb") as k, open(server_cert.cert_file, "rb") as c:
        credentials = grpc.ssl_server_credentials([(k.read(), c.read())])
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    port = server.add_secure_port("127.0.0.1:0", credentials)
    server.start()
    _servers.append(server.stop)
    return port


def start_https_server(server_cert: Issued) -> int:
    """An HTTPS server on 127.0.0.1 presenting server_cert. Returns its port."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(server_cert.cert_file, server_cert.key_file)
    server = _QuietServer(("127.0.0.1", 0), _OkHandler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _servers.append(lambda _grace: server.shutdown())
    return server.server_port


def start_http_file_server(content: bytes) -> str:
    """An HTTP server on 127.0.0.1 serving content at every path. Returns its URL."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    server = _QuietServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _servers.append(lambda _grace: server.shutdown())
    return f"http://127.0.0.1:{server.server_port}/ca.crt"


class _QuietServer(http.server.HTTPServer):
    """An HTTP server that ignores clients that close the connection early."""

    def handle_error(self, request, client_address):
        pass


class _OkHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, format, *args):
        pass


_servers: list = []


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    while _servers:
        _servers.pop()(0)


@pytest.fixture
def certs(tmp_path):
    """issue() bound to the test's temporary directory."""
    return lambda name, **kwargs: issue(tmp_path, name, **kwargs)


@pytest.fixture
def servers():
    """The server starters, as attributes."""

    class Servers:
        grpc = staticmethod(start_grpc_server)
        https = staticmethod(start_https_server)
        http_file = staticmethod(start_http_file_server)

    return Servers
