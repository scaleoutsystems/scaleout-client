"""Find the CA certificate that a client must trust to verify a server.

A server sends its own certificate and usually the intermediate CA
certificates, but rarely the root. The CA certificate is found in this order:

- A self-signed server certificate is its own CA.
- A self-signed certificate in the chain the server sends, reached from the
  server certificate through issuer signatures. Python 3.13 or later is
  needed to read the chain.
- The issuer's certificate, downloaded from the URL a certificate names in
  its Authority Information Access extension, followed up to a self-signed
  certificate.

Nothing is verified here: the caller shows the CA certificate's fingerprint,
and the user compares it with the one the deployment's operator gives.
"""

import base64
import socket
import ssl
import urllib.request
import warnings
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import unquote, urlsplit

import requests
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.serialization import pkcs7
from cryptography.x509.oid import AuthorityInformationAccessOID

# Issuer certificates followed through URLs before giving up.
MAX_ISSUER_DOWNLOADS = 5


@dataclass(frozen=True)
class FoundCa:
    """The certificates a server presents, and the CA certificate that signed them when it was found.

    :param server_certificate: The server's own certificate.
    :param ca_certificate: The self-signed CA certificate, or None when it was not found.
    :param source: How the CA certificate was found: ``self-signed``, ``chain`` or ``issuer-url``.
    :param issuer: The issuer of the last certificate found, when the CA certificate was not found.
    """

    server_certificate: x509.Certificate
    ca_certificate: Optional[x509.Certificate]
    source: Optional[str]
    issuer: Optional[x509.Name]


def find_ca(host: str, port: int, cert_path: Optional[str] = None, key_path: Optional[str] = None, timeout: float = 10) -> FoundCa:
    """Connect to host:port and find the CA certificate of the certificate it presents."""
    chain = fetch_chain(host, port, cert_path, key_path, timeout)
    server_certificate = chain[0]
    # A self-signed server certificate is its own CA.
    if is_self_signed(server_certificate):
        return FoundCa(server_certificate, server_certificate, "self-signed", None)
    certificate = _follow_chain(server_certificate, chain[1:])
    if is_self_signed(certificate):
        return FoundCa(server_certificate, certificate, "chain", None)
    # Follow the issuer URLs from the last certificate the chain reached.
    for _ in range(MAX_ISSUER_DOWNLOADS):
        issuer = _download_issuer(certificate, timeout)
        if issuer is None:
            break
        certificate = issuer
        if is_self_signed(certificate):
            return FoundCa(server_certificate, certificate, "issuer-url", None)
    return FoundCa(server_certificate, None, None, certificate.issuer)


def fetch_chain(host: str, port: int, cert_path: Optional[str], key_path: Optional[str], timeout: float) -> List[x509.Certificate]:
    """The certificates host:port presents, its own first. Without Python 3.13, only its own."""
    # Connect without checking the certificate: finding the certificate to trust is the point.
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    # gRPC servers expect HTTP/2.
    context.set_alpn_protocols(["h2", "http/1.1"])
    if cert_path:
        context.load_cert_chain(cert_path, key_path)
    with _open_socket(host, port, timeout) as sock, context.wrap_socket(sock, server_hostname=host) as tls:
        server_certificate = tls.getpeercert(binary_form=True)
        sent = []
        # Python 3.13 and later can read every certificate the server sent.
        if hasattr(tls, "get_unverified_chain"):
            sent = tls.get_unverified_chain() or []
    chain = []
    for certificate in sent:
        chain.append(x509.load_der_x509_certificate(_der(certificate)))
    if not chain:
        chain.append(x509.load_der_x509_certificate(server_certificate))
    return chain


def _follow_chain(certificate: x509.Certificate, others: List[x509.Certificate]) -> x509.Certificate:
    """The last certificate reached from certificate by following issuer signatures through others.

    The server can send certificates in any order, and some that signed nothing in its chain.
    """
    remaining = list(others)
    while not is_self_signed(certificate):
        issuer = _find_issuer(certificate, remaining)
        if issuer is None:
            break
        remaining.remove(issuer)
        certificate = issuer
    return certificate


def _find_issuer(certificate: x509.Certificate, candidates: List[x509.Certificate]) -> Optional[x509.Certificate]:
    """The candidate that signed certificate, or None."""
    for candidate in candidates:
        try:
            certificate.verify_directly_issued_by(candidate)
        except (ValueError, TypeError, InvalidSignature):
            continue
        return candidate
    return None


def is_self_signed(certificate: x509.Certificate) -> bool:
    """Whether the certificate is signed by its own key."""
    if certificate.issuer != certificate.subject:
        return False
    try:
        certificate.verify_directly_issued_by(certificate)
    except (ValueError, TypeError, InvalidSignature):
        return False
    return True


def pem(certificate: x509.Certificate) -> bytes:
    """The certificate in PEM."""
    return certificate.public_bytes(serialization.Encoding.PEM)


def fingerprint(certificate: x509.Certificate) -> str:
    """The SHA-256 fingerprint, as colon-separated hex."""
    return certificate.fingerprint(hashes.SHA256()).hex(":").upper()


def host_names(certificate: x509.Certificate) -> List[str]:
    """The DNS names and IP addresses the certificate is issued for, or else its common name."""
    found = []
    try:
        alternative_names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        for attribute in certificate.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME):
            found.append(attribute.value)
        return found
    found.extend(alternative_names.get_values_for_type(x509.DNSName))
    for address in alternative_names.get_values_for_type(x509.IPAddress):
        found.append(str(address))
    # Each name once, in the certificate's order.
    return list(dict.fromkeys(found))


def _der(certificate) -> bytes:
    """A certificate from get_unverified_chain() as DER."""
    if isinstance(certificate, bytes):
        return certificate
    return certificate.public_bytes(ssl._ssl.ENCODING_DER)


def _download_issuer(certificate: x509.Certificate, timeout: float) -> Optional[x509.Certificate]:
    """The certificate that issued certificate, from the URL in it. None when it names no URL or the download fails."""
    try:
        access = certificate.extensions.get_extension_for_class(x509.AuthorityInformationAccess).value
    except x509.ExtensionNotFound:
        return None
    for description in access:
        if description.access_method != AuthorityInformationAccessOID.CA_ISSUERS:
            continue
        url = description.access_location.value
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
        except requests.RequestException:
            continue
        for issuer in _load_certificates(response.content):
            # Only a certificate that actually signed this one.
            try:
                certificate.verify_directly_issued_by(issuer)
            except (ValueError, TypeError, InvalidSignature):
                continue
            return issuer
    return None


def _load_certificates(data: bytes) -> List[x509.Certificate]:
    """Certificates from a download: DER, PEM or a PKCS#7 bundle."""
    loaders = (
        lambda d: [x509.load_der_x509_certificate(d)],
        x509.load_pem_x509_certificates,
        pkcs7.load_der_pkcs7_certificates,
        pkcs7.load_pem_pkcs7_certificates,
    )
    for load in loaders:
        try:
            # Some CAs publish PKCS#7 bundles in BER rather than DER, which loads with a warning.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return load(data)
        except ValueError:
            continue
    return []


def _open_socket(host: str, port: int, timeout: float) -> socket.socket:
    """A TCP connection to host:port, through the HTTPS proxy from the environment when one applies."""
    proxy = urllib.request.getproxies().get("https")
    if not proxy or urllib.request.proxy_bypass(host):
        return socket.create_connection((host, port), timeout=timeout)
    parts = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
    # Only a plain HTTP proxy is supported. Refuse others before the proxy credentials are sent.
    if parts.scheme.lower() != "http":
        raise OSError(f"The HTTPS proxy {parts.hostname} uses {parts.scheme}://, but only http:// proxies are supported")
    sock = socket.create_connection((parts.hostname, parts.port or 80), timeout=timeout)
    request = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n"
    if parts.username:
        credentials = base64.b64encode(f"{unquote(parts.username)}:{unquote(parts.password or '')}".encode()).decode()
        request += f"Proxy-Authorization: Basic {credentials}\r\n"
    sock.sendall((request + "\r\n").encode())
    response = b""
    while b"\r\n\r\n" not in response:
        data = sock.recv(4096)
        if not data:
            break
        response += data
    status = response.split(b"\r\n", 1)[0].decode(errors="replace")
    if " 200 " not in f"{status} ":
        sock.close()
        raise OSError(f"The proxy {parts.hostname} refused to connect to {host}:{port}: {status}")
    return sock
