import socket
import sys

import pytest
from cryptography.hazmat.primitives import serialization

from scaleoututil.tls_get_ca import find_ca, fingerprint, host_names


def test_self_signed_server_is_its_own_ca(certs, servers):
    server = certs("api", dns_names=["api.example.com"], ip=True)
    found = find_ca("127.0.0.1", servers.https(server))
    assert found.source == "self-signed"
    assert found.ca_certificate == server.certificate
    assert host_names(found.server_certificate) == ["api.example.com", "127.0.0.1"]


def test_grpc_server_certificate_is_found(certs, servers):
    server = certs("combiner", ip=True)
    found = find_ca("127.0.0.1", servers.grpc(server))
    assert found.ca_certificate == server.certificate


def test_private_ca_is_downloaded_from_the_issuer_url(certs, servers):
    ca = certs("ca", is_ca=True)
    url = servers.http_file(ca.certificate.public_bytes(serialization.Encoding.DER))
    port = servers.https(certs("api", issuer=ca, ip=True, issuer_url=url))
    found = find_ca("127.0.0.1", port)
    assert found.source == "issuer-url"
    assert fingerprint(found.ca_certificate) == fingerprint(ca.certificate)


def test_private_ca_without_issuer_url_names_the_issuer(certs, servers):
    ca = certs("ca", is_ca=True)
    port = servers.https(certs("api", issuer=ca, ip=True))
    found = find_ca("127.0.0.1", port)
    assert found.ca_certificate is None
    assert found.issuer == ca.certificate.subject


def test_download_that_is_not_the_issuer_is_ignored(certs, servers):
    ca = certs("ca", is_ca=True)
    other = certs("other", is_ca=True)
    with open(other.cert_file, "rb") as f:
        url = servers.http_file(f.read())
    port = servers.https(certs("api", issuer=ca, ip=True, issuer_url=url))
    assert find_ca("127.0.0.1", port).ca_certificate is None


def test_root_sent_by_the_server_is_found_with_python_3_13(certs, servers, tmp_path):
    ca = certs("ca", is_ca=True)
    server = certs("api", issuer=ca, ip=True)
    # The server sends its own certificate followed by the root.
    with open(server.cert_file, "ab") as chain, open(ca.cert_file, "rb") as root:
        chain.write(root.read())
    found = find_ca("127.0.0.1", servers.https(server))
    if sys.version_info < (3, 13):
        assert found.ca_certificate is None
        return
    assert found.source == "chain"
    assert fingerprint(found.ca_certificate) == fingerprint(ca.certificate)


def test_root_after_intermediate_is_found_with_python_3_13(certs, servers):
    ca = certs("ca", is_ca=True)
    intermediate = certs("intermediate", issuer=ca, is_ca=True)
    server = certs("api", issuer=intermediate, ip=True)
    # The server sends its own certificate, the root and then the intermediate.
    with open(server.cert_file, "ab") as chain, open(ca.cert_file, "rb") as root, open(intermediate.cert_file, "rb") as middle:
        chain.write(root.read())
        chain.write(middle.read())
    found = find_ca("127.0.0.1", servers.https(server))
    if sys.version_info < (3, 13):
        assert found.ca_certificate is None
        return
    assert found.source == "chain"
    assert fingerprint(found.ca_certificate) == fingerprint(ca.certificate)


def test_self_signed_certificate_that_did_not_sign_the_chain_is_ignored(certs, servers):
    ca = certs("ca", is_ca=True)
    other = certs("other", is_ca=True)
    url = servers.http_file(ca.certificate.public_bytes(serialization.Encoding.DER))
    server = certs("api", issuer=ca, ip=True, issuer_url=url)
    # The server sends its own certificate followed by an unrelated root.
    with open(server.cert_file, "ab") as chain, open(other.cert_file, "rb") as unrelated:
        chain.write(unrelated.read())
    found = find_ca("127.0.0.1", servers.https(server))
    assert found.source == "issuer-url"
    assert fingerprint(found.ca_certificate) == fingerprint(ca.certificate)


def test_proxy_without_http_scheme_is_refused_before_connecting(monkeypatch):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        port = listener.getsockname()[1]
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.setenv("HTTPS_PROXY", f"https://user:secret@127.0.0.1:{port}")
        with pytest.raises(OSError, match="https"):
            find_ca("example.com", 443, timeout=1)
        # The proxy got no connection, so no credentials either.
        with pytest.raises(BlockingIOError):
            listener.accept()
