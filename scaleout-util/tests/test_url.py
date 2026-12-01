import pytest

from scaleoututil.utils.url import build_url, default_scheme, parse_url


@pytest.mark.parametrize(
    ("host", "port", "expected"),
    [
        ("scaleout.example.com", None, "https"),
        ("scaleout.example.com", 8443, "https"),
        ("scaleout.example.com", 443, "https"),
        ("localhost", None, "http"),
        ("127.0.0.1", 8092, "http"),
        ("localhost", 443, "https"),
        ("localhost", "443", "https"),
        ("127.0.0.2", 8092, "http"),
        ("::1", 8092, "http"),
        ("[::1]", None, "http"),
        ("LOCALHOST", None, "http"),
        ("api.localhost", None, "http"),
        ("localhost.example.com", None, "https"),
        ("10.0.0.5", None, "https"),
        ("2001:db8::1", None, "https"),
    ],
)
def test_default_scheme(host, port, expected):
    assert default_scheme(host, port) == expected


@pytest.mark.parametrize("url", ["[::1]:8092", "http://[::1]:8092", "https://[2001:db8::1]"])
def test_ipv6_url_keeps_its_brackets(url):
    scheme, host, port, _ = parse_url(url)
    rebuilt = build_url(scheme or default_scheme(host, port), host, port, "")
    assert parse_url(rebuilt)[1:3] == (host, port), rebuilt
