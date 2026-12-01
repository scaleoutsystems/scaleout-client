import ipaddress
from typing import Optional, Union
import urllib.parse


def build_url(scheme: str, host: str, port: Optional[Union[str, int]], endpoint: str) -> str:
    """Build a URL from its components."""
    if not host:
        return ""
    host = url_host(host)
    if scheme:
        url = f"{scheme}://{host}"
    else:
        url = f"{host}"
    if port:
        url += f":{int(port)}"
    if endpoint is not None:
        endpoint = endpoint.lstrip("/")
    if endpoint:
        url += "/"
        url += endpoint
    return url


def url_host(host: str) -> str:
    """The host as written in a URL: an IPv6 address in brackets, so its colons are not read as a port."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def is_local_host(host: str) -> bool:
    """Whether host names this machine: localhost, a name under .localhost, or a loopback address.

    The name is not looked up, so the answer does not depend on DNS or on the network.
    """
    host = host.strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def default_scheme(host: str, port: Optional[Union[str, int]]) -> str:
    """The scheme for a URL to the deployment that does not name one.

    Every client, the SDK and the CLI, uses this one rule.
    """
    # Port 443 is the HTTPS port, also on a local host.
    if port is not None and int(port) == 443:
        return "https"
    # A deployment on the local host usually runs without TLS.
    if is_local_host(host):
        return "http"
    # Any other deployment is reached over HTTPS.
    return "https"


def assemble_endpoint_url(*parts: str, **kwargs) -> str:
    """Assemble endpoint URL from parts and query parameters.

    Args:
        *parts: Parts of the URL to be joined.
        **kwargs: Query parameters to be appended to the URL.

    Returns:
        The assembled URL as a string.

    """
    # Remove trailing slashes but keep final part's trailing slash if present
    if parts:
        url = "/".join(part.strip("/") for part in parts[:-1] if part)
        if len(parts) > 1:
            url += "/"
        url += parts[-1].lstrip("/")
    else:
        url = ""
    if kwargs:
        url += "?" + urllib.parse.urlencode(kwargs)
    return url


def parse_url(url: str):
    """Extract protocol, host, and port from a given URL."""
    if "://" not in url:
        url = f"http://{url}"
        no_protocol = True
    else:
        no_protocol = False

    urlparse_result = urllib.parse.urlparse(url)
    if urlparse_result.scheme not in ["http", "https"]:
        raise ValueError(f"Unsupported URL scheme: {urlparse_result.scheme}")

    if no_protocol and urlparse_result.scheme == "http":
        urlparse_result = urlparse_result._replace(scheme=None)

    protocol = urlparse_result.scheme
    host = urlparse_result.hostname
    port = urlparse_result.port
    path = urlparse_result.path.strip("/")

    return protocol, host, port, path
