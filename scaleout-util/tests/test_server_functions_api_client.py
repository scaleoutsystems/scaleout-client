from scaleoututil.serverfunctions import allowed_import


def test_api_client_uses_http_for_the_api_server():
    allowed_import.configure_api_client(host="scaleout-api-server", port=8092)

    client = allowed_import._get_api_client()

    assert client.secure is False
