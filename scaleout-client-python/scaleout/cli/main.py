from scaleout.utils.dist import VERSION
import click
import logging


import requests
import webbrowser
import time
import sys
from urllib.parse import urljoin, urlsplit

from scaleout.cli.shared import cli_tls_settings, set_context, get_all_contexts, get_active_context, switch_context, remove_context
from scaleoututil.logging import ScaleoutLogger
from scaleoututil.tls_get_ca import find_ca, fingerprint, host_names, pem
from scaleoututil.tls_settings import TLS_MODE_CHOICES

CONTEXT_SETTINGS = dict(
    # Support -h as a shortcut for --help
    help_option_names=["-h", "--help"],
)


@click.group(
    context_settings=CONTEXT_SETTINGS,
    help="Scaleout command-line interface for starting clients and interacting with API resources such as models, sessions and more.",
    epilog="Use 'scaleout COMMAND --help' for detailed help on a command.",
    no_args_is_help=True,
)
@click.version_option(VERSION)
@click.option(
    "--tls-ca",
    required=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the CA certificate (PEM) that signed the deployment's certificate, for a self-signed or private CA. "
    "'scaleout get-ca' can save it. Read from SCALEOUT_TLS_CA_PATH if not given.",
)
@click.option(
    "--tls-mode",
    required=False,
    default=None,
    type=click.Choice(TLS_MODE_CHOICES),
    help="auto (the default) uses TLS when the deployment does. required uses TLS for every connection and refuses an http:// URL. "
    "Read from SCALEOUT_TLS_MODE if not given.",
)
@click.option(
    "--tls-cert",
    required=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to a client certificate (PEM), for a deployment that requires one. Read from SCALEOUT_TLS_CERT_PATH if not given.",
)
@click.option(
    "--tls-key",
    required=False,
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the unencrypted private key (PEM) of --tls-cert. Read from SCALEOUT_TLS_KEY_PATH if not given.",
)
@click.pass_context
def main(ctx, *, tls_ca, tls_mode, tls_cert, tls_key):
    """:param ctx:"""
    # Enable console logging for CLI usage
    ScaleoutLogger().enable_console_logging(logging.INFO)
    # Global TLS options, read by every command through cli_tls_settings() or cli_edge_client_tls_settings().
    ctx.obj = {"tls_ca_path": tls_ca, "tls_cert_path": tls_cert, "tls_key_path": tls_key, "tls_mode": tls_mode}


@main.command("login")
@click.argument("instance_url")
@click.pass_context
def login(ctx, instance_url):
    instance_url = instance_url.rstrip("/")  # normalize

    # ---- STEP 1: Start login session ----
    init_url = urljoin(instance_url + "/", "api/cli-auth/init")

    tls_settings = cli_tls_settings()
    try:
        tls_settings.check_url(instance_url)
    except ValueError as e:
        click.echo(f"❌ {e}", err=True)
        sys.exit(1)

    try:
        res = requests.post(init_url, timeout=10, **tls_settings.requests_kwargs())
    except Exception as e:
        if not tls_settings.report_certificate_error(e, instance_url):
            click.echo(f"❌ Failed to reach {instance_url}: {e}", err=True)
        sys.exit(1)

    if res.status_code != 200:
        click.echo(f"❌ Server error: {res.text}", err=True)
        sys.exit(1)

    data = res.json()
    request_id = data["requestId"]
    poll_token = data["pollToken"]
    login_url = data["loginUrl"]

    click.echo(f"👉 Opening browser for login:\n   {login_url}\n")
    webbrowser.open(login_url)

    # ---- STEP 2: Poll for login completion ----
    status_url = urljoin(instance_url + "/", "api/cli-auth/status")
    click.echo("⏳ Waiting for you to complete login...")

    start = time.time()
    timeout_seconds = 300  # 5 min expiration

    while True:
        if time.time() - start > timeout_seconds:
            click.echo("❌ Login timed out.", err=True)
            sys.exit(1)

        time.sleep(2)

        poll = requests.get(
            status_url,
            params={
                "requestId": request_id,
                "pollToken": poll_token,
            },
            **cli_tls_settings().requests_kwargs(),
        )

        if poll.status_code != 200:
            continue  # try again

        status = poll.json()

        if status["status"] == "pending":
            continue

        if status["status"] == "error":
            click.echo(f"❌ Login failed: {status.get('message', 'unknown error')}", err=True)
            sys.exit(1)

        if status["status"] == "done":
            refresh_token = status.get("refresh_token") or status["access_token"]
            host = status.get("api_url", instance_url)

            set_context(host=host, token=refresh_token)

            click.echo(f"✅ Logged in successfully to {host}")
            click.echo("🔐 Refresh token stored. Access tokens will be managed automatically.")
            return


@main.command("get-ca")
@click.argument("url")
@click.argument("file", type=click.Path(dir_okay=False))
def get_ca(url, file):
    """Save the CA certificate to trust for the server at URL to FILE (PEM).

    URL is https://host[:port] or host[:port]. Pass FILE with
    'scaleout --tls-ca FILE' or SCALEOUT_TLS_CA_PATH. For a self-signed
    server, the CA certificate is the server's own certificate.
    """
    parts = urlsplit(url if "://" in url else f"https://{url}")
    if parts.scheme != "https" or not parts.hostname:
        raise click.ClickException(f"Give an https:// URL or host[:port], not {url}")
    host, port = parts.hostname, parts.port or 443
    tls_settings = cli_tls_settings()
    try:
        found = find_ca(host, port, tls_settings.cert_path, tls_settings.key_path)
    except OSError as e:
        raise click.ClickException(f"Could not connect to {host}:{port}: {e}") from None
    server = found.server_certificate
    ca = found.ca_certificate
    if ca is None:
        click.echo(f"The server at {host}:{port} has a certificate signed by a CA:")
        click.echo(f"  Issuer:   {found.issuer.rfc4514_string()}")
        click.echo("The server does not send that CA's certificate, and the certificates name no URL to download it from.")
        click.echo("Ask whoever runs the CA for its certificate (PEM), then use:")
        click.echo("  scaleout --tls-ca <ca.pem> <command>")
        sys.exit(1)
    if found.source == "self-signed":
        click.echo(f"The server at {host}:{port} uses a self-signed certificate.")
    else:
        how = "sent by the server" if found.source == "chain" else "downloaded from the URL in the certificate"
        click.echo(f"The server at {host}:{port} has a certificate signed by this CA, {how}:")
    click.echo(f"  Subject:  {ca.subject.rfc4514_string()}")
    click.echo(f"  Expires:  {ca.not_valid_after_utc.date()}")
    click.echo(f"  SHA-256:  {fingerprint(ca)}")
    click.echo(f"The server's certificate names: {', '.join(host_names(server)) or 'no host'}")
    click.echo("Check the SHA-256 fingerprint with the deployment's operator before you trust it.")
    with open(file, "wb") as f:
        f.write(pem(ca))
    click.echo(f"Saved to {file}. Use it with:")
    click.echo(f"  scaleout --tls-ca {file} <command>")
    click.echo(f"  export SCALEOUT_TLS_CA_PATH={file}")


@main.command("context")
@click.argument("selector", required=False)
@click.pass_context
def context_cmd(ctx, selector):
    """Manage CLI contexts.

    Examples:
        scaleout context              # List all contexts
        scaleout context production   # Switch to context named 'production'
        scaleout context 2            # Switch to context at index 2

    """
    contexts = get_all_contexts()
    active = get_active_context()

    # No argument: list all contexts
    if selector is None:
        if not contexts:
            click.echo("No contexts found. Use 'scaleout login' to create a context.")
            return

        click.echo("Available contexts:\n")

        for idx, data in enumerate(contexts):
            name = data.get("name", f"context-{idx}")
            host = data.get("host", "N/A")
            marker = "★" if idx == active else " "
            click.echo(f"  {marker} [{idx}] {name}")
            click.echo(f"      Host: {host}")

        click.echo("\n★ = active context")
        return

    # Argument provided: switch context
    # Check if selector is a number (index-based selection)
    if selector.isdigit():
        idx = int(selector)
        if idx < 0 or idx >= len(contexts):
            click.secho(f"❌ Invalid index {idx}. Available range: 0-{len(contexts) - 1}", fg="red", err=True)
            sys.exit(1)
        target_name = contexts[idx].get("name", f"context-{idx}")
        target_index = idx
    else:
        # Treat as context name
        target_name = selector
        target_index = next((i for i, c in enumerate(contexts) if c.get("name") == target_name), None)

    # Attempt to switch
    if target_index is None:
        click.secho(f"❌ Context '{target_name}' not found.", fg="red", err=True)
        click.echo(f"\nAvailable contexts: {', '.join(c.get('name', f'context-{i}') for i, c in enumerate(contexts))}")
        sys.exit(1)

    if switch_context(target_index):
        context_data = contexts[target_index]
        host = context_data.get("host", "N/A")
        click.echo(f"✅ Switched to context '{target_name}'")
        click.echo(f"   Host: {host}")
    else:
        click.secho(f"❌ Failed to switch to context '{target_name}'", fg="red", err=True)
        sys.exit(1)


@main.command("remove")
@click.argument("selector")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
@click.pass_context
def remove_cmd(ctx, selector, yes):
    """Remove a CLI context.

    Examples:
        scaleout remove production    # Remove context named 'production'
        scaleout remove 2             # Remove context at index 2
        scaleout remove production -y # Remove without confirmation

    """
    contexts = get_all_contexts()
    active = get_active_context()

    if not contexts:
        click.echo("No contexts found.")
        return

    # Check if selector is a number (index-based selection)
    if selector.isdigit():
        idx = int(selector)
        if idx < 0 or idx >= len(contexts):
            click.secho(f"❌ Invalid index {idx}. Available range: 0-{len(contexts) - 1}", fg="red", err=True)
            sys.exit(1)
        target_name = contexts[idx].get("name", f"context-{idx}")
        target_index = idx
    else:
        # Treat as context name
        target_name = selector
        target_index = next((i for i, c in enumerate(contexts) if c.get("name") == target_name), None)

    # Check if context exists
    if target_index is None:
        click.secho(f"❌ Context '{target_name}' not found.", fg="red", err=True)
        click.echo(f"\nAvailable contexts: {', '.join(c.get('name', f'context-{i}') for i, c in enumerate(contexts))}")
        sys.exit(1)

    # Get context info for display
    context_data = contexts[target_index]
    host = context_data.get("host", "N/A")
    is_active = target_index == active

    # Confirmation prompt (unless --yes flag is used)
    if not yes:
        click.echo(f"\nYou are about to remove context '{target_name}':")
        click.echo(f"  Host: {host}")
        if is_active:
            click.echo("  Status: ⚠️  Currently active")
            if len(contexts) > 1:
                click.echo("  Note: Will automatically switch to another context")
            else:
                click.echo("  Note: This is the last context")

        if not click.confirm("\nAre you sure you want to remove this context?"):
            click.echo("❌ Cancelled.")
            return

    # Attempt to remove
    if remove_context(target_index):
        click.echo(f"✅ Removed context '{target_name}'")

        # Show what happened if it was active
        if is_active:
            new_active = get_active_context()
            if new_active:
                click.echo(f"   Switched to context '{new_active}'")
            else:
                click.echo("   No contexts remaining")
    else:
        click.secho(f"❌ Failed to remove context '{target_name}'", fg="red", err=True)
        sys.exit(1)
