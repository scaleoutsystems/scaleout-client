import os
from pathlib import Path

from scaleoututil.env import env_bool

# These settings are read by edge clients. An unrecognized boolean value warns and keeps the
# default rather than stopping a client that is already deployed.
SCALEOUT_ARCHIVE_DIR = os.environ.get("SCALEOUT_ARCHIVE_DIR", "./.scaleout/package_archive")
SCALEOUT_VENV_DIR = os.environ.get("SCALEOUT_VENV_DIR", "./.scaleout/venvs")
SCALEOUT_MODEL_CACHE_DIR = os.environ.get("SCALEOUT_MODEL_CACHE_DIR", "./.scaleout/model_cache")
SCALEOUT_AUTH_SCHEME = os.environ.get("SCALEOUT_AUTH_SCHEME", "Bearer")
# Use a TLS (secure) gRPC channel to the combiner. Secure by default; set to false
# for plaintext deployments (e.g. local dev, or a combiner not fronted by TLS).
# None when unset: the client then follows the TLS mode the combiner reports on assignment.
SCALEOUT_GRPC_SECURE = env_bool("SCALEOUT_GRPC_SECURE", None, strict=False)
SCALEOUT_CUSTOM_URL_PREFIX = os.environ.get("SCALEOUT_CUSTOM_URL_PREFIX", "")
SCALEOUT_PACKAGE_EXTRACT_DIR = os.environ.get("SCALEOUT_PACKAGE_EXTRACT_DIR", "package")
SCALEOUT_GRACEFUL_CLIENT_CONNECTION = env_bool("SCALEOUT_GRACEFUL_GRPC_HANDLING", True, strict=False)
SCALEOUT_CHECK_COMPATIBILITY = env_bool("SCALEOUT_CHECK_COMPATIBILITY", True, strict=False)
SCALEOUT_CLIENT_STATUS_REPORTING = env_bool("SCALEOUT_CLIENT_STATUS_REPORTING", True, strict=False)
SCALEOUT_CLIENT_SEND_TELEMETRY = env_bool("SCALEOUT_CLIENT_SEND_TELEMETRY", True, strict=False)
SCALEOUT_CLIENT_LEGACY_TELEMETRY = env_bool("SCALEOUT_CLIENT_LEGACY_TELEMETRY", False, strict=False)
# Store the client's tokens unencrypted in the token cache so that a restarted client can reuse them.
SCALEOUT_PERSIST_TOKENS = env_bool("SCALEOUT_PERSIST_TOKENS", True, strict=False)
# Log to the console even at the default log level.
SCALEOUT_LOG_CONSOLE = env_bool("SCALEOUT_LOG_CONSOLE", False, strict=False)
SCALEOUT_CLIENT_TASK_POLLING_INTERVAL = int(os.environ.get("SCALEOUT_CLIENT_TASK_POLLING_INTERVAL", "5"))

SCALEOUT_UTIL_INSTALL_SPEC = os.environ.get("SCALEOUT_UTIL_INSTALL_SPEC")
SCALEOUT_CLIENT_INSTALL_SPEC = os.environ.get("SCALEOUT_CLIENT_INSTALL_SPEC")


def get_model_cache_dir():
    return Path(SCALEOUT_MODEL_CACHE_DIR).resolve().as_posix()


def get_archive_dir():
    return Path(SCALEOUT_ARCHIVE_DIR).resolve().as_posix()


def get_venv_dir():
    return Path(SCALEOUT_VENV_DIR).resolve().as_posix()
