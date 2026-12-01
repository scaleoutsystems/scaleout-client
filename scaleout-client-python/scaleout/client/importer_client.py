"""Client module for handling client operations in the Scaleout network."""

import os
import time
from datetime import datetime
from typing import Optional, Tuple, Callable
from scaleout.client.connect import ClientOptions, get_url
from scaleout.client.grpc_edge_client_runtime import GrpcEdgeClientRuntime
from scaleout.client.package_runtime import restart_with_venv_and_package
from scaleoututil.logging import ScaleoutLogger
from scaleoututil.tls_settings import TlsSettings
from scaleout.client.edge_client import ConnectToApiResult, EdgeClient, GrpcConnectionOptions
from scaleout.client.importer_package_runtime import ImporterPackageRuntime, get_compute_package_dir_path


class ImporterClient:
    """Client for interacting with the Scaleout network."""

    def __init__(
        self,
        *,
        api_url: str,
        client_obj: ClientOptions,
        combiner_host: Optional[str] = None,
        combiner_port: Optional[int] = None,
        access_token: Optional[str] = None,
        refresh_token: Optional[str] = None,
        package_checksum: Optional[str] = None,
        package_name: Optional[str] = None,
        helper_type: Optional[str] = None,
        startup_path: Optional[str] = None,
        managed_env: Optional[bool] = False,
        token_refresh_callback: Optional[Callable[[str, str, datetime], None]] = None,
        tls_settings: Optional[TlsSettings] = None,
    ) -> None:
        """Initialize the Client. ``tls_settings`` defaults to ``TlsSettings.for_edge_client()``."""
        self.tls_settings = tls_settings or TlsSettings.for_edge_client()
        self.api_url = api_url
        self.combiner_host = combiner_host
        self.combiner_port = combiner_port
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.client_obj = client_obj
        self.package_checksum = package_checksum
        self.package_name = package_name
        self.helper_type = helper_type

        package_path, archive_path = get_compute_package_dir_path()
        self.package_runtime = ImporterPackageRuntime(package_path, archive_path, self.tls_settings)

        self.managed_env = managed_env
        self.fedn_api_url = get_url(self.api_url)

        self.edge_client: EdgeClient = None

        self.helper = None
        self.startup_path = startup_path

        self.token_refresh_callback = token_refresh_callback

    def _connect_to_api(self) -> Tuple[bool, Optional[dict]]:
        """Connect to the API and handle retries."""
        result = None
        response = None

        while not result or result == ConnectToApiResult.ComputePackageMissing:
            if result == ConnectToApiResult.ComputePackageMissing:
                ScaleoutLogger().info("Retrying in 3 seconds")
                time.sleep(3)
            result, response = self.edge_client.connect_to_api(
                url=self.fedn_api_url, json=self.client_obj.to_json(), token=self.refresh_token, token_refresh_callback=self.token_refresh_callback
            )

        if result == ConnectToApiResult.Assigned:
            return True, response

        return False, None

    def start(self) -> None:
        """Start the client."""
        client_runtime = GrpcEdgeClientRuntime(tls_settings=self.tls_settings)
        self.edge_client = EdgeClient(runtime=client_runtime)

        if self.combiner_host and self.combiner_port:
            combiner_config = GrpcConnectionOptions(host=self.combiner_host, port=self.combiner_port)
        else:
            success, combiner_config = self._connect_to_api()
            if not success:
                return
        if self.client_obj.package == "remote":
            # Get access token from edge_client's TokenManager
            access_token = self.edge_client.get_access_token() if self.edge_client else None
            success = self.package_runtime.load_remote_compute_package(url=self.fedn_api_url, token=access_token, pkg_name=self.package_name)
            if not success:
                return
        else:
            success = self.package_runtime.load_local_compute_package(os.path.join(os.getcwd(), "client"))
            if not success:
                return

        self.edge_client.package_path = self.package_runtime.package_path

        if self.managed_env:
            ScaleoutLogger().info("Using managed environment")
            try:
                self.package_runtime.create_runtime_env()
            except Exception as e:
                ScaleoutLogger().error(f"Failed to manage runtime environment: {e}")
                ScaleoutLogger().error("Client exiting...")
                return
            if self.package_runtime.requires_restart:
                restart_with_venv_and_package(self.package_runtime.python_env.path)  # This command will not return if successfull
            else:
                ScaleoutLogger().info("Managed environment is active and verified.")
        else:
            ScaleoutLogger().info("Managed environment is disabled, running in current environment.")

        success = self.edge_client.init_grpchandler(
            config=combiner_config, token=self.refresh_token, url=self.fedn_api_url, token_refresh_callback=self.token_refresh_callback
        )
        if not success:
            return

        success = self.package_runtime.run_startup(self.edge_client)
        if not success:
            return

        self.edge_client.run()

    def load_compute_package(self, url, token, pkg_name, validate, clear_untracked):
        pass
