from typing import Dict, List, Tuple

import numpy as np

from enum import Enum


class RoundType(Enum):
    TRAINING = "training"
    VALIDATION = "validation"


class ServerFunctionsBase:
    """Base class that defines the structure for the Server Functions. Override these functions
    to add to the server workflow.
    """

    def client_selection(self, client_ids: List[str], round_type: RoundType) -> List:
        """Returns a list of client_id's of which clients to be used for the next training request.

        **Arguments**

        - **client_ids**: A list of client_ids for all connected clients.
        - **round_type**: Enum for what type of round it is

        **Returns**

        - **list[str]**: A list of client ids for which clients should be chosen for the next training round.
        """
        raise NotImplementedError

    def client_settings(self, global_model: List[np.ndarray]) -> Dict:
        """Returns metadata related to the model, which gets distributed to the clients.
        The dictionary may only contain primitive types.

        **Arguments**

        - **global_model**: A list of parameters representing the global
          model for the upcomming round.

        **Returns**

        - **dict**: A dictionary containing metadata information, supporting only primitive python types.
        """
        raise NotImplementedError

    def aggregate(self, previous_global: List[np.ndarray], client_updates: Dict[str, Tuple[List[np.ndarray], Dict]]) -> List[np.ndarray]:
        """Aggregates a list of parameters from clients.

        **Arguments**

        - **previous_global**: A list of parameters representing the global
          model from the previous round.
        - **client_updates**: A dictionary where the key is client ID,
          pointing to a tuple with the first element being client parameter and second element
          being the clients metadata.

        **Returns**

        - **list[np.ndarray]**: A list of numpy arrays representing the aggregated
          parameters across all clients.
        """
        raise NotImplementedError

    def incremental_aggregate(self, client_id: str, model: List[np.ndarray], client_metadata: Dict, previous_global: List[np.ndarray]):
        """Aggregates a list of parameters from clients.

        **Arguments**

        - **client_id**: the id of the client sending the model.
        - **model**: A list of parameters representing a model as numpy arrays.
        - **client_metadata**: A dictionary containing metadata from the client update.
        - **previous_global**: A list of parameters representing the previous global model as numpy arrays.

        **Returns**

        - **list[np.ndarray]**: A list of numpy arrays representing the aggregated
          parameters across all clients.
        """

    def get_incremental_aggregate_model(self) -> List[np.ndarray]:
        """Returns the current running model.

        **Returns**

        - **list[np.ndarray]**: A list of numpy arrays representing the aggregated
          parameters across all clients.
        """
        raise NotImplementedError


# base implementation
class ServerFunctions(ServerFunctionsBase):
    pass
