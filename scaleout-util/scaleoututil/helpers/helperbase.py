from abc import ABC, abstractmethod


class HelperBase(ABC):
    """Abstract class defining helpers."""

    def __init__(self):
        """Initialize helper."""
        self.name = self.__class__.__name__

    @abstractmethod
    def increment_average(self, m1, m2, n, N):
        """Compute one increment of incremental weighted averaging.

        :param m1: Current model weights in array-like format.
        :param m2: New model weights in array-like format.
        :param n: Number of examples in new model.
        :param N: Total number of examples.
        :return: Incremental weighted average of model weights.
        """

    @abstractmethod
    def save(self, weights, path):
        """Serialize weights to file. The serialized model must be a single binary object.

        :param weights: Weights in array-like format.
        :param path: Path to file.

        """

    @abstractmethod
    def load(self, path):
        """Load weights from file or filelike.

        :param path: file path, filehandle, filelike.
        :return: Weights in array-like format.
        """
