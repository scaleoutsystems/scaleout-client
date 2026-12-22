from scaleoututil.helpers.plugins.numpyhelper import Helper


class Helper(Helper):
    """Scaleout helper class for models weights/parameters that can be transformed to numpy ndarrays."""

    def __init__(self):
        """Initialize helper."""
        super().__init__()
        self.name = "binaryhelper"

    def load(self, path, file_type="raw_binary"):
        return super().load(path, file_type)

    def save(self, model, path=None, file_type="raw_binary"):  # ty: ignore[lost-keyword-for-regular-parameter] renaming model to weights would break keyword callers of this public helper
        return super().save(model, path, file_type)
