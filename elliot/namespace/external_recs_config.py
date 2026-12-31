from typing import Literal, Optional
from pydantic import Field, model_validator

from elliot.namespace.common import BaseConfig
from elliot.namespace.read_config import InteractionsReaderConfig


class ExternalRecsConfig(BaseConfig):
    """Recommendations computed elsewhere (e.g. by another framework, or written by
    Elliot with `meta.save_recs`), evaluated on the test fold as the models are.

    Attributes:
        path (str, optional): The file of the recommendations: one row per (user, item,
            score), the score optional (the file order ranks the items of a user).
        folder (str, optional): A folder of such files, each evaluated on its own
            (in place of `path`).
        name (str, optional): The name the recommendations are reported under (only
            with `path`). Defaults to the file name, without extension.
        id_space (Literal["public", "private"]): Whether the file holds the dataset's
            ids (public) or Elliot's indices of the training users and items (private).
            Defaults to "public".
        reader (InteractionsReaderConfig): How to read the files: separator, header,
            columns (the score is the rating column), extensions and patterns of the
            files of `folder`.
    """

    path: Optional[str] = None
    folder: Optional[str] = None
    name: Optional[str] = None
    id_space: Literal["public", "private"] = "public"
    reader: InteractionsReaderConfig = Field(default_factory=InteractionsReaderConfig, exclude=True)

    @model_validator(mode="after")
    def validate_source(self) -> "ExternalRecsConfig":
        """Check that the recommendations come from a file or from a folder.

        Returns:
            ExternalRecsConfig: The object itself.
        """
        if (self.path is None) == (self.folder is None):
            raise ValueError("External recommendations come either from a file (`path`) "
                             "or from a folder of files (`folder`).")
        if self.folder is not None and self.name is not None:
            raise ValueError("The recommendations of a `folder` are named after their files: "
                             "`name` only applies to a single file (`path`).")
        return self
