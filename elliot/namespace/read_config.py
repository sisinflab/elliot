from typing import Dict, Literal, List, Optional, Union
from pydantic import Field, field_validator

from elliot.namespace.common import BaseConfig, normalize_ext, get_default_value


# Fixed dtypes of the interaction columns
ID_DTYPE = "string"
VALUE_DTYPE = "float"


class Columns(BaseConfig):
    """Columns sub-configuration.

    Attributes:
        user_id_col (Union[str, int]): Name (or index) of the user ID column. Defaults to 'userId'.
        item_id_col (Union[str, int]): Name (or index) of the item ID column. Defaults to 'itemId'.
        rating_col (Union[str, int]): Name (or index) of the rating column. Defaults to 'rating'.
        timestamp_col (Union[str, int]): Name (or index) of the timestamp column. Defaults to 'timestamp'.
    """

    user_id_col: Union[str, int] = "userId"
    item_id_col: Union[str, int] = "itemId"
    rating_col: Union[str, int] = "rating"
    timestamp_col: Union[str, int] = "timestamp"


class BaseReaderConfig(BaseConfig):
    """Base data reader configuration.

    Attributes:
        ext (List[str], optional): List of valid file extensions for reading. Defaults to None.
        patterns (str, optional): Filename patterns to match (e.g., "*.tsv"). Defaults to None.
        encoding (str): File encoding. Defaults to "utf-8".
    """

    ext: Optional[List[str]] = None
    patterns: Optional[str] = None
    encoding: str = "utf-8"

    @field_validator("ext", mode="after")
    @classmethod
    def normalize_ext(cls, v: List[str]) -> List[str]:
        """Validate and normalize a list of file extensions.

        Args:
            v (List[str]): List of file extensions to normalize.

        Returns:
            List[str]: Normalized list of file extensions.
        """
        normalized = set(normalize_ext(e) for e in v)
        return list(normalized)


class TabularReaderConfig(BaseReaderConfig):
    """Tabular data reader configuration.

    Attributes:
        header (bool): Whether the input file contains a header row. Defaults to False.
        columns (List[Union[str, int]], optional): List of column names or indices
            to select. Defaults to None.
        sep (str): Column separator used in the input file. Defaults to "\\t".
        ext (List[str]): List of valid file extensions for reading. Defaults to [".tsv", ".csv"].
    """

    header: bool = False
    columns: Optional[List[Union[str, int]]] = None
    sep: str = "\t"
    ext: List[str] = [".tsv", ".csv"]


class InteractionsReaderConfig(TabularReaderConfig):
    """Interactions data reader configuration.

    Attributes:
        columns (Labels): Object containing column labels.
    """

    columns: Columns = Field(default_factory=Columns)

    def column_names(self) -> List[Union[str, int]]:
        """Return the list of names of the columns to read.

        Returns:
            List[Union[str, int]]: The list of column names.
        """
        return [
            self.columns.user_id_col,
            self.columns.item_id_col,
            self.columns.rating_col,
            self.columns.timestamp_col,
        ]

    def column_dtypes(self) -> Dict[Union[str, int], str]:
        """Return a dictionary mapping column names to their (fixed) data types.

        Returns:
            Dict[Union[str, int], str]: A dictionary where keys are column names and values
                are corresponding data types.
        """
        column_dtypes = [ID_DTYPE, ID_DTYPE, VALUE_DTYPE, VALUE_DTYPE]
        return dict(zip(self.column_names(), column_dtypes))


class SequenceColumns(BaseConfig):
    """Sequence columns sub-configuration.

    Attributes:
        user_id_col (Union[str, int]): Name (or index) of the user identifier column. Defaults to 'user'.
        sequence_col (Union[str, int]): Name (or index) of the column containing the serialized
            sequence. Only used when `format` is 'inline'. Defaults to 'sequence'.
        timestamp_col (Union[str, int], optional): Name (or index) of the timestamp column,
            if present. Only used when `format` is 'inline'. Defaults to None.
        meta_cols (List[Union[str, int]], optional): Additional metadata columns to keep.
            Only used when `format` is 'inline'. Defaults to None.
    """

    user_id_col: Union[str, int] = "userId"
    sequence_col: Union[str, int] = "sequence"
    timestamp_col: Optional[Union[str, int]] = "timestamp"
    meta_cols: Optional[List[Union[str, int]]] = None


class SequenceReaderConfig(TabularReaderConfig):
    """Sequential interaction data reader configuration.

    Attributes:
        header (bool): Whether the input file contains a header row. Defaults to True.
        columns (SequenceColumns): Object containing the sequence column labels.
        format (str): Layout of the input file, either 'wide' or 'inline'. Defaults to 'wide'.
        sequence_sep (str): Separator used inside the serialized sequence string. Only used
            when `format` is 'inline'. Defaults to ' '.
    """

    header: bool = True
    columns: SequenceColumns = Field(default_factory=SequenceColumns)
    format: Literal["wide", "inline"] = "wide"
    sequence_sep: str = " "

    def column_names(self) -> List[Union[str, int]]:
        """Return the ordered list of names (or indices) of the columns to read.

        For `format="inline"`, the order is [user, sequence, timestamp, *meta]
        (timestamp and meta entries are only included when configured). For
        `format="wide"`, only the user column is returned, since the remaining
        tokens of each row are treated as the interaction sequence.

        Returns:
            List[Union[str, int]]: The list of column names or indices.
        """
        names = [self.columns.user_id_col]

        if self.format == "inline":
            names.append(self.columns.sequence_col)
            if self.columns.timestamp_col is not None:
                names.append(self.columns.timestamp_col)
            names.extend(self.columns.meta_cols or [])

        return names

    def column_dtypes(self) -> Dict[Union[str, int], str]:
        """Return a dictionary mapping column names (or indices) to their (fixed) data
        types: the user id and the raw inline sequence are strings (the sequence's items
        are split out of it as strings too), the timestamp is a float.

        Returns:
            Dict[Union[str, int], str]: A dictionary where keys are column names/indices
                and values are the corresponding data types.
        """
        column_dtypes = [ID_DTYPE]

        if self.format == "inline":
            column_dtypes.append(ID_DTYPE)
            if self.columns.timestamp_col is not None:
                column_dtypes.append(VALUE_DTYPE)

        return dict(zip(self.column_names(), column_dtypes))


class JSONReaderConfig(BaseReaderConfig):
    """JSON data reader configuration.

    Attributes:
        ext (List[str]): List of valid file extensions for reading. Defaults to [".json"].
    """

    ext: List[str] = [".json"]


class ModelReaderConfig(BaseReaderConfig):
    """Model reader configuration.

    Attributes:
        ext (List[str]): List of valid file extensions for reading. Defaults to [".pt", ".pth"].
    """

    ext: List[str] = [".pt", ".pth"]


class NumpyReaderConfig(BaseReaderConfig):
    """Numpy reader configuration.

    Attributes:
        ext (List[str]): List of valid file extensions for reading. Defaults to [".npy"].
    """

    ext: List[str] = [".npy"]


class GeneralReaderConfig(TabularReaderConfig, ModelReaderConfig, NumpyReaderConfig):
    """General reader configuration.

    Attributes:
        ext (List[str]): List of valid file extensions for reading.
            Defaults to [".tsv", ".csv", ".json", ".pt", ".pth", ".npy"].
    """

    ext: List[str] = (
        list(get_default_value(TabularReaderConfig, "ext") or []) +
        list(get_default_value(JSONReaderConfig, "ext") or []) +
        list(get_default_value(ModelReaderConfig, "ext") or []) +
        list(get_default_value(NumpyReaderConfig, "ext") or [])
    )
