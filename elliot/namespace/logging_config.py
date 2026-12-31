import logging as pylog
from typing import Any

from pydantic import Field, field_validator

from elliot.namespace.common import BaseConfig


class LoggingConfig(BaseConfig):
    """Logging configuration: what the terminal and the log file (in `log/`) receive.
    Whether the terminal shows the progress at all is the experiment's `verbose`.

    Attributes:
        console_level (str): The lowest level the terminal shows. Defaults to "INFO".
        file_level (str): The lowest level the log file keeps. Defaults to "DEBUG".
        max_bytes (int): The size of a log file before it is rotated. Defaults to 5 MB.
        backup_count (int): The rotated log files kept. Defaults to 5.
        json_file_logs (bool): Whether the log file holds a JSON object per line.
            Defaults to True.
        include_location (bool): Whether every message carries the file and line
            logging it. Defaults to True.
        color_console (bool): Whether the terminal is colored. Defaults to True.
        app_name (str): The name of the application, in the messages and in the name of
            the log file. Defaults to "elliot".
    """

    console_level: str = "INFO"
    file_level: str = "DEBUG"
    max_bytes: int = Field(default=5_000_000, ge=0)
    backup_count: int = Field(default=5, ge=0)
    json_file_logs: bool = True
    include_location: bool = True
    color_console: bool = True
    app_name: str = "elliot"

    @field_validator("console_level", "file_level", mode="before")
    @classmethod
    def check_level(cls, value: Any) -> str:
        """Validate a logging level, a name in any case.

        Args:
            value (Any): The level.

        Returns:
            str: The name of the level, in upper case.

        Raises:
            ValueError: If it is not the name of a level.
        """
        allowed = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if not isinstance(value, str) or value.upper() not in allowed:
            raise ValueError(f"A logging level must be one of {allowed}, not {value!r}.")
        return value.upper()

    def level(self, name: str) -> int:
        """The numeric value of one of the levels (`console_level`, `file_level`).

        Args:
            name (str): The field.

        Returns:
            int: The level, as the `logging` module numbers it.
        """
        return pylog.getLevelName(getattr(self, name))
