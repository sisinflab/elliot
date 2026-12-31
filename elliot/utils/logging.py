import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import sys
import uuid
from typing import Any, Dict, Iterable, Optional, Union, TYPE_CHECKING

from tqdm import tqdm

from elliot.utils.folder import check_dir, path_absolute, path_joiner, path_resolver

if TYPE_CHECKING:
    from elliot.namespace import LoggingConfig

folder_log = path_resolver(path_joiner("log"))

LOG_RECORD_BASE_KEYS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
    "asctime",
    "stacklevel",
}


class _LoggerState:
    def __init__(self) -> None:
        self.run_id: str = ""
        self.log_dir: str = ""
        self.log_file: str = ""
        self.config: Optional["LoggingConfig"] = None
        self.initialized: bool = False
        self.verbose: bool = True
        self.console_handler: Optional[logging.Handler] = None


STATE = _LoggerState()


def _generate_run_id() -> str:
    timestamp = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{timestamp}-{suffix}"


class StructuredFormatter(logging.Formatter):
    LEVEL_EMOJI = {
        logging.DEBUG: "🧩",
        logging.INFO: "🟢",
        logging.WARNING: "⚠️",
        logging.ERROR: "💥",
        logging.CRITICAL: "🛑",
    }

    def __init__(
        self,
        *,
        json_output: bool,
        app_name: str,
        run_id: str,
        include_location: bool = True,
        color: bool = True,
    ) -> None:
        super().__init__()
        self.json_output = json_output
        self.app_name = app_name
        self.run_id = run_id
        self.include_location = include_location
        self.color = color and not json_output

    @staticmethod
    def _utc_timestamp(record: logging.LogRecord) -> str:
        return (
            datetime.datetime.fromtimestamp(
                record.created, tz=datetime.timezone.utc
            ).isoformat(timespec="milliseconds")
        )

    def _extract_extras(self, record: logging.LogRecord) -> Dict[str, Any]:
        extras = {}
        for key, value in record.__dict__.items():
            if key in LOG_RECORD_BASE_KEYS:
                continue
            if key in {"component", "run_id", "context"}:
                continue
            extras[key] = value
        return extras

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": self._utc_timestamp(record),
            "run_id": getattr(record, "run_id", self.run_id),
            "app": self.app_name,
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "message": record.getMessage(),
        }
        emoji = self.LEVEL_EMOJI.get(record.levelno, "🧭")

        if self.include_location:
            payload["where"] = f"{record.filename}:{record.lineno}"

        context = getattr(record, "context", None)
        if context:
            payload["context"] = context

        extras = self._extract_extras(record)
        if extras:
            payload["extra"] = extras

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        if self.json_output:
            return json.dumps(payload, default=str)

        ts_display = payload["ts"]
        level_display = f"{emoji} {record.levelname:<8}"
        component_display = payload["component"]
        message_text = payload["message"]
        if self.color:
            ts_display = self._colorize(ts_display, record.levelno)
            level_display = self._colorize(level_display, record.levelno)
            component_display = self._colorize(component_display, record.levelno)
            message_text = self._colorize(message_text, record.levelno)

        human_parts = [
            ts_display,
            level_display,
            component_display,
            message_text,
        ]

        if context:
            human_parts.append(f"context={json.dumps(context, default=str)}")
        if extras:
            human_parts.append(f"extra={json.dumps(extras, default=str)}")
        if record.exc_info:
            human_parts.append("exception=see file log")

        return " | ".join(human_parts)

    def _colorize(self, text: str, level: int) -> str:
        colors = {
            logging.DEBUG: "\033[36m",
            logging.INFO: "\033[32m",
            logging.WARNING: "\033[33m",
            logging.ERROR: "\033[31m",
            logging.CRITICAL: "\033[41m\033[97m",
        }
        reset = "\033[0m"
        return f"{colors.get(level, '')}{text}{reset if colors.get(level) else ''}"


class StructuredLoggerAdapter(logging.LoggerAdapter):
    def process(self, msg: Any, kwargs: Dict[str, Any]) -> Any:
        extra = kwargs.pop("extra", {}) or {}
        context_extra = extra.pop("context", {})
        base_context = self.extra.get("context", {})

        context = {}
        if isinstance(base_context, dict):
            context.update(base_context)
        if isinstance(context_extra, dict):
            context.update(context_extra)

        merged_extra = {k: v for k, v in self.extra.items() if k != "context"}
        merged_extra.update(extra)

        if context:
            merged_extra["context"] = context

        merged_extra.setdefault("run_id", self.extra.get("run_id") or STATE.run_id)
        merged_extra.setdefault("component", self.logger.name)

        kwargs["extra"] = merged_extra
        return msg, kwargs


def _ensure_state() -> None:
    if not STATE.run_id:
        STATE.run_id = _generate_run_id()
    if STATE.config is None:
        # Imported here: the namespace itself logs
        from elliot.namespace import LoggingConfig
        STATE.config = LoggingConfig()


def _configure_root_handlers(config: "LoggingConfig") -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(config.level("console_level"))
    console_handler.setFormatter(
        StructuredFormatter(
            json_output=False,
            app_name=config.app_name,
            run_id=STATE.run_id,
            include_location=config.include_location,
            color=config.color_console,
        )
    )

    file_handler = RotatingFileHandler(
        STATE.log_file,
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(config.level("file_level"))
    file_handler.setFormatter(
        StructuredFormatter(
            json_output=config.json_file_logs,
            app_name=config.app_name,
            run_id=STATE.run_id,
            include_location=config.include_location,
        )
    )

    root.addHandler(console_handler)
    root.addHandler(file_handler)
    STATE.console_handler = console_handler


def init(
    logging_config: Optional[Union["LoggingConfig", Dict[str, Any]]] = None,
    verbose: bool = True
) -> None:
    """Configure Elliot's logging: to the terminal and to a file in `log/` (every
    message the file level lets through, whatever `verbose`). Called again (e.g. once
    the configuration of the experiment is read), it replaces the settings, keeping the
    run and its log file.

    Args:
        logging_config (LoggingConfig | dict, optional): Levels, format and rotation of
            the terminal and the log file (the experiment's `logging` section). Defaults
            to its defaults.
        verbose (bool): Whether the terminal shows the messages below WARNING and the
            progress bars (`set_verbose`). Defaults to True.
    """
    # Imported here: the namespace itself logs
    from elliot.namespace import LoggingConfig, as_config

    config = as_config(LoggingConfig, logging_config if logging_config is not None else {})
    STATE.config = config
    STATE.log_dir = path_absolute(folder_log)
    check_dir(STATE.log_dir)

    if not STATE.run_id:
        STATE.run_id = _generate_run_id()
    if not STATE.log_file:
        STATE.log_file = path_joiner(STATE.log_dir, f"{config.app_name}-{STATE.run_id}.log")

    _configure_root_handlers(config)
    STATE.initialized = True
    set_verbose(verbose)


def set_verbose(verbose: bool) -> None:
    """Whether the terminal shows the messages below WARNING (with False only warnings
    and errors, e.g. for a library user printing on their own) and the progress bars
    (`progress`). The log file keeps every message.

    Args:
        verbose (bool): True to show them.
    """
    STATE.verbose = verbose
    if STATE.console_handler is not None:
        level = STATE.config.level("console_level")
        STATE.console_handler.setLevel(level if verbose else max(level, logging.WARNING))


def progress(iterable: Optional[Iterable] = None, **kwargs: Any) -> tqdm:
    """A progress bar (`tqdm`, same arguments), shown only when verbose (`set_verbose`).

    Args:
        iterable (Iterable, optional): What to iterate over.
        **kwargs (Any): The arguments of `tqdm`; `disable` hides it even when verbose.

    Returns:
        tqdm: The progress bar.
    """
    kwargs["disable"] = kwargs.get("disable", False) or not STATE.verbose
    return tqdm(iterable, **kwargs)


def get_logger(name: str, log_level: int = logging.DEBUG, **context: Any) -> logging.LoggerAdapter:
    _ensure_state()
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    return StructuredLoggerAdapter(logger, {"context": context, "run_id": STATE.run_id})


def get_logger_model(name: str, log_level: int = logging.DEBUG) -> logging.LoggerAdapter:
    return get_logger(name, log_level=log_level, model=name)


def prepare_logger(
    name: str, log_level: int = logging.DEBUG
) -> logging.LoggerAdapter:
    _ensure_state()
    check_dir(folder_log)

    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    for handler in list(logger.handlers):
        if getattr(handler, "_elliot_model_handler", False):
            logger.removeHandler(handler)

    logfilepath = path_absolute(
        path_joiner(folder_log, f"{name}-{STATE.run_id}.log")
    )

    handler = RotatingFileHandler(
        logfilepath,
        maxBytes=STATE.config.max_bytes,
        backupCount=STATE.config.backup_count,
        encoding="utf-8",
    )
    handler.setLevel(log_level)
    handler.setFormatter(
        StructuredFormatter(
            json_output=True,
            app_name=STATE.config.app_name,
            run_id=STATE.run_id,
            include_location=STATE.config.include_location,
            color=False,
        )
    )
    handler._elliot_model_handler = True  # type: ignore[attr-defined]

    logger.addHandler(handler)
    logger.propagate = True

    return StructuredLoggerAdapter(
        logger, {"context": {"model": name}, "run_id": STATE.run_id}
    )
