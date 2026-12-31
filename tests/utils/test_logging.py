import logging as pylog

import pytest

from elliot.namespace import LoggingConfig
from elliot.utils import logging


class TestLogging:

    @pytest.fixture(autouse=True)
    def restore_state(self):
        handler, config = logging.STATE.console_handler, logging.STATE.config
        yield
        logging.STATE.console_handler, logging.STATE.config = handler, config
        logging.set_verbose(True)

    @pytest.mark.parametrize("verbose", [True, False])
    @pytest.mark.parametrize("console_level", ["debug", "INFO", "ERROR"])
    def test_verbose(self, verbose, console_level):
        handler = pylog.StreamHandler()
        logging.STATE.console_handler = handler
        logging.STATE.config = LoggingConfig(console_level=console_level)

        logging.set_verbose(verbose)

        level = pylog.getLevelName(console_level.upper())
        assert handler.level == (level if verbose else max(level, pylog.WARNING))
        assert logging.progress(range(3)).disable is not verbose
        assert logging.progress(range(3), disable=True).disable
