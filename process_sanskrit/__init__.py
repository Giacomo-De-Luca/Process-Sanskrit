from process_sanskrit.functions.process import process
from process_sanskrit.functions.dictionaryLookup import dict_search
from process_sanskrit.utils.transliterationUtils import transliterate
from process_sanskrit.setup.updateDB import DatabaseUpdateError, update_database


import logging
import io
import sys
import os # Needed for os.devnull

from contextlib import contextmanager, redirect_stdout, redirect_stderr


# Permanently silence the vendored sandhi splitter, which logs every sandhi
#    rule it tries at DEBUG. (Formerly 'sanskrit_parser'; see splitter/NOTICE.md.)
sp_logger = logging.getLogger('process_sanskrit.splitter')
sp_logger.addHandler(logging.NullHandler()) # Add handler that does nothing
sp_logger.propagate = False # Prevent messages going to the root logger
sp_logger.setLevel(logging.CRITICAL)

# No warning filter is installed: a filter here would apply to the caller's
# whole process.  The splitter's "No splits found" warning is the only one the
# pipeline used to trigger, and the pipeline now calls the splitter without it
# (`Parser._split_or_none`); see documentation/warnings.md.


# 7. Create a context manager to suppress all output temporarily
@contextmanager
def suppress_all_output():
    """
    A context manager that redirects stdout and stderr to devnull,
    effectively silencing all console output.
    """
    with open(os.devnull, 'w') as null:
        with redirect_stdout(null), redirect_stderr(null):
            yield

# 8. Optional: Disable SQLAlchemy logging more aggressively
logging.getLogger('sqlalchemy').setLevel(logging.CRITICAL)
