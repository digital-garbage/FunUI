"""Every place that reports "it loaded and then broke", checked where it is said.

The wording is not decoration: "did not load" sends a reader to an import that
never happened, and this project wrote it in six places before noticing. Testing
`log.broke` on its own does not stop that -- what recurs is a call SITE reaching
for the wrong function, and a unit test of the right one passes either way. So
each site is exercised through the code that logs, and asserts on the record.

Three of the six had no such test when this file was written; reverting them to
`log.failed` left the whole suite green.
"""

import pytest

from core import log
from core.contract import ModuleSpec


def _said():
    return [r["message"] for r in log.history()]
