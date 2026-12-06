"""Shared test setup."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _plugins_do_not_leak():
    """Sandbox plug-ins are registered process-wide: a fall rule one test defines must not change
    another test's analysis. Every test starts and ends with the registry as it found it."""
    from creature_lab.robots import plugins

    state = plugins.snapshot()
    yield
    plugins.restore(state)
