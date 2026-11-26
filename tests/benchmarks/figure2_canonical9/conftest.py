"""Delegate the retired v4 tip contracts to the sealed replay."""

from tests.support.figure2_successor import policy


def pytest_collection_modifyitems(config, items):
    delegated = set(policy()["delegated_successor_nodes"])
    removed = [item for item in items if item.nodeid in delegated]
    items[:] = [item for item in items if item.nodeid not in delegated]
    config.hook.pytest_deselected(items=removed)
