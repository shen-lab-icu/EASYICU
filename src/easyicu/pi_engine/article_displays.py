"""Placement for figures already selected by the pi manuscript writer."""

from pathlib import PurePath

from .guard import _SANDBOX_DIRECTORY


def is_supplementary_figure(path: PurePath) -> bool:
    """Honor figures/supplementary/, including within a sandbox publication."""
    folders = path.parts[1:-1]
    if folders and _SANDBOX_DIRECTORY.fullmatch(folders[0]):
        folders = folders[1:]
    return folders[:1] == ("supplementary",)
