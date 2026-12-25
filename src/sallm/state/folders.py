"""Folders beside the state file that belong to one session."""

from __future__ import annotations

import shutil
from pathlib import Path


def session_folder(state_dir: Path, area: str, session_id: str) -> Path:
    """``state_dir/area/session_id``, which has to lie inside of ``state_dir/area``.

    Session ids can come from users: ``..`` or an absolute path must not reach other files.
    """
    root = (Path(state_dir) / area).resolve()
    folder = (root / session_id).resolve()
    if folder == root or root not in folder.parents:
        raise ValueError(f"session id {session_id!r} cannot be used as a folder name")
    return folder


def remove_session_folder(state_dir: Path, area: str, session_id: str) -> None:
    try:
        folder = session_folder(state_dir, area, session_id)
    except ValueError:
        return  # nothing was ever written for such an id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
