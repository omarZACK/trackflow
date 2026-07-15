"""Git metadata capture: commit, branch, tag, and optional diff.

Uses GitPython when available, falling back gracefully to "not available"
values when the working directory is not a Git repository or GitPython
is not installed. Environment tracking must never crash a run.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("trackflow.environment.git_tracker")


@dataclass
class GitSnapshot:
    """Snapshot of Git repository state at run time."""

    is_repo: bool
    commit_hash: Optional[str] = None
    branch: Optional[str] = None
    tag: Optional[str] = None
    is_dirty: Optional[bool] = None
    diff: Optional[str] = None
    remote_url: Optional[str] = None

    def to_flat_dict(self) -> dict[str, object]:
        return {
            "git.is_repo": self.is_repo,
            "git.commit_hash": self.commit_hash,
            "git.branch": self.branch,
            "git.tag": self.tag,
            "git.is_dirty": self.is_dirty,
            "git.remote_url": self.remote_url,
        }


def capture_git_snapshot(repo_path: str = ".", include_diff: bool = False) -> GitSnapshot:
    """Capture Git commit/branch/tag metadata for the given repo path.

    Args:
        repo_path: Path to search for a Git repository (searches parent
            directories, same as running ``git`` from that path).
        include_diff: If True, includes the full working-tree diff text.
            Disabled by default since diffs can be large and may contain
            sensitive uncommitted content.
    """
    try:
        import git
        from git import InvalidGitRepositoryError, NoSuchPathError
    except ImportError:
        logger.info("GitPython not installed; skipping Git metadata capture.")
        return GitSnapshot(is_repo=False)

    try:
        repo = git.Repo(repo_path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError):
        return GitSnapshot(is_repo=False)
    except Exception:
        logger.warning("Unexpected error opening Git repo.", exc_info=True)
        return GitSnapshot(is_repo=False)

    try:
        commit_hash = repo.head.commit.hexsha
    except Exception:
        commit_hash = None

    try:
        branch = repo.active_branch.name
    except Exception:
        branch = None  # Detached HEAD or other edge case.

    tag = None
    try:
        tags = [t.name for t in repo.tags if t.commit == repo.head.commit]
        tag = tags[0] if tags else None
    except Exception:
        pass

    try:
        is_dirty = repo.is_dirty(untracked_files=True)
    except Exception:
        is_dirty = None

    diff_text = None
    if include_diff:
        try:
            diff_text = repo.git.diff()
        except Exception:
            diff_text = None

    remote_url = None
    try:
        if repo.remotes:
            remote_url = repo.remotes[0].url
    except Exception:
        pass

    return GitSnapshot(
        is_repo=True,
        commit_hash=commit_hash,
        branch=branch,
        tag=tag,
        is_dirty=is_dirty,
        diff=diff_text,
        remote_url=remote_url,
    )