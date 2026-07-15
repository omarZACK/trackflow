"""Unit tests for trackflow.environment.git_tracker."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from trackflow.environment.git_tracker import capture_git_snapshot


def test_capture_git_snapshot_when_gitpython_not_installed() -> None:
    with patch.dict("sys.modules", {"git": None}):
        snapshot = capture_git_snapshot()
    assert snapshot.is_repo is False


def test_capture_git_snapshot_when_not_a_repo() -> None:
    fake_git_module = MagicMock()

    class FakeInvalidGitRepositoryError(Exception):
        pass

    class FakeNoSuchPathError(Exception):
        pass

    fake_git_module.InvalidGitRepositoryError = FakeInvalidGitRepositoryError
    fake_git_module.NoSuchPathError = FakeNoSuchPathError
    fake_git_module.Repo.side_effect = FakeInvalidGitRepositoryError()

    with patch.dict("sys.modules", {"git": fake_git_module}):
        snapshot = capture_git_snapshot(repo_path="/tmp")

    assert snapshot.is_repo is False


def test_capture_git_snapshot_success_path() -> None:
    fake_git_module = MagicMock()
    fake_repo = MagicMock()
    fake_repo.head.commit.hexsha = "abc123"
    fake_repo.active_branch.name = "main"
    fake_repo.tags = []
    fake_repo.is_dirty.return_value = False
    fake_repo.remotes = [MagicMock(url="git@github.com:user/repo.git")]

    fake_git_module.Repo.return_value = fake_repo
    fake_git_module.InvalidGitRepositoryError = Exception
    fake_git_module.NoSuchPathError = Exception

    with patch.dict("sys.modules", {"git": fake_git_module}):
        snapshot = capture_git_snapshot()

    assert snapshot.is_repo is True
    assert snapshot.commit_hash == "abc123"
    assert snapshot.branch == "main"
    assert snapshot.is_dirty is False
    assert snapshot.remote_url == "git@github.com:user/repo.git"
    assert snapshot.diff is None  # include_diff defaults to False


def test_capture_git_snapshot_handles_detached_head() -> None:
    fake_git_module = MagicMock()
    fake_repo = MagicMock()
    fake_repo.head.commit.hexsha = "def456"
    type(fake_repo).active_branch = property(lambda self: (_ for _ in ()).throw(TypeError("detached")))
    fake_repo.tags = []
    fake_repo.is_dirty.return_value = False
    fake_repo.remotes = []

    fake_git_module.Repo.return_value = fake_repo
    fake_git_module.InvalidGitRepositoryError = Exception
    fake_git_module.NoSuchPathError = Exception

    with patch.dict("sys.modules", {"git": fake_git_module}):
        snapshot = capture_git_snapshot()

    assert snapshot.is_repo is True
    assert snapshot.branch is None