"""Fixtures for the operator console tests (the window itself, app and dialogs are in tests/conftest.py)."""
import pytest

pytest.importorskip("PySide6.QtWebEngineWidgets")

from raven.console.accounts import User, UserStore  # noqa: E402


@pytest.fixture
def accounts(window, tmp_path):
    """An empty account store in tmp_path, used by the window."""
    store = UserStore(tmp_path / "accounts.dat")
    window.accounts = store
    return store


@pytest.fixture
def sign_in_as(window):
    """sign_in_as(role) switches the window to a user with that role."""
    def sign_in(role):
        window.user = User(username=role, name=role.title(), role=role)
        window.apply_role()
    return sign_in
