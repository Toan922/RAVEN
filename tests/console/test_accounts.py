"""console/accounts.py: operator accounts, roles and sign-in (NFR-01); lockout is TC-39."""
import pytest

from raven.console.accounts import AuthError, OperatorAuthenticator, UserStore, check_password


def test_accounts_and_roles(tmp_path):
    store = UserStore(tmp_path / "accounts.dat")
    assert store.is_empty()
    admin = store.create("admin", "Ada", "admin", "correct-horse-1")
    viewer = store.create("val", "Val", "viewer", "viewer-pass-2")
    assert admin.can("manage_users") and admin.can("run_feeds")
    assert not viewer.can("run_feeds") and not viewer.can("review_alerts")
    assert "correct-horse-1" not in (tmp_path / "accounts.dat").read_text()
    assert UserStore(tmp_path / "accounts.dat").authenticate("ADMIN", "correct-horse-1").name == "Ada"

    with pytest.raises(AuthError):
        store.create("val", "Again", "viewer", "viewer-pass-2")
    with pytest.raises(AuthError, match="only administrator"):
        store.remove("admin")


def test_password_rules():
    assert check_password("short1") is not None
    assert check_password("lettersonly") is not None
    assert check_password("letters-and-1") is None


def test_operator_authenticator_answers_yes_or_no(tmp_path):
    store = UserStore(tmp_path / "accounts.dat")
    store.create("ada", "Ada", "admin", "correct-horse-1")
    authenticator = OperatorAuthenticator(store)
    assert authenticator.authenticate("ada", "correct-horse-1") and authenticator.user.name == "Ada"
    assert not authenticator.authenticate("ada", "wrong-horse-1")
    assert authenticator.user is None and "Wrong" in authenticator.last_error
