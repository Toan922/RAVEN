"""Fixtures shared by every test folder."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # console windows need no screen, on CI or locally

import pytest

from raven.console import vault
from raven.event_bus.events import HumanDetected
from raven.pipeline.entities import Detection


@pytest.fixture
def make_event():
    """
    Build a HumanDetected with one person box; keyword arguments replace any field. boxes= takes plain
    {"box_xyxy", "confidence"} dicts instead of detections=.
    """
    def make(boxes=None, **extra):
        fields = dict(frame_path="x.jpg", frame_index=1, timestamp=time.time(), telemetry=None,
                      detections=[Detection.from_xyxy([0, 0, 1, 1], 0.9)])
        if boxes is not None:
            fields["detections"] = [Detection.from_dict(box) for box in boxes]
        fields.update(extra)
        return HumanDetected(**fields)
    return make


@pytest.fixture(autouse=True)
def no_encryption():
    # encryption is a module-wide switch: every test starts and ends with it off
    vault.disable()
    yield
    vault.disable()


# ---------------------------------------------------------------- the operator console

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication(["test"])
    application.setOrganizationName("RAVEN")
    application.setApplicationName("RAVEN Console Tests")
    return application


@pytest.fixture
def dialogs(monkeypatch):
    pytest.importorskip("PySide6.QtWebEngineWidgets")
    from PySide6.QtWidgets import QMessageBox

    # every dialog is answered No / OK, and its text kept for the test to check
    shown = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: shown.append(a[2]) or QMessageBox.No))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(a[2]) or QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: shown.append(a[2]) or QMessageBox.Ok))
    return shown


@pytest.fixture
def window(app, dialogs, tmp_path):
    """A headless console window with dialogs answered automatically, saving frames in tmp_path."""
    from PySide6.QtCore import QSettings

    QSettings().clear()
    from raven.gui.main_window import MainWindow

    win = MainWindow()
    config = win.settings_tab.config()
    config.output_dir = str(tmp_path)
    win.settings_tab.set_config(config)
    yield win
    win._closing = True
    win.bus.close()
    QSettings().clear()
