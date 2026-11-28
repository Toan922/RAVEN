"""backend/vault.py: encryption at rest for frames, the detection log and unsent alerts (NFR-02)."""
import json

import numpy as np
import pytest

from raven.backend import vault
from raven.detection_log.repository import DetectionRepository
from raven.alert_notification.alert import Alert
from raven.alert_notification.geotagger import Geotagger
from raven.alert_notification.pending_alert_store import PendingAlertStore


def test_vault_encrypts_frames_logs_and_unsent_alerts(tmp_path, make_event):
    from cryptography.fernet import Fernet

    vault.enable(Fernet.generate_key())
    frame = np.full((48, 64, 3), 120, np.uint8)
    path = tmp_path / "frame.jpg"
    assert vault.write_image(path, frame)
    assert path.read_bytes().startswith(vault.TOKEN_PREFIX)
    assert vault.read_image(path).shape == (48, 64, 3)

    log = DetectionRepository(tmp_path / "detections.db")
    log.save_detection(make_event(frame_path=str(path), telemetry={"latitude": 32.123, "longitude": -96.5}))
    log.close()
    raw = (tmp_path / "detections.db").read_bytes()
    assert b"32.123" not in raw and str(path).encode() not in raw         # coordinates and paths aren't readable
    records, skipped = DetectionRepository(tmp_path / "detections.db").load_records()
    assert len(records) == 1 and skipped == 0

    store = PendingAlertStore(tmp_path / "pending.db")
    store.save(Alert.from_event(make_event(frame_path=str(path), telemetry={"latitude": 32.123, "longitude": -96.5}),
                                Geotagger()))
    store.close()
    assert b"32.123" not in (tmp_path / "pending.db").read_bytes()     # coordinates aren't readable on disk
    assert len(PendingAlertStore(tmp_path / "pending.db").load_all()) == 1


def test_vault_still_reads_plain_files_and_refuses_another_key(tmp_path):
    from cryptography.fernet import Fernet

    plain = tmp_path / "old.jsonl"
    plain.write_text(json.dumps({"id": "1", "frame": "x.jpg", "time": 5.0}) + "\n")
    vault.enable(Fernet.generate_key())
    # an old log written before encryption was turned on
    assert DetectionRepository(tmp_path / "detections.db").import_jsonl(plain) == 1
    secret = tmp_path / "secret.bin"
    vault.write_bytes(secret, b"hello")
    vault.enable(Fernet.generate_key())
    with pytest.raises(vault.VaultError):
        vault.read_bytes(secret)
