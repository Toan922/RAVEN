"""alert_notification/pending_alert_store.py: unsent alerts on disk, and the one-time import of the old outbox."""
import json

from raven.alert_notification.alert import Alert, LocationStatus
from raven.alert_notification.geotagger import Geotagger
from raven.alert_notification.pending_alert_store import PendingAlertStore


def test_save_remove_and_load_in_order(tmp_path, make_event):
    store = PendingAlertStore(tmp_path / "pending.db")
    late, early = (Alert.from_event(make_event(timestamp=t, telemetry={"latitude": 1.0, "longitude": 2.0}), Geotagger())
                   for t in (20.0, 10.0))
    store.save(late)
    store.save(early)
    assert [a.alert_id for a in store.load_all()] == [early.alert_id, late.alert_id]
    restored = store.load_all()[0]
    assert restored == early                                          # every field round-trips
    store.remove(early.alert_id)
    assert [a.alert_id for a in PendingAlertStore(tmp_path / "pending.db").load_all()] == [late.alert_id]


def test_old_outbox_is_imported_once_and_left_untouched(tmp_path):
    outbox = tmp_path / "discord_outbox.jsonl"
    box = {"box_xyxy": [0, 0, 1, 1], "confidence": 0.8, "location": {"latitude": 1.5, "longitude": 2.5}}
    record = lambda i: {"id": i, "frame": f"{i}.jpg", "time": 5.0, "bounding_boxes": [box],
                        "telemetry": {"latitude": 1.0, "longitude": 2.0}, "drone": "D"}
    lines = [{"queued": record("a")}, {"queued": record("b")}, {"sent": "a"}]
    outbox.write_text("".join(json.dumps(line) + "\n" for line in lines) + "{cut short")
    before = outbox.read_text()

    store = PendingAlertStore(tmp_path / "pending.db")
    assert store.import_outbox(outbox, Geotagger()) == 1
    assert store.import_outbox(outbox, Geotagger()) == 0
    [alert] = store.load_all()
    assert (alert.alert_id, alert.frame_path, alert.drone) == ("b", "b.jpg", "D")
    assert alert.locations[0].status == LocationStatus.ESTIMATED and alert.locations[0].latitude == 1.5
    assert outbox.read_text() == before
