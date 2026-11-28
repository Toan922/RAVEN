"""pipeline/telemetry.py: telemetry for each frame from a CSV or live UDP (FR-06)."""
import json
import socket
import threading
import time

import pytest

from raven.pipeline.telemetry import CsvTelemetry, TelemetryReceiver, load_telemetry, telemetry_at_time


def test_csv_rows_are_looked_up_by_video_time(tmp_path):
    path = tmp_path / "flight.csv"
    path.write_text("t,latitude,longitude\n2,1.2,2.2\n0,1.0,2.0\n1,1.1,2.1\n")
    rows = load_telemetry(path)
    assert [row["t"] for row in rows] == [0.0, 1.0, 2.0]
    telemetry = CsvTelemetry(rows)
    assert telemetry.at_video_time(1.5)["latitude"] == 1.1            # never a row from the future
    assert telemetry.at_video_time(-1)["latitude"] == 1.0             # before the first row: the first one
    assert telemetry.at_video_time(9)["latitude"] == 1.2
    assert telemetry_at_time(rows, 1.0)["latitude"] == 1.1


def test_csv_without_the_needed_columns_is_refused(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("t,altitude\n0,5\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_telemetry(path)


def test_receiver_skips_bad_messages_and_ages_out_old_rows():
    receiver = TelemetryReceiver(("127.0.0.1", 0))
    port = receiver.sock.getsockname()[1]
    threading.Thread(target=receiver.run, daemon=True).start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for message in (b"not json", json.dumps({"altitude": 5}).encode(),
                    json.dumps({"latitude": 1.5, "longitude": 2.5}).encode()):
        sender.sendto(message, ("127.0.0.1", port))
    deadline = time.time() + 2
    while receiver.latest is None and time.time() < deadline:
        time.sleep(0.01)
    receiver.close()
    sender.close()

    row = receiver.at_time(time.time())
    assert (row["latitude"], row["longitude"]) == (1.5, 2.5)
    assert receiver.at_time(time.time() + 3) is None                  # more than 2 s old: telemetry lost
