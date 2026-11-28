"""
PendingAlertStore (detailed design Figure 8): every alert queued for Discord is saved here first and removed once
Discord accepts it, so alerts still waiting when the console closes (or crashes) are sent on the next launch
(FR-11.2, NFR-09).

A local SQLite file. Each alert is stored as its JSON, encrypted when the console turned encryption on
(raven.console.vault), so coordinates and frame paths aren't readable on disk (NFR-02).
"""

import json
import os
import sqlite3
import threading
from pathlib import Path

from raven.alert_notification.alert import Alert
from raven.console import vault

PENDING_ALERTS_NAME = "pending_alerts.db"

# the JSON Lines outbox older versions kept in the same folder, imported once (see import_outbox)
LEGACY_OUTBOX_NAME = "discord_outbox.jsonl"


class PendingAlertStore:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # used from the bus thread and the console's thread, one at a time
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        with self._conn:
            self._conn.execute("CREATE TABLE IF NOT EXISTS pending_alerts ("
                               "alert_id TEXT PRIMARY KEY, queued_at REAL NOT NULL, payload TEXT NOT NULL)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS imported_files (path TEXT PRIMARY KEY)")
        # NFR-01: readable only by the operator's OS account (a no-op on file systems without permissions)
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def save(self, alert: Alert):
        payload = vault.encode_line(json.dumps(alert.to_dict()))
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO pending_alerts (alert_id, queued_at, payload) VALUES (?, ?, ?)",
                               (alert.alert_id, alert.detected_at, payload))

    def remove(self, alert_id: str):
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM pending_alerts WHERE alert_id = ?", (str(alert_id),))

    def load_all(self) -> list[Alert]:
        """The alerts not sent yet, oldest first. Rows that can't be read (wrong key, damaged) are skipped."""
        with self._lock:
            rows = self._conn.execute("SELECT payload FROM pending_alerts ORDER BY queued_at, rowid").fetchall()
        alerts = []
        for (payload,) in rows:
            try:
                alerts.append(Alert.from_dict(json.loads(vault.decode_line(payload))))
            except (ValueError, KeyError, TypeError, vault.VaultError):
                continue
        return alerts

    def import_outbox(self, outbox_path, geotagger) -> int:
        """
        Move the alerts an older version left unsent in its JSON Lines outbox into this store, once per file.
        The old file is left as it is. Returns how many alerts were imported.
        """
        path = Path(outbox_path)
        key = str(path.resolve())
        with self._lock:
            done = self._conn.execute("SELECT 1 FROM imported_files WHERE path = ?", (key,)).fetchone()
        if done or not path.is_file():
            return 0
        pending: dict[str, dict] = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(vault.decode_line(line))
                except (ValueError, vault.VaultError):
                    continue   # a line cut short by a crash
                if isinstance(entry.get("queued"), dict) and entry["queued"].get("id"):
                    pending[str(entry["queued"]["id"])] = entry["queued"]
                elif entry.get("sent") is not None:
                    pending.pop(str(entry["sent"]), None)
        imported = 0
        for record in pending.values():
            try:
                self.save(Alert.from_record(record, geotagger))
                imported += 1
            except (KeyError, TypeError, ValueError):
                continue
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO imported_files (path) VALUES (?)", (key,))
        return imported

    def close(self):
        with self._lock:
            self._conn.close()
