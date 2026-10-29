"""Registre des alertes et du journal d'événements (SQLite).

SQLite suffit pour une station au sol : un seul fichier, aucun serveur à
administrer, fonctionne sans connexion internet.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    zone TEXT NOT NULL,
    source TEXT NOT NULL,
    sensor TEXT NOT NULL DEFAULT 'visible',
    tiles INTEGER NOT NULL DEFAULT 1,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    camera_id INTEGER NOT NULL,
    camera_name TEXT NOT NULL,
    zone TEXT NOT NULL,
    label TEXT NOT NULL,
    conf REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    frame_w INTEGER, frame_h INTEGER,
    snapshot TEXT,
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'a_verifier',
    decided_by TEXT,
    decided_at TEXT,
    note TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    camera_id INTEGER,
    alert_id TEXT,
    message TEXT NOT NULL
);
"""

STATUSES = {"a_verifier", "confirme", "faux_positif", "traite"}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def _q(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return [dict(r) for r in cur.fetchall()]

    # Caméras
    def cameras(self) -> list[dict]:
        return self._q("SELECT * FROM cameras ORDER BY id")

    def add_camera(self, name: str, zone: str, source: str, sensor: str = "visible", tiles: int = 1) -> dict:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO cameras (name, zone, source, sensor, tiles, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (name, zone, source, sensor, tiles, now_iso()))
            self.conn.commit()
            cid = cur.lastrowid
        return self._q("SELECT * FROM cameras WHERE id = ?", (cid,))[0]

    def delete_camera(self, cid: int) -> None:
        self._q("DELETE FROM cameras WHERE id = ?", (cid,))

    # Alertes
    def next_alert_id(self) -> str:
        row = self._q("SELECT COUNT(*) AS n FROM alerts")[0]
        return f"PV-{row['n'] + 1:04d}"

    def add_alert(self, a: dict) -> dict:
        cols = ", ".join(a)
        marks = ", ".join("?" for _ in a)
        self._q(f"INSERT INTO alerts ({cols}) VALUES ({marks})", tuple(a.values()))
        return self.alert(a["id"])

    def alert(self, aid: str) -> dict | None:
        rows = self._q("SELECT * FROM alerts WHERE id = ?", (aid,))
        return rows[0] if rows else None

    def alerts(self, status: str | None = None, limit: int = 200) -> list[dict]:
        if status:
            return self._q("SELECT * FROM alerts WHERE status = ? ORDER BY created_at DESC LIMIT ?", (status, limit))
        return self._q("SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,))

    def open_alerts_for_camera(self, cid: int) -> list[dict]:
        return self._q("SELECT * FROM alerts WHERE camera_id = ? AND status = 'a_verifier'", (cid,))

    def touch_alert(self, aid: str) -> None:
        self._q("UPDATE alerts SET last_seen_at = ? WHERE id = ?", (now_iso(), aid))

    def decide(self, aid: str, status: str, by: str | None, note: str | None) -> dict | None:
        self._q("UPDATE alerts SET status = ?, decided_by = ?, decided_at = ?, note = ? WHERE id = ?",
                (status, by, now_iso(), note, aid))
        return self.alert(aid)

    def stats(self) -> dict:
        by_status = {r["status"]: r["n"] for r in self._q("SELECT status, COUNT(*) AS n FROM alerts GROUP BY status")}
        by_label = self._q("SELECT label, COUNT(*) AS n FROM alerts GROUP BY label ORDER BY n DESC LIMIT 10")
        today = datetime.now().date().isoformat()
        n_today = self._q("SELECT COUNT(*) AS n FROM alerts WHERE created_at >= ?", (today,))[0]["n"]
        decided = by_status.get("confirme", 0) + by_status.get("traite", 0) + by_status.get("faux_positif", 0)
        return {
            "par_statut": by_status,
            "par_classe": by_label,
            "aujourdhui": n_today,
            "taux_faux_positifs": round(by_status.get("faux_positif", 0) / decided, 3) if decided else None,
        }

    # Journal
    def log(self, type_: str, message: str, camera_id: int | None = None, alert_id: str | None = None) -> dict:
        ts = now_iso()
        with self.lock:
            cur = self.conn.execute("INSERT INTO events (ts, type, camera_id, alert_id, message) VALUES (?, ?, ?, ?, ?)",
                                    (ts, type_, camera_id, alert_id, message))
            self.conn.commit()
            eid = cur.lastrowid
        return {"id": eid, "ts": ts, "type": type_, "camera_id": camera_id, "alert_id": alert_id, "message": message}

    def events(self, limit: int = 100) -> list[dict]:
        return self._q("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
