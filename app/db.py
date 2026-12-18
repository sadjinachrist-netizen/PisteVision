"""Registre des alertes, du journal, des comptes et des sessions (SQLite).

SQLite suffit pour une station au sol : un seul fichier, aucun serveur à
administrer, fonctionne sans connexion internet.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta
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
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL,
    pw_hash TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS noms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    famille TEXT NOT NULL,
    nom TEXT NOT NULL UNIQUE,
    classe TEXT NOT NULL,
    statut TEXT NOT NULL DEFAULT 'officiel',
    created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alert_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    file TEXT NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    frame_w INTEGER, frame_h INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alert_images ON alert_images (alert_id);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
"""

# Colonnes ajoutées après la première version : ajoutées à la volée sur une base existante.
MIGRATIONS = {
    "cameras": {"unknown": "INTEGER NOT NULL DEFAULT 1", "lat": "REAL", "lon": "REAL"},
    "alerts": {"kind": "TEXT NOT NULL DEFAULT 'connu'", "level": "TEXT NOT NULL DEFAULT 'urgent'",
               "label_agent": "TEXT", "raw": "TEXT", "famille_agent": "TEXT",
               "suggestion": "TEXT", "suggestion_conf": "REAL",
               # Position à la détection : GPS du véhicule (« vehicule ») ou position de la caméra fixe (« camera »)
               "lat": "REAL", "lon": "REAL", "pos_source": "TEXT", "pos_prec": "REAL",
               # Agent qui part vers le débris, puis position relevée sur place par son téléphone
               "prise_par": "TEXT", "prise_at": "TEXT",
               "found_lat": "REAL", "found_lon": "REAL", "found_prec": "REAL"},
}

STATUSES = {"a_verifier", "confirme", "faux_positif", "traite"}
ROLES = ("admin", "agent", "observateur")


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
            for table, cols in MIGRATIONS.items():
                have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                for col, decl in cols.items():
                    if col not in have:
                        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            self.conn.commit()

    def _q(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return [dict(r) for r in cur.fetchall()]

    # Caméras
    def cameras(self) -> list[dict]:
        return self._q("SELECT * FROM cameras ORDER BY id")

    def camera(self, cid: int) -> dict | None:
        rows = self._q("SELECT * FROM cameras WHERE id = ?", (cid,))
        return rows[0] if rows else None

    def add_camera(self, name: str, zone: str, source: str, sensor: str = "visible", tiles: int = 1,
                   unknown: bool = True, lat: float | None = None, lon: float | None = None) -> dict:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO cameras (name, zone, source, sensor, tiles, unknown, lat, lon, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, zone, source, sensor, tiles, int(unknown), lat, lon, now_iso()))
            self.conn.commit()
            cid = cur.lastrowid
        return self.camera(cid)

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

    def decide(self, aid: str, status: str, by: str | None, note: str | None, label_agent: str | None = None,
               famille: str | None = None) -> dict | None:
        if label_agent or famille:
            self._q("UPDATE alerts SET status = ?, decided_by = ?, decided_at = ?, note = ?, label_agent = ?, "
                    "famille_agent = ? WHERE id = ?", (status, by, now_iso(), note, label_agent, famille, aid))
        else:
            self._q("UPDATE alerts SET status = ?, decided_by = ?, decided_at = ?, note = ? WHERE id = ?",
                    (status, by, now_iso(), note, aid))
        return self.alert(aid)

    def take(self, aid: str, by: str) -> dict | None:
        """Un agent part vers le débris : les autres voient que l'alerte est prise en charge."""
        self._q("UPDATE alerts SET prise_par = ?, prise_at = ? WHERE id = ?", (by, now_iso(), aid))
        return self.alert(aid)

    def set_found(self, aid: str, lat: float, lon: float, prec: float | None) -> dict | None:
        """Position relevée par le téléphone de l'agent, debout à côté du débris."""
        self._q("UPDATE alerts SET found_lat = ?, found_lon = ?, found_prec = ? WHERE id = ?", (lat, lon, prec, aid))
        return self.alert(aid)

    def learning_rows(self) -> list[dict]:
        """Alertes décidées par un agent et dont l'image brute est conservée (file « à apprendre »)."""
        return self._q("SELECT * FROM alerts WHERE raw IS NOT NULL AND status IN ('confirme', 'traite', 'faux_positif') "
                       "ORDER BY created_at")

    # Images d'une alerte (la première au déclenchement, puis une rafale tant que l'objet reste visible)
    def add_alert_image(self, aid: str, file: str, box: tuple, frame_w: int, frame_h: int) -> None:
        self._q("INSERT INTO alert_images (alert_id, file, x1, y1, x2, y2, frame_w, frame_h, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (aid, file, *[round(float(v), 1) for v in box], frame_w, frame_h,
                                                       now_iso()))

    def alert_images(self, aid: str) -> list[dict]:
        rows = self._q("SELECT * FROM alert_images WHERE alert_id = ? ORDER BY id", (aid,))
        if rows:
            return rows
        a = self.alert(aid)  # alertes antérieures à la rafale : une seule image brute
        if a and a["raw"]:
            return [{"alert_id": aid, "file": a["raw"], "x1": a["x1"], "y1": a["y1"], "x2": a["x2"], "y2": a["y2"],
                     "frame_w": a["frame_w"], "frame_h": a["frame_h"]}]
        return []

    def count_alert_images(self, aid: str) -> int:
        return self._q("SELECT COUNT(*) AS n FROM alert_images WHERE alert_id = ?", (aid,))[0]["n"]

    # Catalogue de noms
    def seed_noms(self, familles: set[str], noms: list[tuple[str, str, str | None]]) -> None:
        for famille, nom, classe in noms:
            self._q("INSERT OR IGNORE INTO noms (famille, nom, classe, statut, created_at) VALUES (?, ?, ?, 'officiel', ?)",
                    (famille, nom, classe or nom, now_iso()))

    def noms(self) -> list[dict]:
        return self._q("SELECT * FROM noms ORDER BY famille, statut DESC, nom")

    def nom(self, nid: int) -> dict | None:
        rows = self._q("SELECT * FROM noms WHERE id = ?", (nid,))
        return rows[0] if rows else None

    def nom_by_name(self, nom: str) -> dict | None:
        rows = self._q("SELECT * FROM noms WHERE nom = ? COLLATE NOCASE", (nom,))
        return rows[0] if rows else None

    def add_nom(self, famille: str, nom: str, statut: str, by: str | None, classe: str | None = None) -> dict:
        self._q("INSERT INTO noms (famille, nom, classe, statut, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (famille, nom, classe or nom, statut, by, now_iso()))
        return self.nom_by_name(nom)

    def update_nom(self, nid: int, famille: str, nom: str, statut: str) -> dict | None:
        old = self.nom(nid)
        if not old:
            return None
        classe = old["classe"] if old["classe"] != old["nom"] else nom  # un nouveau nom renommé garde sa classe = nom
        self._q("UPDATE noms SET famille = ?, nom = ?, classe = ?, statut = ? WHERE id = ?", (famille, nom, classe, statut, nid))
        self._q("UPDATE alerts SET label_agent = ?, famille_agent = ? WHERE label_agent = ?", (nom, famille, old["nom"]))
        return self.nom(nid)

    def merge_nom(self, nid: int, into: dict) -> None:
        """Fusionne un nom (souvent « en attente ») dans un nom existant : les alertes sont renommées."""
        old = self.nom(nid)
        if not old:
            return
        self._q("UPDATE alerts SET label_agent = ?, famille_agent = ? WHERE label_agent = ?",
                (into["nom"], into["famille"], old["nom"]))
        self._q("DELETE FROM noms WHERE id = ?", (nid,))

    def alerts_with_label(self, nom: str) -> int:
        return self._q("SELECT COUNT(*) AS n FROM alerts WHERE label_agent = ?", (nom,))[0]["n"]

    def delete_nom(self, nid: int) -> None:
        self._q("DELETE FROM noms WHERE id = ?", (nid,))

    def stats(self, since_iso: str, camera_hours: float) -> dict:
        by_status = {r["status"]: r["n"] for r in self._q("SELECT status, COUNT(*) AS n FROM alerts GROUP BY status")}
        by_label = self._q("SELECT COALESCE(label_agent, label) AS label, COUNT(*) AS n FROM alerts "
                           "GROUP BY COALESCE(label_agent, label) ORDER BY n DESC LIMIT 10")
        today = datetime.now().date().isoformat()
        n_today = self._q("SELECT COUNT(*) AS n FROM alerts WHERE created_at >= ?", (today,))[0]["n"]
        open_by_level = {r["level"]: r["n"] for r in self._q(
            "SELECT level, COUNT(*) AS n FROM alerts WHERE status = 'a_verifier' GROUP BY level")}
        n_unknown_open = self._q("SELECT COUNT(*) AS n FROM alerts WHERE status = 'a_verifier' AND kind = 'inconnu'")[0]["n"]
        fp_session = self._q("SELECT COUNT(*) AS n FROM alerts WHERE status = 'faux_positif' AND created_at >= ?",
                             (since_iso,))[0]["n"]
        decided = by_status.get("confirme", 0) + by_status.get("traite", 0) + by_status.get("faux_positif", 0)
        return {
            "par_statut": by_status,
            "par_classe": by_label,
            "aujourdhui": n_today,
            "ouvertes_urgentes": open_by_level.get("urgent", 0),
            "ouvertes_a_surveiller": open_by_level.get("surveiller", 0),
            "ouvertes_inconnues": n_unknown_open,
            "taux_faux_positifs": round(by_status.get("faux_positif", 0) / decided, 3) if decided else None,
            # Fausses alertes par heure et par caméra, mesurées depuis le démarrage du serveur.
            "heures_camera": round(camera_hours, 4),
            "faux_positifs_session": fp_session,
            "faux_positifs_par_heure": round(fp_session / camera_hours, 2) if camera_hours >= 0.05 else None,
        }

    # Statistiques annuelles
    def alert_years(self) -> list[int]:
        return [int(r["y"]) for r in self._q("SELECT DISTINCT substr(created_at, 1, 4) AS y FROM alerts ORDER BY y DESC")]

    def annual_stats(self, year: int, base: str = "detectes") -> dict:
        """Bilan d'une année. base = "detectes" : toutes les alertes sauf les faux positifs ;
        base = "confirmes" : seulement les débris confirmés ou retirés par un agent."""
        y = f"{year:04d}"
        rows = self._q("SELECT * FROM alerts WHERE substr(created_at, 1, 4) = ?", (y,))
        statuts = {"a_verifier": 0, "confirme": 0, "traite": 0, "faux_positif": 0}
        for r in rows:
            statuts[r["status"]] = statuts.get(r["status"], 0) + 1
        keep = ("confirme", "traite") if base == "confirmes" else ("a_verifier", "confirme", "traite")
        rows = [r for r in rows if r["status"] in keep]

        # Nom affiché en français et famille, d'après le catalogue (classe du modèle -> nom officiel).
        cat = {}
        for n in self._q("SELECT * FROM noms"):
            cat.setdefault(n["classe"], n)
            cat.setdefault(n["nom"], n)

        def ident(r):
            raw = r.get("label_agent") or r["label"]
            n = cat.get(raw)
            nom = n["nom"] if n else raw
            fam = r.get("famille_agent") or (n["famille"] if n else None)
            return nom, fam

        types: dict[str, dict] = {}
        mois, familles, zones = [0] * 12, {}, {}
        inconnus_non_nommes = 0
        for r in rows:
            m = int(r["created_at"][5:7]) - 1
            mois[m] += 1
            zones[r["zone"]] = zones.get(r["zone"], 0) + 1
            if r.get("kind") == "inconnu" and not r.get("label_agent"):
                inconnus_non_nommes += 1
                continue
            nom, fam = ident(r)
            familles[fam or "autre"] = familles.get(fam or "autre", 0) + 1
            t = types.setdefault(nom, {"nom": nom, "famille": fam, "n": 0, "urgent": 0, "mois": [0] * 12,
                                       "premier": r["created_at"], "dernier": r["created_at"], "conf_max": 0.0})
            t["n"] += 1
            t["mois"][m] += 1
            t["urgent"] += 1 if r.get("level") == "urgent" else 0
            t["premier"] = min(t["premier"], r["created_at"])
            t["dernier"] = max(t["dernier"], r["created_at"])
            t["conf_max"] = max(t["conf_max"], float(r["conf"] or 0))

        total = len(rows)
        nommes = total - inconnus_non_nommes
        classement = sorted(types.values(), key=lambda t: (-t["n"], t["premier"]))
        for t in classement:
            t["part"] = round(t["n"] / nommes, 3) if nommes else 0
            t["mois_pic"] = max(range(12), key=lambda i: t["mois"][i]) + 1
        top = classement[0] if classement else None
        ex_aequo = [t["nom"] for t in classement[1:] if top and t["n"] == top["n"]]
        prev = self._q("SELECT COUNT(*) AS n FROM alerts WHERE substr(created_at, 1, 4) = ? AND status IN (%s)"
                       % ",".join("?" * len(keep)), (f"{year - 1:04d}", *keep))[0]["n"]
        return {
            "annee": year, "base": base, "annees": self.alert_years(),
            "en_cours": year == datetime.now().year,
            "total": total, "annee_precedente": prev, "par_statut": statuts,
            "inconnus_non_nommes": inconnus_non_nommes,
            "top": top, "ex_aequo": ex_aequo, "classement": classement,
            "par_mois": mois,
            "par_famille": sorted(({"famille": k, "n": v} for k, v in familles.items()), key=lambda x: -x["n"]),
            "par_zone": sorted(({"zone": k, "n": v} for k, v in zones.items()), key=lambda x: -x["n"]),
        }

    def has_event(self, prefix: str) -> bool:
        return bool(self._q("SELECT 1 FROM events WHERE message LIKE ? LIMIT 1", (prefix + "%",)))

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

    # Comptes
    def users(self) -> list[dict]:
        return self._q("SELECT id, username, full_name, role, active, created_at FROM users ORDER BY id")

    def user_by_name(self, username: str) -> dict | None:
        rows = self._q("SELECT * FROM users WHERE username = ?", (username,))
        return rows[0] if rows else None

    def user(self, uid: int) -> dict | None:
        rows = self._q("SELECT * FROM users WHERE id = ?", (uid,))
        return rows[0] if rows else None

    def count_users(self) -> int:
        return self._q("SELECT COUNT(*) AS n FROM users")[0]["n"]

    def add_user(self, username: str, full_name: str, role: str, pw_hash: str) -> dict:
        self._q("INSERT INTO users (username, full_name, role, pw_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (username, full_name, role, pw_hash, now_iso()))
        u = self.user_by_name(username)
        return {k: u[k] for k in ("id", "username", "full_name", "role", "active", "created_at")}

    def set_password(self, uid: int, pw_hash: str) -> None:
        self._q("UPDATE users SET pw_hash = ? WHERE id = ?", (pw_hash, uid))
        self._q("DELETE FROM sessions WHERE user_id = ?", (uid,))

    def delete_user(self, uid: int) -> None:
        self._q("DELETE FROM sessions WHERE user_id = ?", (uid,))
        self._q("DELETE FROM users WHERE id = ?", (uid,))

    # Sessions
    def add_session(self, token: str, uid: int, hours: float) -> None:
        exp = (datetime.now() + timedelta(hours=hours)).isoformat(timespec="seconds")
        self._q("DELETE FROM sessions WHERE expires_at < ?", (now_iso(),))
        self._q("INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, uid, now_iso(), exp))

    def session_user(self, token: str) -> dict | None:
        rows = self._q("SELECT u.id, u.username, u.full_name, u.role, u.active FROM sessions s "
                       "JOIN users u ON u.id = s.user_id WHERE s.token = ? AND s.expires_at > ?", (token, now_iso()))
        return rows[0] if rows and rows[0]["active"] else None

    def delete_session(self, token: str) -> None:
        self._q("DELETE FROM sessions WHERE token = ?", (token,))
