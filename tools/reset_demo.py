"""Vide les alertes, le journal et les captures avant une démonstration (garde les capteurs et les comptes).

Usage : python tools/reset_demo.py   (serveur arrêté)
"""
import sqlite3
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent.parent / "runtime"
db = RUNTIME / "pistevision.db"
if db.exists():
    con = sqlite3.connect(db)
    con.execute("DELETE FROM alerts")
    con.execute("DELETE FROM events")
    con.commit()
    con.close()
for folder in ("snapshots", "raw"):  # captures annotées et images brutes de la file « à apprendre »
    for f in (RUNTIME / folder).glob("*.jpg"):
        f.unlink()
print("Alertes, journal et captures effacés. Capteurs et comptes conservés.")
