"""Vide les alertes, le journal et les captures avant une démonstration (garde les capteurs).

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
for f in (RUNTIME / "snapshots").glob("*.jpg"):
    f.unlink()
print("Alertes, journal et captures effacés.")
