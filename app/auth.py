"""Comptes, rôles et sessions.

Pas d'inscription libre : c'est l'administrateur qui crée les comptes, comme
dans tout outil d'exploitation aéroportuaire. Trois rôles :
- admin : caméras, comptes, réglages, et tout ce que fait un agent ;
- agent : traite les alertes, recale les caméras, envoie les images d'un téléphone ;
- observateur : consultation seule (jury, partenaire, visiteur).

Les mots de passe sont hachés avec scrypt (bibliothèque standard) ; la session
est un jeton aléatoire stocké dans un cookie HttpOnly.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque

from .db import ROLES, Database

COOKIE = "pv_session"
SESSION_HOURS = 12

# Ce que chaque rôle a le droit de faire (vérifié côté serveur, l'interface ne fait que masquer).
CAN = {
    "decider": {"admin", "agent"},
    "camera_envoyer": {"admin", "agent"},
    "camera_recaler": {"admin", "agent"},
    "analyser": {"admin", "agent"},
    "camera_gerer": {"admin"},
    "comptes": {"admin"},
    "noms": {"admin"},  # catalogue de noms : valider, fusionner, ajouter
}


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, salt_hex, h_hex = stored.split("$")
        h = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2 ** 14, r=8, p=1, dklen=32)
        return hmac.compare_digest(h.hex(), h_hex)
    except ValueError:
        return False


def validate_password(password: str) -> str | None:
    if len(password) < 8:
        return "Le mot de passe doit contenir au moins 8 caractères."
    return None


class LoginLimiter:
    """Freine les essais de mots de passe : 8 échecs en 10 minutes bloquent l'adresse IP 10 minutes."""

    def __init__(self, max_failures: int = 8, window_s: int = 600):
        self.max_failures, self.window_s = max_failures, window_s
        self.failures: dict[str, deque] = defaultdict(deque)

    def blocked(self, ip: str) -> bool:
        q = self.failures[ip]
        while q and time.time() - q[0] > self.window_s:
            q.popleft()
        return len(q) >= self.max_failures

    def fail(self, ip: str) -> None:
        self.failures[ip].append(time.time())

    def reset(self, ip: str) -> None:
        self.failures.pop(ip, None)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def bootstrap_admin(db: Database, password_file) -> str | None:
    """Crée le premier administrateur si la base n'a aucun compte.

    Le mot de passe vient de PV_ADMIN_PASSWORD (secret de l'hébergeur) ; à défaut, il est
    tiré au hasard, affiché dans la console et écrit dans runtime/admin_password.txt.
    Retourne un message pour le journal.
    """
    if db.count_users():
        return None
    username = os.getenv("PV_ADMIN_USER", "admin")
    password = os.getenv("PV_ADMIN_PASSWORD")
    generated = not password
    if generated:
        password = secrets.token_urlsafe(9)
        password_file.parent.mkdir(parents=True, exist_ok=True)
        password_file.write_text(f"Identifiant : {username}\nMot de passe : {password}\n", encoding="utf-8")
        print(f"\n[PisteVision] Compte administrateur créé : {username} / {password}"
              f"\n[PisteVision] (aussi écrit dans {password_file})\n", flush=True)
    db.add_user(username, os.getenv("PV_ADMIN_NAME", "Administrateur"), "admin", hash_password(password))
    return f"Compte administrateur « {username} » créé" + (" (mot de passe généré)" if generated else "")


def public_user(u: dict) -> dict:
    return {"id": u["id"], "username": u["username"], "full_name": u["full_name"], "role": u["role"],
            "droits": sorted(k for k, roles in CAN.items() if u["role"] in roles)}


__all__ = ["COOKIE", "SESSION_HOURS", "CAN", "ROLES", "hash_password", "check_password", "validate_password",
           "LoginLimiter", "new_token", "bootstrap_admin", "public_user"]
