"""Catalogue des noms d'objets proposés à l'agent quand il confirme un objet inconnu.

Deux niveaux : une famille (obligatoire, facile à choisir) et un nom précis (facultatif).
Chaque nom porte la classe d'entraînement correspondante : pour les 31 classes déjà apprises par
le modèle, c'est le nom anglais du modèle (l'agent qui choisit « Boulon » enrichit la classe Bolt) ;
pour un nom nouveau, c'est le nom lui-même.

Un nom tapé librement (« Autre, préciser ») est enregistré « en attente » : l'administrateur le
valide ou le fusionne avec un nom existant avant qu'il serve à l'entraînement.
"""
from __future__ import annotations

FOREIGN_CLASS = "Corps étranger"  # classe commune des objets qui n'ont pas encore assez d'images

FAMILLES: list[tuple[str, str]] = [
    ("metal", "Pièce métallique"),
    ("outil", "Outil"),
    ("caoutchouc", "Caoutchouc ou pneu"),
    ("plastique", "Plastique ou emballage"),
    ("mineral", "Pierre, béton ou asphalte"),
    ("bois", "Bois ou carton"),
    ("textile", "Tissu, sangle ou câble"),
    ("electrique", "Pile, batterie ou électronique"),
    ("animal", "Animal"),
    ("autre", "Autre"),
]
FAMILLE_IDS = {k for k, _ in FAMILLES}

# (famille, nom affiché, classe d'entraînement ou None si nouveau nom)
NOMS: list[tuple[str, str, str | None]] = [
    ("metal", "Boulon", "Bolt"), ("metal", "Écrou", "Nut"), ("metal", "Vis", "Screw"), ("metal", "Rondelle", "Washer"),
    ("metal", "Boulon avec écrou", "BoltNutSet"), ("metal", "Boulon avec rondelle", "BoltWasher"),
    ("metal", "Clou", "Nail"), ("metal", "Morceau de tôle", "MetalSheet"), ("metal", "Pièce métallique", "MetalPart"),
    ("metal", "Pièce de collier", "ClampPart"), ("metal", "Bouchon de réservoir", "FuelCap"),
    ("metal", "Canette", "SodaCan"), ("metal", "Bague", None), ("metal", "Rivet", None), ("metal", "Goupille", None),
    ("outil", "Clé", "Wrench"), ("outil", "Clé à molette", "AdjustableWrench"), ("outil", "Pince", "Pliers"),
    ("outil", "Marteau", "Hammer"), ("outil", "Tournevis", "Screwdriver"), ("outil", "Cutter", "Cutter"),
    ("outil", "Serre-joint", "AdjustableClamp"), ("outil", "Stylo", "Pen"),
    ("caoutchouc", "Morceau de pneu", None), ("caoutchouc", "Durite ou tuyau", "Hose"),
    ("caoutchouc", "Joint en caoutchouc", None),
    ("plastique", "Pièce en plastique", "PlasticPart"), ("plastique", "Étiquette", "Label"),
    ("plastique", "Ruban adhésif", "Tape"), ("plastique", "Étiquette de bagage", "LuggageTag"),
    ("plastique", "Morceau de bagage", "LuggagePart"), ("plastique", "Bouteille", None),
    ("plastique", "Sac plastique", None),
    ("mineral", "Caillou", "Rock"), ("mineral", "Écaille de peinture", "PaintChip"),
    ("mineral", "Morceau de béton", None), ("mineral", "Morceau d'asphalte", None),
    ("bois", "Morceau de bois", "Wood"), ("bois", "Carton", None),
    ("textile", "Fil ou câble", "Wire"), ("textile", "Chiffon", None), ("textile", "Sangle", None),
    ("electrique", "Batterie ou pile", "Battery"),
    ("animal", "Oiseau", None), ("animal", "Autre animal", None),
]
