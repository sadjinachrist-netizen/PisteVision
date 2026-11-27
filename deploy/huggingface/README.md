---
title: PisteVision
emoji: 🛫
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Détection de débris (FOD) sur piste par IA, AI4Youth 2026
---

# PisteVision : démonstration en ligne

Détection en temps réel de débris (FOD) sur les pistes d'aéroport : caméras fixes, modèle YOLOv8n entraîné sur FOD-A,
et comparaison avec l'image de la piste propre pour signaler aussi les objets inconnus. L'agent garde toujours la décision.

Projet finaliste du hackathon AI4Youth 2026 (catégorie Aéronautique) : ALEDI Fidèle, KONOU Luc, SADJINA Christ, ZEGUE Necho Edith.

- **Connexion** : les comptes sont créés par l'administrateur (pas d'inscription libre).
- **Caméra de démonstration** : une vidéo de test tourne en boucle dès le démarrage.
- **Téléphone comme caméra** : ouvrez `/camera.html` sur un téléphone, connectez-vous avec un compte agent et touchez Démarrer.

Cette instance de démonstration est remise à zéro à chaque redémarrage. Pour un aéroport, la même application
s'installe en local, sur le réseau de l'aéroport, sans internet.

Code source : https://github.com/sadjinachrist-netizen/PisteVision
