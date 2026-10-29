"""Génère notebooks/PisteVision_YOLOv8_FOD.ipynb (cellules markdown + code)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})


md("""
# PisteVision — Détection de débris (FOD) sur piste par vision par ordinateur

**Équipe :** ALEDI Fidèle · KONOU Luc · SADJINA Christ · ZEGUE Necho Edith — AI4Youth Lomé 2026

**Question scientifique.** Un détecteur d'objets pré-entraîné (YOLOv8), adapté par fine-tuning à des images de débris aéroportuaires, détecte-t-il ces débris de manière suffisamment fiable pour assister une surveillance humaine continue, y compris de nuit et sur piste mouillée ?

**Plan du notebook**
1. Configuration et reproductibilité
2. Données : provenance, licence, structure
3. Analyse exploratoire (EDA)
4. Découpage train / val / test **sans fuite** entre images d'une même vidéo
5. Référence : YOLOv8n pré-entraîné sur COCO, sans adaptation
6. Fine-tuning de YOLOv8n sur FOD-A
7. Évaluation : métriques globales, par classe, par condition (jour / pénombre / nuit, sec / mouillé, petits objets)
8. Exemples de réussites et d'échecs
9. Latence d'inférence sur CPU (station au sol sans GPU)
10. Limites et pistes d'amélioration
""")

md("## 1. Configuration et reproductibilité")
code("""
# Sur Google Colab : décommenter les deux lignes suivantes.
# !pip install -q ultralytics onnx onnxruntime onnxslim
# from google.colab import drive; drive.mount('/content/drive')

import json, os, random, time, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, ultralytics
from ultralytics import YOLO

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()   # racine du dépôt pistevision
VOC = Path(r'../FODPascalVOCFormat-V.2.1/FODPascalVOCFormat-V.2.1/VOC2007')  # à adapter (Colab : /content/drive/MyDrive/...)
if not VOC.is_absolute():
    VOC = (ROOT / VOC).resolve()
DATA = ROOT / 'datasets' / 'fod_yolo'
RUNS = ROOT / 'runs'
DEVICE = os.getenv('PV_DEVICE') or (0 if torch.cuda.is_available() else 'cpu')
print('Python', sys.version.split()[0], '| torch', torch.__version__, '| ultralytics', ultralytics.__version__)
print('GPU :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun', '|', platform.processor())
print('VOC :', VOC, VOC.exists())
""")

md("""
## 2. Données : FOD-A

- **Source :** *FOD-A: A Dataset for Foreign Object Debris in Airports* (Munyer et al., 2021, arXiv:2110.03072), dépôt GitHub `FOD-UNOmaha/FOD-data`. Version utilisée : Pascal VOC v2.1.
- **Contenu :** 33 793 images 300×300 px, 31 catégories de débris, étiquettes de conditions (météo : sec / mouillé ; lumière : forte / pénombre / nuit).
- **Acquisition :** images extraites de vidéos filmées au-dessus du sol (vue plongeante), sur des pistes et des surfaces bétonnées.
- **Licence :** à vérifier sur le dépôt avant toute redistribution ; nous ne redistribuons pas les images, seulement le code qui les prépare.
""")
code("""
import xml.etree.ElementTree as ET
rows = []
for f in sorted((VOC / 'Annotations').glob('*.xml')):
    r = ET.parse(f).getroot(); s = r.find('size'); W, H = int(s.find('width').text), int(s.find('height').text)
    for o in r.findall('object'):
        b = o.find('bndbox'); x1, y1, x2, y2 = [float(b.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        rows.append({'image': f.stem, 'classe': o.find('name').text.strip(), 'W': W, 'H': H,
                     'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
ann = pd.DataFrame(rows)
cond = pd.read_csv(VOC / 'ImageSets/Main/CategorizationData/FOD_categorization_annotations.csv')
cond['image'] = cond['File'].str[:-4]
cond['meteo'] = cond['Weather'].map({0: 'Sec', 1: 'Mouillé'})
cond['lumiere'] = cond['Light'].map({0: 'Forte', 1: 'Pénombre', 2: 'Nuit'})
ann = ann.merge(cond[['image', 'meteo', 'lumiere']], on='image', how='left')
ann['aire_rel'] = (ann.x2 - ann.x1) * (ann.y2 - ann.y1) / (ann.W * ann.H)
ann['cx'] = (ann.x1 + ann.x2) / 2 / ann.W; ann['cy'] = (ann.y1 + ann.y2) / 2 / ann.H
print(f"{ann.image.nunique()} images, {len(ann)} objets, {ann.classe.nunique()} classes")
ann.head()
""")

md("## 3. Analyse exploratoire (EDA)\n\n### 3.1 Qualité des annotations")
code("""
img_sizes = ann.groupby(['W', 'H']).image.nunique()
print('Tailles d\\'image :', img_sizes.to_dict())
print('Objets par image :', ann.groupby('image').size().value_counts().sort_index().to_dict())
print('Boîtes invalides (largeur ou hauteur <= 0) :', int(((ann.x2 <= ann.x1) | (ann.y2 <= ann.y1)).sum()))
print('Boîtes hors image :', int(((ann.x1 < 0) | (ann.y1 < 0) | (ann.x2 > ann.W) | (ann.y2 > ann.H)).sum()))
print('Annotations dupliquées :', int(ann.duplicated(['image', 'classe', 'x1', 'y1', 'x2', 'y2']).sum()))
print('Images sans étiquette de condition :', int(ann.lumiere.isna().sum()))
""")

md("### 3.2 Déséquilibre des classes")
code("""
counts = ann.classe.value_counts()
fig, ax = plt.subplots(figsize=(12, 4))
counts.plot.bar(ax=ax, color='#172b3d'); ax.set_ylabel("Nombre d'objets"); ax.set_title('Répartition des 31 classes de débris')
plt.tight_layout(); plt.show()
print(f"Classe la plus fréquente : {counts.index[0]} ({counts.iloc[0]}) — la plus rare : {counts.index[-1]} ({counts.iloc[-1]}) — rapport {counts.iloc[0] / counts.iloc[-1]:.0f}×")
""")

md("### 3.3 Taille et position des objets")
code("""
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].hist(ann.aire_rel * 100, bins=60, color='#d89222'); axs[0].set_xlabel("Aire de la boîte (% de l'image)"); axs[0].set_title('Taille relative des débris')
axs[0].axvline(1, color='r', ls='--', label='seuil « petit objet » 1 %'); axs[0].legend()
ann.boxplot(column='aire_rel', by='lumiere', ax=axs[1]); axs[1].set_title('Taille selon la lumière'); axs[1].set_ylabel('aire relative'); plt.suptitle('')
axs[2].hist2d(ann.cx, ann.cy, bins=30, cmap='magma'); axs[2].invert_yaxis(); axs[2].set_title('Position du centre des boîtes')
plt.tight_layout(); plt.show()
print(f"Aire médiane : {ann.aire_rel.median():.1%} de l'image ; petits objets (< 1 %) : {(ann.aire_rel < 0.01).mean():.0%}")
""")

md("### 3.4 Conditions de prise de vue")
code("""
per_img = ann.drop_duplicates('image')
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
per_img.lumiere.value_counts().reindex(['Forte', 'Pénombre', 'Nuit']).plot.bar(ax=axs[0], color='#30465a', title='Images par lumière')
per_img.meteo.value_counts().plot.bar(ax=axs[1], color='#2c7654', title='Images par météo')
plt.tight_layout(); plt.show()
pd.crosstab(ann.classe, ann.lumiere).reindex(columns=['Forte', 'Pénombre', 'Nuit']).T
""")

md("### 3.5 Exemples d'images annotées")
code("""
import cv2
def show_grid(images, titles=None, n_cols=6, size=2.4):
    n_rows = int(np.ceil(len(images) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * size, n_rows * size))
    for ax in np.ravel(axs): ax.axis('off')
    for i, im in enumerate(images):
        ax = np.ravel(axs)[i]; ax.imshow(im)
        if titles: ax.set_title(titles[i], fontsize=8)
    plt.tight_layout(); plt.show()

sample = ann.groupby('classe').head(1).head(12)
ims = []
for _, r in sample.iterrows():
    im = cv2.cvtColor(cv2.imread(str(VOC / 'JPEGImages' / f"{r.image}.jpg")), cv2.COLOR_BGR2RGB)
    cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (255, 140, 0), 2); ims.append(im)
show_grid(ims, [f"{r.classe} · {r.lumiere}" for _, r in sample.iterrows()])
""")

md("""
### 3.6 Constat clé : les images viennent de vidéos

Deux identifiants consécutifs sont deux images successives d'une même vidéo, presque identiques. Vérifions ce que cela implique pour le découpage officiel `trainval.txt` / `test.txt`.
""")
code("""
test_ids = [int(x) for x in (VOC / 'ImageSets/Main/test.txt').read_text().split()]
trainval_ids = set(int(x) for x in (VOC / 'ImageSets/Main/trainval.txt').read_text().split())
leak = np.mean([(i + 1) in trainval_ids or (i - 1) in trainval_ids for i in test_ids])
print(f"Images du test officiel dont une image voisine est dans l'entraînement : {leak:.0%}")
ids = [100, 101, 102, 103]
show_grid([cv2.cvtColor(cv2.imread(str(VOC / 'JPEGImages' / f'{i:06d}.jpg')), cv2.COLOR_BGR2RGB) for i in ids], [f'{i:06d}' for i in ids], n_cols=4, size=3)
""")

md("""
**Synthèse de l'EDA**
- Annotations propres (pas de boîte invalide), images toutes en 300×300, presque toujours un seul objet par image.
- Fort déséquilibre des classes : il faudra regarder les résultats **par classe**, pas seulement la moyenne.
- Les objets sont plutôt gros dans l'image (gros plans) : c'est l'inverse d'une caméra fixe de bord de piste, qui verra des débris minuscules. D'où le découpage en tuiles côté application, et la nécessité de tester sur nos propres images.
- La nuit représente environ 13 % des images : suffisant pour **mesurer** la dégradation de nuit.
- **Le découpage officiel est aléatoire image par image** : la plupart des images de test ont une quasi-copie dans l'entraînement. Évaluer dessus surestimerait la performance. Nous construisons notre propre découpage.
""")

md("""
## 4. Découpage sans fuite

`data/prepare_fod.py` reconstitue les séquences vidéo (identifiants consécutifs, même classe, mêmes conditions), puis prend dans chaque séquence des blocs **contigus** : 70 % entraînement, 15 % validation, 15 % test. 8 images tampon sont supprimées à chaque frontière.

Choix motivé : beaucoup de classes n'ont qu'une seule vidéo, donc séparer des vidéos entières priverait certaines classes d'entraînement ou de test. Le découpage par blocs garde toutes les classes partout, tout en séparant les moments de la vidéo. **Limite :** le test contient le même objet physique que l'entraînement, vu à un autre moment. Il ne mesure donc pas la généralisation à des objets nouveaux : c'est le rôle du test sur nos propres photos.

Aucune normalisation manuelle n'est nécessaire : le pipeline YOLO met les pixels à l'échelle [0, 1] et redimensionne les images en conservant les proportions.
""")
code("""
import subprocess
if not (DATA / 'data.yaml').exists():
    subprocess.run([sys.executable, str(ROOT / 'data' / 'prepare_fod.py'), '--voc', str(VOC), '--out', str(DATA)], check=True)
summary = json.loads((DATA / 'split_summary.json').read_text())
meta = pd.read_csv(DATA / 'metadata.csv')
display(pd.DataFrame({k: v for k, v in summary.items() if k in ('train', 'val', 'test')}).T)
display(pd.crosstab(meta.lumiere, meta.split)[['train', 'val', 'test']])
print('Classes absentes du test :', sorted(set(meta[meta.split == 'train'].classe) - set(meta[meta.split == 'test'].classe)) or 'aucune')
""")

md("""
## 5. Référence : YOLOv8n pré-entraîné sur COCO, sans adaptation

COCO ne contient pas de classe « débris ». On mesure donc la détection **agnostique** : le modèle trouve-t-il un objet à l'endroit du débris, quelle que soit la classe annoncée ? C'est la même mesure qui servira à comparer avec notre modèle adapté.
""")
code("""
def load_gt(img_path):
    p = Path(img_path)
    lab = p.parents[2] / 'labels' / p.parent.name / f'{p.stem}.txt'   # images/test/x.jpg -> labels/test/x.txt
    boxes = []
    for line in lab.read_text().split('\\n'):
        if line.strip():
            c, cx, cy, w, h = map(float, line.split()); boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes

def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0

def agnostic_pr(model, paths, imgsz, conf=0.25, iou_thr=0.5):
    tp = fp = fn = 0
    for i in range(0, len(paths), 64):
        batch = paths[i:i + 64]
        for p, res in zip(batch, model.predict(batch, imgsz=imgsz, conf=conf, device=DEVICE, verbose=False)):
            preds = res.boxes.xyxyn.cpu().numpy().tolist(); gts = load_gt(p); used = set()
            for g in gts:
                j = max(range(len(preds)), key=lambda k: box_iou(g, preds[k]), default=None)
                if j is not None and j not in used and box_iou(g, preds[j]) >= iou_thr: tp += 1; used.add(j)
                else: fn += 1
            fp += len(preds) - len(used)
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    return {'precision': round(P, 3), 'rappel': round(R, 3), 'F1': round(2 * P * R / (P + R), 3) if P + R else 0}

test_paths = sorted(str(p) for p in (DATA / 'images' / 'test').glob('*.jpg'))
baseline = YOLO('yolov8n.pt')
res_base = agnostic_pr(baseline, test_paths, imgsz=640)
print('YOLOv8n COCO (sans adaptation) :', res_base)
""")

md("""
## 6. Fine-tuning de YOLOv8n

| Paramètre | Valeur | Justification |
|---|---|---|
| Modèle | YOLOv8n (3,2 M de paramètres) | Plus petite variante : doit tourner en temps réel sur le CPU d'une station au sol |
| Poids de départ | COCO | Transfert : réutilise des filtres visuels génériques, converge plus vite qu'à partir de zéro |
| Taille d'entrée | 320 px | Images natives en 300 px : monter à 640 n'ajouterait pas d'information |
| Retournement vertical | 0,5 | Vue plongeante : un débris n'a pas de « haut » ni de « bas » |
| Rotation | ±15° | Orientation quelconque des objets au sol |
| Variations de teinte et de luminosité | valeurs par défaut | Robustesse aux changements de lumière |
| Arrêt anticipé | patience 10 | Évite le surapprentissage, garde le meilleur modèle sur la validation |
""")
code("""
EPOCHS = 30   # réduire (ex. 15) si le temps de calcul est limité
BEST = RUNS / 'yolov8n_fod' / 'weights' / 'best.pt'
if BEST.exists():
    print('Modèle déjà entraîné (tools/train.py, mêmes paramètres) :', BEST)
else:
    model = YOLO('yolov8n.pt')
    t0 = time.time()
    model.train(data=str(DATA / 'data.yaml'), epochs=EPOCHS, imgsz=320, batch=64, device=DEVICE, seed=SEED,
                flipud=0.5, degrees=15, patience=10, cos_lr=True, project=str(RUNS), name='yolov8n_fod', exist_ok=True,
                workers=4, plots=True)
    print(f"Entraînement : {(time.time() - t0) / 60:.1f} min")
""")

md("### 6.1 Courbes de perte et de performance par époque")
code("""
BEST = RUNS / 'yolov8n_fod' / 'weights' / 'best.pt'
log = pd.read_csv(RUNS / 'yolov8n_fod' / 'results.csv'); log.columns = log.columns.str.strip()
fig, axs = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, k in zip(axs[:3], ['box_loss', 'cls_loss', 'dfl_loss']):
    ax.plot(log.epoch, log[f'train/{k}'], label='entraînement'); ax.plot(log.epoch, log[f'val/{k}'], label='validation')
    ax.set_title(k); ax.set_xlabel('époque'); ax.legend()
axs[3].plot(log.epoch, log['metrics/mAP50(B)'], label='mAP@0.5'); axs[3].plot(log.epoch, log['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
axs[3].plot(log.epoch, log['metrics/precision(B)'], ls='--', label='précision'); axs[3].plot(log.epoch, log['metrics/recall(B)'], ls='--', label='rappel')
axs[3].set_title('Validation'); axs[3].set_xlabel('époque'); axs[3].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""
## 7. Évaluation sur le test (jamais vu pendant l'entraînement)

- **IoU** (intersection sur union) : recouvrement entre la boîte prédite et la vraie boîte.
- **mAP@0.5** : précision moyenne quand une détection est jugée correcte dès 50 % de recouvrement.
- **mAP@0.5:0.95** : moyenne sur des seuils de 50 % à 95 %, beaucoup plus exigeante sur la précision de la boîte.
- **Rappel** : part des débris réellement présents que le modèle retrouve. C'est la métrique la plus importante pour la sécurité : un débris manqué coûte plus cher qu'une fausse alerte vérifiée par un agent.
""")
code("""
best = YOLO(str(BEST))
m = best.val(data=str(DATA / 'data.yaml'), split='test', imgsz=320, batch=64, device=DEVICE, project=str(RUNS), name='test', exist_ok=True)
glob_res = {'mAP@0.5': m.box.map50, 'mAP@0.5:0.95': m.box.map, 'précision': m.box.mp, 'rappel': m.box.mr}
print({k: round(float(v), 3) for k, v in glob_res.items()})
per_class = pd.DataFrame({'classe': [m.names[i] for i in m.box.ap_class_index], 'mAP@0.5': m.box.ap50, 'mAP@0.5:0.95': m.box.ap,
                          'précision': m.box.p, 'rappel': m.box.r}).round(3).sort_values('mAP@0.5:0.95')
per_class
""")

md("### 7.1 Comparaison avec la référence (détection agnostique, même jeu de test)")
code("""
res_ft = agnostic_pr(best, test_paths, imgsz=320)
cmp = pd.DataFrame([res_base, res_ft], index=['YOLOv8n COCO (sans adaptation)', 'YOLOv8n fine-tuné FOD-A'])
display(cmp)
cmp.plot.bar(figsize=(8, 3.5), rot=0, color=['#30465a', '#d89222', '#2c7654']); plt.ylim(0, 1); plt.title('Apport du fine-tuning'); plt.show()
""")

md("### 7.2 Robustesse : nuit, pluie, petits objets\n\nLe jury demande une surveillance **24 h/24** : mesurons la dégradation quand la lumière baisse.")
code("""
subsets = {'Lumière forte': 'lumiere_Bright', 'Pénombre': 'lumiere_Dim', 'Nuit': 'lumiere_Dark',
           'Sec': 'meteo_Dry', 'Mouillé': 'meteo_Wet', 'Objets normaux': 'taille_normal', 'Petits objets (< 1 %)': 'taille_petit'}
rows = []
base_yaml = (DATA / 'data.yaml').read_text()
for name, key in subsets.items():
    y = DATA / f'subset_{key}.yaml'
    y.write_text(base_yaml.replace('val: images/val', f'val: lists/test_{key}.txt'))
    r = best.val(data=str(y), split='val', imgsz=320, batch=64, device=DEVICE, verbose=False, plots=False, project=str(RUNS), name='subsets', exist_ok=True)
    rows.append({'sous-ensemble': name, 'images': len((DATA / 'lists' / f'test_{key}.txt').read_text().split()),
                 'mAP@0.5': r.box.map50, 'mAP@0.5:0.95': r.box.map, 'rappel': r.box.mr})
cond_df = pd.DataFrame(rows).round(3).set_index('sous-ensemble')
display(cond_df)
cond_df[['mAP@0.5:0.95', 'rappel']].plot.bar(figsize=(10, 3.5), rot=20, color=['#172b3d', '#d89222']); plt.ylim(0, 1); plt.title('Performance par condition'); plt.show()
""")

md("## 8. Exemples de réussites et d'échecs")
code("""
records = []
for i in range(0, len(test_paths), 64):
    batch = test_paths[i:i + 64]
    for p, res in zip(batch, best.predict(batch, imgsz=320, conf=0.25, device=DEVICE, verbose=False)):
        preds = res.boxes.xyxyn.cpu().numpy().tolist(); gts = load_gt(p)
        best_iou = max([box_iou(g, q) for g in gts for q in preds], default=0)
        records.append({'path': p, 'n_pred': len(preds), 'iou': best_iou, 'conf': float(res.boxes.conf.max()) if len(preds) else 0})
rec = pd.DataFrame(records).merge(meta.assign(path=meta.image.map(lambda x: str(DATA / 'images' / 'test' / x))), on='path')
missed = rec[rec.iou < 0.5]
print(f"Images où le débris est manqué ou mal localisé : {len(missed)} / {len(rec)} ({len(missed) / len(rec):.1%})")
display(missed.groupby('lumiere').size().rename('échecs').to_frame().join(rec.groupby('lumiere').size().rename('total')).assign(taux=lambda d: (d['échecs'] / d['total']).round(3)))

def annotated(path):
    res = best.predict(path, imgsz=320, conf=0.25, device=DEVICE, verbose=False)[0]
    im = cv2.cvtColor(res.plot(line_width=1, font_size=8), cv2.COLOR_BGR2RGB)
    H, W = im.shape[:2]
    for g in load_gt(path):
        cv2.rectangle(im, (int(g[0] * W), int(g[1] * H)), (int(g[2] * W), int(g[3] * H)), (0, 255, 0), 1)
    return im

good = rec[rec.iou >= 0.8].sample(6, random_state=SEED)
show_grid([annotated(p) for p in good.path], [f"{c} · {l}" for c, l in zip(good.classe, good.lumiere)])
bad = missed.sample(min(12, len(missed)), random_state=SEED)
show_grid([annotated(p) for p in bad.path], [f"{c} · {l} · IoU {i:.2f}" for c, l, i in zip(bad.classe, bad.lumiere, bad.iou)])
""")

md("""
**Analyse des échecs** (vert = vérité terrain, couleur = prédiction) — à compléter après exécution :
- Quelles classes et quelles conditions reviennent le plus dans les échecs ?
- Échecs typiques attendus : objets fins (fils, ruban adhésif) qui se confondent avec les fissures et marquages ; objets sombres de nuit ; reflets sur piste mouillée.
""")

md("## 9. Export et latence sur CPU\n\nLa station au sol n'a pas forcément de GPU : on exporte en ONNX et on mesure le temps par image avec ONNX Runtime sur CPU, comme dans l'application.")
code("""
onnx_path = Path(best.export(format='onnx', imgsz=320, simplify=True))
import onnxruntime as ort
sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
x = np.random.rand(1, 3, 320, 320).astype(np.float32)
for _ in range(5): sess.run(None, {sess.get_inputs()[0].name: x})
t = []
for _ in range(100):
    t0 = time.perf_counter(); sess.run(None, {sess.get_inputs()[0].name: x}); t.append((time.perf_counter() - t0) * 1000)
print(f"Latence CPU ({platform.processor() or 'CPU'}) : médiane {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms → {1000 / np.median(t):.0f} images/s")
print('Avec découpage 2×2 (5 passages) :', f"≈ {5 * np.median(t):.0f} ms par image")
import shutil; (ROOT / 'models').mkdir(exist_ok=True); shutil.copy(onnx_path, ROOT / 'models' / 'pistevision_yolov8n.onnx')
""")

md("""
## 10. Limites et pistes d'amélioration

**Limites**
1. **Écart de domaine.** FOD-A montre des gros plans d'un objet presque centré ; une caméra de bord de piste verra une scène large et des débris de quelques pixels. Les scores ci-dessus ne s'appliquent pas tels quels à une vraie piste.
2. **Test intra-vidéo.** Le même objet physique apparaît en entraînement et en test (à des moments différents) : la généralisation à des objets nouveaux n'est pas mesurée ici.
3. **Pas de données locales.** Aucune image de l'aéroport de Lomé ; les surfaces, la poussière et la lumière locales peuvent dégrader les résultats.
4. **Nuit en caméra visible.** La performance de nuit dépend de l'éclairage de piste ; une caméra thermique sera nécessaire pour une vraie surveillance 24 h/24.
5. **Une seule architecture.** Comparaison limitée à YOLOv8n avec et sans adaptation.

**Pistes d'amélioration (sprint de novembre)**
- Comparer avec **RT-DETR** (détecteur à base de Transformers) sur le même protocole.
- Constituer un petit jeu d'images **locales** annotées (objets posés sur bitume, plans larges) pour mesurer et réduire l'écart de domaine.
- Tester le découpage en tuiles sur des scènes larges, et une détection de changement par rapport à l'image de la piste vide.
- Évaluer une caméra **thermique** pour la nuit.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent.parent / "notebooks" / "PisteVision_YOLOv8_FOD.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("écrit :", out)
