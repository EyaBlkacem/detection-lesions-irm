# Projet 4, sujet 3 : détection de lésions mammaires sur IRM (groupe XX, ACR5)

> Prototype académique : ne remplace pas un diagnostic médical.

**Rendu : vendredi 1er janvier 2027, sur Google Classroom uniquement (−1 point par jour de retard).**

## Planning
| Jour | À faire |
|---|---|
| Mer. 30 | Étapes 0 à 3 (annotation) |
| Jeu. 31 | Étapes 4 à 8 (contrôle, entraînement, évaluation) |
| Ven. 1er | Application, rapport, GitHub, dépôt Classroom |

## Ce qu'il y a dans votre dataset
- 2041 images JPG en niveaux de gris, 226×311 ou 227×311, 9 patientes.
- Nom : `ACR5_<patiente>_W<phase>_<coupe>.jpg`.
- W0 à W7 : 8 acquisitions de la même coupe, probablement les temps de l'injection de contraste (à confirmer avec l'enseignante).
- Conséquence : on annote **seulement W2** (environ 255 images), puis un script recopie les boîtes sur les autres phases. Vous vérifiez ensuite.
- Certaines images portent du texte incrusté (WW, TR, TE) : ce n'est pas une lésion.

## Étape 0 : installation
Décompressez le projet, puis copiez le dossier `ACR5` (les images) à côté des scripts.
```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```
Dans `config.py`, remplacez `Groupe_XX` par votre numéro de groupe.

## Étape 1 : exploration (A.1)
```bash
python 01_exploration.py
python 02_preparer_cvat.py
```
Résultats : dossier `exploration/` et fichier `cvat_W2.zip`.

## Étape 2 : installer CVAT en local (données confidentielles)
Il faut Docker Desktop et Git.
```bash
git clone https://github.com/cvat-ai/cvat
cd cvat
docker compose up -d
docker exec -it cvat_server bash -ic "python3 ~/manage.py createsuperuser"
```
Ouvrez http://localhost:8080.

## Étape 3 : annoter (A.2)
1. Create task, nom `ACR5_W2`, un label `lesion` de type rectangle.
2. Glissez `cvat_W2.zip`. Dans Advanced, choisissez l'ordre **Natural**.
3. Raccourcis : `N` dessine un rectangle, `F` image suivante, `D` précédente, `Ctrl+S` sauvegarder.

### Protocole d'annotation
- Une seule classe : `lesion` (id 0).
- Boîte sur la zone rehaussée suspecte (masse bien délimitée ou foyer anormal), au plus près du bord visible, prolongements attachés compris.
- Une boîte par lésion séparée.
- Ne pas annoter : cœur, vaisseaux, mamelon, peau, muscle, tissu glandulaire normal.
- Parcourir les coupes dans l'ordre : une lésion apparaît, grossit puis disparaît.
- Aucune lésion visible : ne rien dessiner (l'image reste, avec un `.txt` vide).
- La catégorie ACR5 ne prouve pas qu'une image contient une lésion.
- Cas douteux : noter le nom de l'image dans le commentaire de `annotations.csv`.
- Ces annotations sont pédagogiques et non validées par un expert.

### Exporter (deux exports)
- Menu ⋮ → Export dataset → **Ultralytics YOLO Detection 1.0** → `export_yolo.zip`
- Menu ⋮ → Export dataset → **CVAT for images 1.1** → `export_cvat.zip`

## Étape 4 : construire et contrôler la base (A.4, A.5)
```bash
python 03_construire_base.py export_yolo.zip export_cvat.zip
python 04_valider.py
```
Ouvrez **toutes les images de `Groupe_XX_ACR5/planches/`** (W0 à W7 côte à côte).
- Boîte fausse sur toute la coupe : corrigez dans CVAT, réexportez, relancez.
- Boîte fausse sur une seule phase (la patiente a bougé) : créez `corrections/ACR5_1_W5_7.txt` avec la bonne ligne YOLO (fichier vide s'il n'y a pas de lésion), puis relancez.

Quand tout est bon, remplissez les colonnes `verifie` et `commentaire` de `annotations.csv`. Relancer l'étape 03 les efface, donc remplissez-les à la fin.

Ajoutez une copie de ce protocole (`README.md`) dans `Groupe_XX_ACR5/`.

## Étape 5 : découpage par patiente (B)
```bash
python 05_split.py
```
- 5 patientes en train, 2 en validation, 2 en test : aucune patiente dans deux ensembles.
- W0 (avant contraste) est livrée mais exclue de l'apprentissage, car la lésion y est peu visible.
- Images sans lésion conservées : elles apprennent au modèle à limiter les faux positifs.
- Redimensionnement à 640 et normalisation faits par les modèles. Augmentations appliquées seulement au train, boîtes transformées avec l'image.

## Étapes 6 et 7 : les trois modèles (C), avec GPU
```bash
python 06_train_yolo.py base
python 07_train_frcnn.py
python 06_train_yolo.py ameliore
```

### Sans GPU : Google Colab
Colab envoie les images chez Google : **demandez d'abord l'accord de l'enseignante**.
Compressez le dossier du projet (avec `dataset/`, sans `.venv`) en `projet.zip` sur votre Drive privé. Dans Colab : Exécution → Modifier le type → GPU.
```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/projet.zip -d /content/projet
%cd /content/projet
!pip install -q ultralytics torchmetrics pycocotools
!sed -i "s|^path:.*|path: $PWD/dataset|" dataset/data.yaml
!python 06_train_yolo.py base
!python 07_train_frcnn.py
!python 06_train_yolo.py ameliore
!python 08_evaluer.py val
!zip -qr /content/drive/MyDrive/resultats.zip runs resultats
```
Si `projet.zip` contient un dossier parent, faites `%cd` dans ce dossier. En cas de « out of memory », réduisez `batch`.

Choix à expliquer à la soutenance :
| Modèle | Principe | Pourquoi |
|---|---|---|
| YOLO11s | une étape : boîtes et classes en un passage | rapide, taille « s » adaptée à un petit dataset |
| Faster R-CNN R50-FPN | deux étapes : propositions (RPN) puis classification et ajustement | souvent précis, FPN aide pour les petites lésions |
| YOLO amélioré | augmentations adaptées à l'IRM, AdamW, cosine, couches gelées | limiter le surapprentissage (9 patientes) |

L'amélioration n'est pas garantie : on **mesure** son effet et on le dit, même s'il est négatif.

## Étape 8 : évaluation (D)
```bash
python 08_evaluer.py val     # choisir le modèle et les seuils
python 08_evaluer.py test    # UNE seule fois, à la fin
```
- Precision, Recall, IoU moyen : au seuil de confiance qui maximise F1 sur validation, IoU 0.5.
- mAP@50 et mAP@50:95 : calculés par torchmetrics, de la même façon pour les 3 modèles.
- `resultats/` contient le tableau, les courbes, l'effet des seuils et des exemples (vert = annotation, rouge = prédiction).

## Étape 9 : application (F)
```bash
streamlit run app.py
```

## Étape 10 : traçabilité (E) et GitHub
- Configurations gardées dans `runs/*/args.yaml`, `runs/frcnn/config.json`, `dataset/split.csv`.
- `pip freeze > versions.txt`
```bash
git init
git add *.py requirements.txt README.md .gitignore versions.txt
git status        # vérifier : aucune image, aucun label, aucun poids
git commit -m "Projet 4 : detection de lesions mammaires"
git branch -M main
git remote add origin https://github.com/EyaBlkacem/detection-lesions-irm.git
git push -u origin main
```
Créez le dépôt **privé** sur GitHub avant le `push`, et donnez l'accès à l'enseignante.

## Chargement du modèle final
Placez les poids dans `runs/<experience>/weights/best.pt` (YOLO) ou `runs/frcnn/best.pt`, puis lancez l'application.

## Checklist Classroom
- [ ] `Groupe_XX_ACR5/` : images, labels, cvat_annotations, overlays, data.yaml, annotations.csv, README.md
- [ ] Code et lien GitHub
- [ ] Rapport (`RAPPORT.md` complété, exporté en PDF)
- [ ] Poids du modèle final
- [ ] Application testée et présentation pour la soutenance
- [ ] Lien Drive privé accessible à l'enseignante si les fichiers sont lourds (rendu sur Classroom quand même)
