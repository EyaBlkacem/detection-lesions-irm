# Détection de lésions mammaires sur IRM par deep learning
Groupe XX, catégorie ACR5. Membres : [noms]. Enseignante : Dr. Ing. Rihab LAAJILI. 2026/2027.
> Prototype académique : ne remplace pas un diagnostic médical.

## 1. Contexte et objectifs
Localiser par boîtes englobantes les lésions sur des IRM mammaires, construire la base annotée, comparer YOLO, Faster R-CNN et une version améliorée, puis proposer une application de démonstration. ACR est une catégorie de classement, pas un stade de cancer.

## 2. État de l'art
| Étude | Architecture | Données | Résultats | Limites |
|---|---|---|---|---|
| Ayatollahi et al., détection en DCE-MRI ultrarapide | RetinaNet 3D modifié | 489 examens, 462 patientes, 572 lésions | taux de détection 0.90 à 4 faux positifs par sein normal | un seul centre, données non publiques, pas de cas sans lésion |
| Zhang et al., Academic Radiology, 2023 | Mask R-CNN puis ResNet50 | tests sur 176 et 84 cas | sensibilité 96 % et 81 % | même hôpital et même machine, faux positifs dus aux vaisseaux et au parenchyme |
| Gui et al., Bioengineering, 2024 | Faster R-CNN amélioré (VGG16) | environ 485 lésions internes et 220 cas Duke | mAP 0.752, sensibilité 0.95 | pas d'information temporelle ni ADC, poids ImageNet |

Les métriques et les protocoles diffèrent : ces chiffres ne sont pas directement comparables entre eux ni avec les nôtres.

Méthodes de base : Faster R-CNN (deux étapes, propositions par un RPN) et YOLO (une étape, régression directe des boîtes).

## 3. Données
2041 images, 9 patientes, 8 phases (W0 à W7), 226×311 ou 227×311, niveaux de gris.
[insérer exploration/images_par_patient.png et exemples_phases.png]
Difficultés : [petites lésions, rehaussement normal, vaisseaux, mouvement entre phases, texte incrusté]

## 4. Protocole d'annotation et contrôle qualité
[recopier le protocole du README]
Annotation manuelle sur W2, propagation aux autres phases, vérification visuelle, corrections.
Résultats de la validation : [recopier rapport_validation.txt]. Images corrigées : [nombre]. Cas ambigus : [liste].

## 5. Préparation
Découpage par patiente : [sortie de 05_split.py]. W0 exclue de l'apprentissage. Justification : [..]

## 6. Modèles et expériences
[tableau des hyperparamètres : version, taille, epochs, batch, optimiseur, lr, augmentations, GPU, durée]

## 7. Résultats
| Modèle | Precision | Recall | IoU moyen | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|
| YOLO baseline | | | | | |
| Faster R-CNN | | | | | |
| YOLO amélioré | | | | | |

Modèle final (choisi sur validation) : [..]. Résultat sur test : [..]
[courbes_apprentissage.png, seuils.png]

## 8. Analyse des erreurs
Exemples corrects, faux positifs, faux négatifs, erreurs de localisation : [images et explication]
Effet des seuils de confiance et d'IoU : [seuils_conf_iou.csv]

## 9. Limites
- 9 patientes seulement, 2 en test : résultats très variables d'une patiente à l'autre.
- Annotations non validées par un radiologue.
- Boîtes propagées entre phases : possibles décalages.
- Coupes et phases voisines très ressemblantes : le nombre d'images surestime la diversité.
- JPG 2D sans métadonnées, un seul type de données (ACR5).

## 10. Conclusion
[..]

## Références
1. Ren et al., Faster R-CNN, https://arxiv.org/abs/1506.01497
2. Redmon et al., You Only Look Once, https://arxiv.org/abs/1506.02640
3. Ultralytics, https://docs.ultralytics.com/
4. Ayatollahi et al., Automatic Breast Lesion Detection in Ultrafast DCE-MRI Using Deep Learning, https://arxiv.org/abs/2102.03932
5. Zhang et al., Mask R-CNN + ResNet50, https://pmc.ncbi.nlm.nih.gov/articles/PMC10515321/
6. Gui et al., Improved Faster R-CNN in DCE-MRI, https://pmc.ncbi.nlm.nih.gov/articles/PMC11673413/

Assistance IA : Claude (Anthropic) pour le code et la structure du rapport, à vérifier et expliquer par le groupe.
