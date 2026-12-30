"""C. Approche 1 (baseline) et Approche 3 (amelioration : augmentations adaptees a l'IRM).
Usage : python 06_train_yolo.py base      puis      python 06_train_yolo.py ameliore
"""
import sys
from ultralytics import YOLO
from config import ROOT, DATASET

if __name__ == "__main__":
    mode = sys.argv[1]
    common = dict(data=str(DATASET / "data.yaml"), imgsz=640, epochs=80, patience=20, batch=16,
                  seed=42, deterministic=True, project=str(ROOT / "runs"), name=f"yolo_{mode}", exist_ok=True)
    extra = {
        "base": {},   # reglages par defaut d'Ultralytics
        "ameliore": dict(
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.3,     # image en gris : seule la luminosite varie
            degrees=10, translate=0.1, scale=0.3, fliplr=0.5, flipud=0.0,
            mosaic=0.5, close_mosaic=15,          # moins de mosaique : garde l'anatomie
            optimizer="AdamW", lr0=0.001, cos_lr=True, weight_decay=0.001, freeze=10),
    }[mode]
    YOLO("yolo11s.pt").train(**common, **extra)   # les parametres sont sauves dans runs/.../args.yaml
