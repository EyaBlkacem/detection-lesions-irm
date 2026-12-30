"""D. Meme protocole pour les 3 modeles.
Usage : python 08_evaluer.py val    (choisir le modele et le seuil)
        python 08_evaluer.py test   (une seule fois, a la fin)
"""
import importlib, sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou
from config import ROOT, DATASET
frcnn = importlib.import_module("07_train_frcnn")

split = sys.argv[1]
device = "cuda" if torch.cuda.is_available() else "cpu"
out = ROOT / "resultats" / split; out.mkdir(parents=True, exist_ok=True)
data = frcnn.MRI(split)

def predict_yolo(path):
    from ultralytics import YOLO
    m = YOLO(path)
    def f(i):
        r = m.predict(str(data.files[i]), imgsz=640, conf=0.001, iou=0.6, verbose=False)[0].boxes
        return r.xyxy.cpu(), r.conf.cpu()
    return f

def predict_frcnn(path):
    m = frcnn.build(pretrained=False)
    m.load_state_dict(torch.load(path, map_location=device))
    m.roi_heads.score_thresh = 0.001
    m.to(device).eval()
    def f(i):
        with torch.no_grad():
            p = m([data[i][0].to(device)])[0]
        return p["boxes"].cpu(), p["scores"].cpu()
    return f

def match(pred, scores, gt, conf, thr):
    """Appariement glouton par score decroissant : TP, FP, FN et IoU des TP."""
    pred = pred[scores >= conf][scores[scores >= conf].argsort(descending=True)]
    used, tp, fp, ious = set(), 0, 0, []
    m = box_iou(pred, gt)
    for i in range(len(pred)):
        cand = [(m[i, j].item(), j) for j in range(len(gt)) if j not in used]
        v, j = max(cand, default=(0, None))
        if v >= thr:
            used.add(j); tp += 1; ious.append(v)
        else:
            fp += 1
    return tp, fp, len(gt) - len(used), ious

def score(preds, gts, conf, thr=0.5):
    TP = FP = FN = 0; I = []
    for (b, s), g in zip(preds, gts):
        tp, fp, fn, ious = match(b, s, g, conf, thr)
        TP += tp; FP += fp; FN += fn; I += ious
    P, R = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-9),
                iou_moyen=float(np.mean(I)) if I else 0.0, TP=TP, FP=FP, FN=FN,
                FP_par_image=FP / len(gts))

models = {"YOLO (baseline)": (predict_yolo, ROOT / "runs/yolo_base/weights/best.pt"),
          "Faster R-CNN": (predict_frcnn, ROOT / "runs/frcnn/best.pt"),
          "YOLO ameliore": (predict_yolo, ROOT / "runs/yolo_ameliore/weights/best.pt")}
gts = [data[i][1]["boxes"] for i in range(len(data))]
# le seuil de confiance de chaque modele est choisi sur VAL puis reutilise sur TEST
thr_file = ROOT / "resultats" / "seuils.csv"
if split == "test":
    best_conf = pd.read_csv(thr_file, index_col=0).conf.to_dict()
table, curves, chosen = [], [], {}
for name, (make, path) in models.items():
    if not path.exists():
        print("absent :", path); continue
    fn = make(str(path))
    preds = [fn(i) for i in range(len(data))]
    metric = MeanAveragePrecision()
    metric.update([dict(boxes=b, scores=s, labels=torch.ones(len(b), dtype=torch.int64)) for b, s in preds],
                  [data[i][1] for i in range(len(data))])
    r = metric.compute()
    for c in np.round(np.arange(0.05, 0.96, 0.05), 2):
        for t in (0.3, 0.5, 0.75):
            curves.append(dict(modele=name, conf=c, iou=t, **score(preds, gts, c, t)))
    if split == "val":
        best_conf_name = max(np.round(np.arange(0.05, 0.96, 0.05), 2), key=lambda c: score(preds, gts, c)["f1"])
    else:
        best_conf_name = best_conf[name]
    chosen[name] = best_conf_name
    table.append(dict(modele=name, conf=best_conf_name, **score(preds, gts, best_conf_name),
                      mAP50=r["map_50"].item(), mAP50_95=r["map"].item()))
    # exemples : vert = verite terrain, rouge = prediction
    folders = {k: out / name.replace(" ", "_") / k for k in ("correct", "faux_positifs", "faux_negatifs", "localisation")}
    for d in folders.values():
        d.mkdir(parents=True, exist_ok=True)
    count = dict.fromkeys(folders, 0)
    for i, (b, s) in enumerate(preds):
        tp, fp, fnn, _ = match(b, s, gts[i], best_conf_name, 0.5)
        kept = b[s >= best_conf_name]
        overlap = len(kept) and len(gts[i]) and 0.1 <= box_iou(kept, gts[i]).max() < 0.5
        kind = "localisation" if overlap else "faux_negatifs" if fnn else "faux_positifs" if fp else "correct" if tp else None
        if kind and count[kind] < 15:
            count[kind] += 1
            img = cv2.imread(str(data.files[i]))
            for boxes, color in ((gts[i], (0, 255, 0)), (kept, (0, 0, 255))):
                for x1, y1, x2, y2 in boxes.int().tolist():
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
            cv2.imwrite(str(folders[kind] / data.files[i].name), img)

res = pd.DataFrame(table); res.to_csv(out / "comparaison.csv", index=False)
print(res.round(3).to_string(index=False))
if split == "val":
    pd.Series(chosen, name="conf").to_csv(thr_file)
cur = pd.DataFrame(curves); cur.to_csv(out / "seuils_conf_iou.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, k in zip(ax, ("precision", "recall", "f1")):
    for name, g in cur[cur.iou == 0.5].groupby("modele"):
        a.plot(g.conf, g[k], label=name)
    a.set_title(k); a.set_xlabel("seuil de confiance"); a.legend()
plt.tight_layout(); plt.savefig(out / "seuils.png", dpi=120); plt.close()

# courbes d'apprentissage
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for run, name in (("yolo_base", "YOLO"), ("yolo_ameliore", "YOLO ameliore")):
    f = ROOT / "runs" / run / "results.csv"
    if f.exists():
        h = pd.read_csv(f); h.columns = h.columns.str.strip()
        ax[0].plot(h["train/box_loss"], label=name); ax[1].plot(h["metrics/mAP50(B)"], label=name)
f = ROOT / "runs/frcnn/history.csv"
if f.exists():
    h = pd.read_csv(f); ax[0].plot(h.loss, label="Faster R-CNN"); ax[1].plot(h.map50, label="Faster R-CNN")
ax[0].set_title("loss train (echelles differentes)"); ax[1].set_title("mAP@50 val")
for a in ax:
    a.set_xlabel("epoque"); a.legend()
plt.tight_layout(); plt.savefig(out / "courbes_apprentissage.png", dpi=120)
