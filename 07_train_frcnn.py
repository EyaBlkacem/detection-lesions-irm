"""C. Approche 2 : Faster R-CNN ResNet50-FPN pre-entraine COCO."""
import json, random
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from config import ROOT, DATASET

CFG = dict(epochs=30, batch=4, lr=0.005, momentum=0.9, weight_decay=0.0005, step=10, patience=8, seed=42)

class MRI(Dataset):
    def __init__(self, split, augment=False):
        self.files = sorted((DATASET / "images" / split).glob("*.jpg"))
        self.split, self.augment = split, augment
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        f = self.files[i]
        img = F.to_tensor(Image.open(f).convert("RGB"))
        H, W = img.shape[1:]
        boxes = []
        for line in (DATASET / "labels" / self.split / f"{f.stem}.txt").read_text().split("\n"):
            if line.strip():
                _, x, y, w, h = map(float, line.split())
                boxes.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augment and random.random() < 0.5:        # flip horizontal : image ET boites
            img = F.hflip(img)
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        if self.augment:
            img = F.adjust_brightness(img, random.uniform(0.8, 1.2))
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}

def build(pretrained=True):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None,
                                       min_size=640, max_size=896)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 2)   # fond + lesion
    return model

def collate(batch):
    return tuple(zip(*batch))

@torch.no_grad()
def evaluate(model, split, device):
    model.eval()
    metric = MeanAveragePrecision()
    for imgs, targets in DataLoader(MRI(split), batch_size=4, collate_fn=collate):
        preds = model([i.to(device) for i in imgs])
        metric.update([{k: v.cpu() for k, v in p.items()} for p in preds], list(targets))
    r = metric.compute()
    return r["map_50"].item(), r["map"].item()

if __name__ == "__main__":
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "runs" / "frcnn"; out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(CFG, indent=2))
    loader = DataLoader(MRI("train", augment=True), batch_size=CFG["batch"], shuffle=True,
                        collate_fn=collate, num_workers=2)
    model = build().to(device)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=CFG["lr"],
                          momentum=CFG["momentum"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.StepLR(opt, CFG["step"], 0.1)
    best, wait, history = -1, 0, []
    for epoch in range(1, CFG["epochs"] + 1):
        model.train(); total = 0
        for imgs, targets in loader:
            losses = model([i.to(device) for i in imgs],
                           [{k: v.to(device) for k, v in t.items()} for t in targets])
            loss = sum(losses.values())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); total += loss.item()
        sched.step()
        map50, map5095 = evaluate(model, "val", device)
        history.append(dict(epoch=epoch, loss=total / len(loader), map50=map50, map50_95=map5095))
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(history[-1])
        if map5095 > best:
            best, wait = map5095, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            wait += 1
            if wait >= CFG["patience"]:
                break
