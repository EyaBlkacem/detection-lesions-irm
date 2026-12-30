"""F. Application Streamlit : streamlit run app.py"""
import importlib
from pathlib import Path
import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parent
MODELS = {"YOLO ameliore": ROOT / "runs/yolo_ameliore/weights/best.pt",
          "YOLO (baseline)": ROOT / "runs/yolo_base/weights/best.pt",
          "Faster R-CNN": ROOT / "runs/frcnn/best.pt"}

@st.cache_resource
def load(name):
    if name == "Faster R-CNN":
        m = importlib.import_module("07_train_frcnn").build(pretrained=False)
        m.load_state_dict(torch.load(MODELS[name], map_location="cpu"))
        return m.eval()
    from ultralytics import YOLO
    return YOLO(str(MODELS[name]))

def predict(name, img, conf):
    model = load(name)
    if name == "Faster R-CNN":
        model.roi_heads.score_thresh = conf
        with torch.no_grad():
            p = model([F.to_tensor(img)])[0]
        return p["boxes"].tolist(), p["scores"].tolist()
    b = model.predict(img, imgsz=640, conf=conf, iou=0.6, verbose=False)[0].boxes
    return b.xyxy.tolist(), b.conf.tolist()

st.title("Détection de lésions mammaires sur IRM")
st.warning("Prototype académique : ne remplace pas un diagnostic médical.")
available = [n for n, p in MODELS.items() if p.exists()]
if not available:
    st.error("Aucun modèle entraîné trouvé dans le dossier runs/."); st.stop()
name = st.sidebar.selectbox("Modèle", available)
conf = st.sidebar.slider("Seuil de confiance", 0.05, 0.95, 0.25, 0.05)
file = st.file_uploader("Charger une IRM", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    boxes, scores = predict(name, img, conf)
    result = img.copy(); d = ImageDraw.Draw(result)
    for box, s in zip(boxes, scores):
        d.rectangle(box, outline=(255, 0, 0), width=2)
        d.text((box[0], max(box[1] - 11, 0)), f"lesion {s:.2f}", fill=(255, 255, 0))
    a, b = st.columns(2)
    a.image(img, caption="Image originale", use_container_width=True)
    b.image(result, caption="Détections", use_container_width=True)
    if boxes:
        st.table([{"n°": i + 1, "confiance": round(s, 3), "boîte (x1,y1,x2,y2)": str([round(v) for v in bx])}
                  for i, (bx, s) in enumerate(zip(boxes, scores))])
    else:
        st.info("Aucune lésion détectée à ce seuil (cela ne prouve pas l'absence de lésion).")
