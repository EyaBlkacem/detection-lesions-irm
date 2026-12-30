"""A.1 Exploration : structure, dimensions, patients, exemples."""
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from config import RAW, ROOT, parse

rows = []
for f in sorted(RAW.glob("*.jpg")):
    p, w, s = parse(f.stem)
    im = Image.open(f)
    rows.append(dict(image=f.name, patient=p, phase=w, coupe=s, largeur=im.width,
                     hauteur=im.height, mode=im.mode, intensite=np.array(im).mean()))
df = pd.DataFrame(rows)
out = ROOT / "exploration"; out.mkdir(exist_ok=True)
df.to_csv(out / "inventaire.csv", index=False)
print("Images:", len(df), "| Patients:", df.patient.nunique(), "| Phases:", sorted(df.phase.unique()))
print("Dimensions:", Counter(zip(df.largeur, df.hauteur)), "| Modes:", Counter(df["mode"]))
print(df.groupby("patient").agg(images=("image", "size"), coupes=("coupe", "max")))

df.groupby("patient").size().plot.bar(title="Images par patient"); plt.tight_layout()
plt.savefig(out / "images_par_patient.png"); plt.close()

patients = sorted(df.patient.unique())
fig, ax = plt.subplots(len(patients), 8, figsize=(16, 2.8 * len(patients)))
for i, p in enumerate(patients):
    mid = df[df.patient == p].coupe.max() // 2
    for w in range(8):
        f = RAW / f"ACR5_{p}_W{w}_{mid}.jpg"
        if f.exists():
            ax[i, w].imshow(Image.open(f), cmap="gray")
        ax[i, w].set_title(f"P{p} W{w} coupe {mid}"); ax[i, w].axis("off")
plt.tight_layout(); plt.savefig(out / "exemples_phases.png", dpi=80)
