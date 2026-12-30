"""A.5 Controle qualite automatique + superpositions."""
import cv2
import pandas as pd
from config import BASE

errors, warnings = [], []
imgs = {f.stem: f for f in (BASE / "images").glob("*.jpg")}
labs = {f.stem: f for f in (BASE / "labels").glob("*.txt")}
errors += [f"{s}: label manquant" for s in imgs.keys() - labs.keys()]
errors += [f"{s}: image manquante" for s in labs.keys() - imgs.keys()]

for stem in sorted(imgs.keys() & labs.keys()):
    img = cv2.imread(str(imgs[stem]))
    if img is None:
        errors.append(f"{stem}: image illisible"); continue
    H, W = img.shape[:2]
    seen = set()
    for n, line in enumerate(labs[stem].read_text().split("\n"), 1):
        if not line.strip():
            continue
        try:
            c, x, y, w, h = line.split()
            x, y, w, h = map(float, (x, y, w, h))
        except ValueError:
            errors.append(f"{stem} l.{n}: format invalide"); continue
        if c != "0": errors.append(f"{stem} l.{n}: classe {c}")
        if not (w > 0 and h > 0): errors.append(f"{stem} l.{n}: taille nulle ou negative")
        e = 1e-5
        if min(x - w / 2, y - h / 2) < -e or max(x + w / 2, y + h / 2) > 1 + e:
            errors.append(f"{stem} l.{n}: boite hors image")
        if line in seen: errors.append(f"{stem} l.{n}: boite en double")
        seen.add(line)
        if w * W < 4 or h * H < 4: warnings.append(f"{stem} l.{n}: boite tres petite")
        if w * h > 0.3: warnings.append(f"{stem} l.{n}: boite tres grande")
        cv2.rectangle(img, (int((x - w / 2) * W), int((y - h / 2) * H)),
                      (int((x + w / 2) * W), int((y + h / 2) * H)), (0, 255, 0), 1)
    cv2.imwrite(str(BASE / "overlays" / f"{stem}.jpg"), img)

report = [f"Images: {len(imgs)}", f"Labels: {len(labs)}",
          f"Images sans boite: {sum(not f.read_text().strip() for f in labs.values())}",
          f"ERREURS: {len(errors)}", *errors, f"AVERTISSEMENTS: {len(warnings)}", *warnings]
(BASE / "rapport_validation.txt").write_text("\n".join(report))
print("\n".join(report[:4]), f"\nAvertissements: {len(warnings)} (voir rapport_validation.txt)")

# Planches de verification : les 8 phases de chaque coupe annotee, a controler a l'oeil
df = pd.read_csv(BASE / "annotations.csv")
out = BASE / "planches"; out.mkdir(exist_ok=True)
for (p, s), g in df.groupby(["patient", "coupe"]):
    if g.n_boites.max() == 0:
        continue
    tiles = []
    for _, r in g.sort_values("phase").iterrows():
        t = cv2.imread(str(BASE / "overlays" / r.image))
        t = cv2.resize(t, (340, 466))
        cv2.putText(t, f"W{r.phase}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(t)
    cv2.imwrite(str(out / f"P{p}_coupe{s:02d}.jpg"), cv2.hconcat(tiles))
