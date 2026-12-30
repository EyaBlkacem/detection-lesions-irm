"""A.4 Construit la base a partir de l'export CVAT (Ultralytics YOLO Detection, phase W2).
Les boites de W2 sont recopiees sur les autres phases de la meme coupe (a verifier).
Usage : python 03_construire_base.py export_yolo.zip export_cvat_natif.zip
"""
import shutil, sys, tempfile, zipfile
from pathlib import Path
import pandas as pd
from config import RAW, BASE, REF_PHASE, parse

yolo_zip, native_zip = sys.argv[1], sys.argv[2]
tmp = Path(tempfile.mkdtemp())
zipfile.ZipFile(yolo_zip).extractall(tmp)
ref = {}
for t in tmp.rglob("*.txt"):
    if t.stem.startswith("ACR5_"):
        p, w, s = parse(t.stem)
        ref[(p, s)] = t.read_text().strip()
if not ref:
    sys.exit("Aucun label ACR5_*.txt dans le zip : verifiez le format d'export.")

for d in ("images", "labels", "cvat_annotations", "overlays"):
    (BASE / d).mkdir(parents=True, exist_ok=True)
shutil.copy(native_zip, BASE / "cvat_annotations")
shutil.copy(yolo_zip, BASE / "cvat_annotations")

old = BASE / "annotations.csv"
rows = []
for f in sorted(RAW.glob("*.jpg")):
    p, w, s = parse(f.stem)
    # CVAT n'ecrit pas de .txt pour une image sans boite : on cree un fichier vide
    label = ref.get((p, s), "")
    origine = "manuelle" if w == REF_PHASE else "propagee_W2"
    fix = RAW.parent / "corrections" / f"{f.stem}.txt"   # correction d'une image precise
    if fix.exists():
        label, origine = fix.read_text().strip(), "corrigee"
    shutil.copy(f, BASE / "images" / f.name)
    (BASE / "labels" / f"{f.stem}.txt").write_text(label + "\n" if label else "")
    rows.append(dict(image=f.name, label=f"{f.stem}.txt", patient=p, phase=w, coupe=s,
                     n_boites=len(label.splitlines()),
                     origine=origine,
                     verifie="", commentaire=""))
pd.DataFrame(rows).to_csv(old, index=False)
(BASE / "data.yaml").write_text("path: .\ntrain: images\nval: images\nnames:\n  0: lesion\n")
pos = sum(r["n_boites"] > 0 for r in rows)
print(f"{len(rows)} images | {pos} avec lesion | {len(rows) - pos} sans boite")
