"""Cree un zip avec la seule phase W2 (environ 255 coupes) a importer dans CVAT."""
import zipfile
from config import RAW, ROOT, REF_PHASE, parse

files = sorted((f for f in RAW.glob("*.jpg") if parse(f.stem)[1] == REF_PHASE),
               key=lambda f: (parse(f.stem)[0], parse(f.stem)[2]))
with zipfile.ZipFile(ROOT / "cvat_W2.zip", "w") as z:
    for f in files:
        z.write(f, f.name)
print(len(files), "images -> cvat_W2.zip")
