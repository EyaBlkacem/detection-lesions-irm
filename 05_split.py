"""B. Decoupage train/val/test PAR PATIENT (9 patients : 5 / 2 / 2)."""
import itertools, shutil
import pandas as pd
from config import BASE, DATASET

df = pd.read_csv(BASE / "annotations.csv")
df = df[df.phase != 0]   # W0 (avant contraste) : livree dans la base mais exclue de l'apprentissage
stats = df.groupby("patient").agg(n=("image", "size"), pos=("n_boites", lambda s: (s > 0).sum()))
total, rate = stats.n.sum(), stats.pos.sum() / stats.n.sum()

# on cherche la repartition la plus proche de 70/15/15 avec une part de positifs comparable
best = None
for test in itertools.combinations(stats.index, 2):
    rest = [p for p in stats.index if p not in test]
    for val in itertools.combinations(rest, 2):
        train = [p for p in rest if p not in val]
        score = 0
        for group, target in ((train, .70), (val, .15), (test, .15)):
            g = stats.loc[list(group)]
            score += abs(g.n.sum() / total - target) + abs(g.pos.sum() / g.n.sum() - rate)
        if best is None or score < best[0]:
            best = (score, {"train": train, "val": list(val), "test": list(test)})
split = {p: name for name, ps in best[1].items() for p in ps}

if DATASET.exists():
    shutil.rmtree(DATASET)
df["split"] = df.patient.map(split)
for r in df.itertuples():
    for kind, fname in (("images", r.image), ("labels", r.label)):
        d = DATASET / kind / r.split; d.mkdir(parents=True, exist_ok=True)
        shutil.copy(BASE / kind / fname, d / fname)
(DATASET / "data.yaml").write_text(
    f"path: {DATASET.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
    "names:\n  0: lesion\n")
df.to_csv(DATASET / "split.csv", index=False)
print("Patients:", best[1])
print(df.groupby("split").agg(images=("image", "size"), avec_lesion=("n_boites", lambda s: (s > 0).sum()),
                              boites=("n_boites", "sum")))
