"""Chemins et noms communs a tous les scripts."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "ACR5"                 # vos 2041 images originales
BASE = ROOT / "Groupe_XX_ACR5"      # base annotee (livrable) : mettez votre numero de groupe
DATASET = ROOT / "dataset"          # train / val / test
NAME = re.compile(r"ACR5_(\d+)_W(\d+)_(\d+)")   # patient, phase W, coupe
REF_PHASE = 2                       # phase annotee a la main dans CVAT

def parse(stem):
    return tuple(int(x) for x in NAME.fullmatch(stem).groups())
