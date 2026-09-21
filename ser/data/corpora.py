import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ser.data import download as dl


@dataclass(frozen=True)
class Utterance:
    path: Path
    speaker: str
    sex: str | None
    label: str


@dataclass(frozen=True)
class Corpus:
    language: str
    fetch: Callable[[Path], None]
    parse: Callable[[Path], list[Utterance]]
    speaker_independent: bool = True


def _wavs(root: Path):
    return sorted(root.rglob("*.wav"))


_EMODB = {"W": "anger", "L": "boredom", "E": "disgust", "A": "fear",
          "F": "happiness", "T": "sadness", "N": "neutral"}
_EMODB_FEMALE = {"08", "09", "13", "14", "16"}


def parse_emodb(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"(\d{2})[ab]\d{2}([WLEAFTN])[a-z]", p.stem)
        if m:
            spk = m.group(1)
            out.append(Utterance(p, spk, "f" if spk in _EMODB_FEMALE else "m", _EMODB[m.group(2)]))
    return out


_RAVDESS = {"01": "neutral", "02": "calm", "03": "happiness", "04": "sadness",
            "05": "anger", "06": "fear", "07": "disgust", "08": "surprise"}


def parse_ravdess(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"03-01-(\d{2})-\d{2}-\d{2}-\d{2}-(\d{2})", p.stem)
        if m and m.group(1) in _RAVDESS:
            actor = m.group(2)
            out.append(Utterance(p, actor, "m" if int(actor) % 2 else "f", _RAVDESS[m.group(1)]))
    return out


_CREMAD = {"ANG": "anger", "DIS": "disgust", "FEA": "fear",
           "HAP": "happiness", "NEU": "neutral", "SAD": "sadness"}


def parse_cremad(root):
    sex = {}
    for demo in root.rglob("VideoDemographics.csv"):
        with open(demo, newline="") as fh:
            sex = {r["ActorID"]: r["Sex"][0].lower() for r in csv.DictReader(fh)}
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"(\d{4})_[A-Z]{3}_([A-Z]{3})_[A-Z]{2}", p.stem)
        if m and m.group(2) in _CREMAD:
            out.append(Utterance(p, m.group(1), sex.get(m.group(1)), _CREMAD[m.group(2)]))
    return out


_MESD = {"Anger": "anger", "Disgust": "disgust", "Fear": "fear",
         "Happiness": "happiness", "Neutral": "neutral", "Sadness": "sadness"}


def parse_mesd(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"([A-Za-z]+)_([FMC])_([AB])_.+", p.stem)
        if m and m.group(1) in _MESD:
            voice = m.group(2)
            out.append(Utterance(p, f"{voice}_{m.group(3)}", {"F": "f", "M": "m"}.get(voice), _MESD[m.group(1)]))
    return out


_EMOUERJ = {"h": "happiness", "a": "anger", "s": "sadness", "n": "neutral"}


def parse_emouerj(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"([mw])(\d{2})([hasn])\d{2}", p.stem)
        if m:
            out.append(Utterance(p, m.group(1) + m.group(2), "f" if m.group(1) == "w" else "m",
                                 _EMOUERJ[m.group(3)]))
    return out


CORPORA = {
    "emodb": Corpus("de", dl.fetch_emodb, parse_emodb),
    "ravdess": Corpus("en", dl.fetch_ravdess, parse_ravdess),
    "cremad": Corpus("en", dl.fetch_cremad, parse_cremad),
    "mesd": Corpus("es", dl.fetch_mesd, parse_mesd, speaker_independent=False),
    "emouerj": Corpus("pt", dl.fetch_emouerj, parse_emouerj),
}
