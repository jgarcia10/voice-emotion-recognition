import sys
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from ser.config import DATA_DIR

_UA = {"User-Agent": "ser-course-project/0.1"}


def _download(url: str, dest: Path, headers=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60, headers={**_UA, **(headers or {})}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))


def _get_with_backoff(url: str, headers=None, retries=5):
    """GET with exponential backoff on 429/5xx, for polite sequential API calls."""
    for attempt in range(retries):
        r = requests.get(url, timeout=60, headers={**_UA, **(headers or {})})
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"unreachable: {url}")


def _download_with_backoff(url: str, dest: Path, headers=None, retries=5):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        with requests.get(url, stream=True, timeout=60, headers={**_UA, **(headers or {})}) as r:
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == retries - 1:
                    r.raise_for_status()
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    bar.update(len(chunk))
            return


def _fetch_zip(url: str, root: Path):
    archive = root / "_archive.zip"
    _download(url, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    archive.unlink()


def fetch_emodb(root: Path):
    _fetch_zip("http://emodb.bilderbar.info/download/download.zip", root)


def fetch_ravdess(root: Path):
    _fetch_zip("https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content", root)


def fetch_emouerj(root: Path):
    _fetch_zip("https://zenodo.org/api/records/5427549/files/emoUERJ.zip/content", root)


def fetch_cremad(root: Path):
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="MahiA/CREMA-D", repo_type="dataset",
                      allow_patterns=["*.wav"], local_dir=root)
    _download("https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/VideoDemographics.csv",
              root / "VideoDemographics.csv")


def fetch_mesd(root: Path):
    api = "https://data.mendeley.com/public-api/datasets/cy34mh68j9"
    meta = _get_with_backoff(api, headers={
        "Accept": "application/vnd.mendeley-public-dataset.1+json"}).json()
    wavs = [f for f in meta["files"] if f["filename"].lower().endswith(".wav")]
    for f in tqdm(wavs, desc="mesd files"):
        dest = root / f["filename"]
        if dest.exists():
            continue
        _download_with_backoff(f["content_details"]["download_url"], dest)
        time.sleep(0.2)  # be polite to the Mendeley API: sequential, throttled


if __name__ == "__main__":
    from ser.data.corpora import CORPORA

    for name in sys.argv[1:] or list(CORPORA):
        root = DATA_DIR / "raw" / name
        if root.exists() and any(root.rglob("*.wav")):
            print(f"{name}: already present")
            continue
        root.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading")
        CORPORA[name].fetch(root)
