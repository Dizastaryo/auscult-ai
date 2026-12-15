"""Datasets and pretrained weights: python -m cardio.download --root data --set children|adults|physionet2016|foundation"""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

CIRCOR_ZIP = "https://physionet-open.s3.amazonaws.com/circor-heart-sound/circor-heart-sound-1.0.3.zip"
HFREF = "https://zenodo.org/records/16934966/files"
HFREF_FILES = {"HFrEF_5_folds": "a84763772612104afb2c2b4bcabcedd8", "HFrEF_community_scenario_test_set": "184483385b61e55a0dc3608f63acece1"}     # md5
# M2D (Niizumi et al.), self-supervised on AudioSet: no heart sounds inside, so nothing of our test people leaks in. Research licence.
M2D_ZIP = "https://github.com/nttcslab/m2d/releases/download/v0.1.0/m2d_vit_base-80x608p16x16-220930-mr7_enconly.zip"
ZCH_ZIP = "https://github.com/WeiJieOvO/ZCHSound-Dataset/raw/main/ZCHSound.zip"
ZCH_SHA256 = "112432cb10c5ab768cabf217f0a090a20bd0102b093d8b42dbdabc19e39b58b7"    # Git LFS object id
# PhysioNet/CinC 2016: recordings and their hand-corrected heart cycle annotations (Liu et al., Physiol Meas 2016): the external test of
# the segmentation (other stethoscopes, mostly adults)
PHYSIONET_2016 = "https://physionet-open.s3.amazonaws.com/challenge-2016/1.0.0"
# The heart-sound foundation model (cardio.foundation):
#   M2D with its predictor and target network, where further pre-training starts (the authors' recommendation for further pre-training)
M2D_FULL_ZIP = "https://github.com/nttcslab/m2d/releases/download/v0.1.0/m2d_vit_base-80x608p16x16-221006-mr7.zip"
#   BMD-HS: adult valve disease, Dhaka (CC BY-NC-ND 4.0), the commit we analysed
BMDHS_ZIP = "https://github.com/sani002/BMD-HS-Dataset/archive/4745751855d15ff5fc9aaed29c32ad3ec7a5d409.zip"
#   background noise: ESC-50 environmental sounds (CC BY-NC 3.0) and FSDD spoken digits (CC BY-SA 4.0), fixed versions
ESC50_ZIP = "https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip"
FSDD_ZIP = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip"


def fetch(url: str, dst: Path, retries: int = 4) -> Path:
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                expected = r.headers.get("Content-Length")
            if expected and part.stat().st_size != int(expected):
                raise OSError(f"truncated download: {url}")
            part.replace(dst)
            return dst
        except OSError:
            if attempt == retries - 1:
                raise
    return dst


def safe_extract(archive: Path, dst: Path) -> None:
    base = dst.resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (base / name).resolve().is_relative_to(base):
                raise RuntimeError(f"unsafe path in archive: {name}")
        z.extractall(base)


def _archive(url: str, root: Path, name: str, digest: str | None = None) -> None:
    done = root / name / ".complete"
    if done.exists():
        return
    z = fetch(url, root / f"{name}.zip")
    if digest and hashlib.new("md5" if len(digest) == 32 else "sha256", z.read_bytes()).hexdigest() != digest:
        z.unlink()
        raise RuntimeError(f"{name}: the file changed on the server, the experiment would not be reproducible")
    safe_extract(z, root / name)
    done.touch()
    z.unlink()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--set", choices=("children", "adults", "physionet2016", "foundation", "noise"), required=True)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    _archive(M2D_ZIP, a.root, "m2d")
    if a.set == "children":
        _archive(CIRCOR_ZIP, a.root, "circor")
        _archive(ZCH_ZIP, a.root, "zchsound", ZCH_SHA256)
    elif a.set == "foundation":
        _archive(M2D_FULL_ZIP, a.root, "m2d_full")
        _archive(BMDHS_ZIP, a.root, "bmdhs")
        _archive(ESC50_ZIP, a.root, "esc50")
        _archive(FSDD_ZIP, a.root, "fsdd")
    elif a.set == "noise":
        _archive(ESC50_ZIP, a.root, "esc50")
        _archive(FSDD_ZIP, a.root, "fsdd")
    elif a.set == "physionet2016":
        _archive(f"{PHYSIONET_2016}/training.zip", a.root, "physionet2016")
        for part in "abcdef":                      # the experts' signal quality labels are not in the archive
            fetch(f"{PHYSIONET_2016}/training-{part}/REFERENCE-SQI.csv", a.root / "physionet2016" / f"training-{part}" / "REFERENCE-SQI.csv")
        _archive(f"{PHYSIONET_2016}/annotations.zip", a.root, "physionet2016_annotations")
    else:
        for name, md5 in HFREF_FILES.items():
            _archive(f"{HFREF}/{name}.zip?download=1", a.root, name, md5)


if __name__ == "__main__":
    main()
