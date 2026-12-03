"""Dataset download: python -m cardio.download --root data [--external]"""
import argparse
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S3 = "https://physionet-open.s3.amazonaws.com"
CIRCOR_ZIP = f"{S3}/circor-heart-sound/circor-heart-sound-1.0.3.zip"
P2016_PREFIX = "challenge-2016/1.0.0"
# Pinned commit: the repository can change, the experiment must not.
BMD_COMMIT = "4745751855d15ff5fc9aaed29c32ad3ec7a5d409"
BMD_ZIP = f"https://codeload.github.com/sani002/BMD-HS-Dataset/zip/{BMD_COMMIT}"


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


def _archive(url: str, root: Path, name: str) -> None:
    done = root / name / ".complete"
    if done.exists():
        return
    z = fetch(url, root / f"{name}.zip")
    safe_extract(z, root / name)
    done.touch()
    z.unlink()


def s3_keys(prefix: str) -> list[str]:
    keys, token = [], ""
    while True:
        url = f"{S3}/?list-type=2&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            return keys
        token = m.group(1)


def physionet2016(root: Path) -> None:
    base = root / "physionet2016"
    if (base / ".complete").exists():
        return
    keys = [k for sub in "abcdef" for k in s3_keys(f"{P2016_PREFIX}/training-{sub}/") if k.endswith((".wav", "REFERENCE.csv"))]
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda k: fetch(f"{S3}/{k}", base / k[len(P2016_PREFIX) + 1:]), keys))
    (base / ".complete").touch()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--external", action="store_true", help="also fetch the external test sets")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    _archive(CIRCOR_ZIP, a.root, "circor")
    if a.external:
        physionet2016(a.root)
        _archive(BMD_ZIP, a.root, "bmdhs")


if __name__ == "__main__":
    main()
