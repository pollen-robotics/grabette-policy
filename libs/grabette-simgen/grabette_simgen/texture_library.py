"""CC0 library of table surfaces and indoor rooms for the from_demos look (Task 11b).

The library lives OUTSIDE git (`library_dir`: $SIMGEN_TEXTURE_LIBRARY, else
~/grabette-work/simgen_texture_library); git holds only MANIFEST (assets/texture_library.json):
per item its source (Poly Haven / ambientCG), asset id, licence (CC0), page, download URL,
resolution, sha256 of the download (and of the extracted image for an ambientCG zip), and for
a table surface its physical tile size `size_m` (Poly Haven: the asset's own dimensions;
ambientCG: set by hand). `simgen library fetch` downloads it (`fetch`: idempotent,
hash-checked). Downloads are untrusted data: only image files are written (an ambientCG zip
is read in memory, its one colour image extracted), each decoded once by OpenCV to check it
is an image; nothing from them is ever executed.

Runtime (realism.py, cached per process):
* table: the colour image as a square TILE_PX tile, scaled to a target mean grey and its
  contrast capped (`table_tile`); the look repeats it every `size_m` metres;
* room: the equirect HDR (2k, Radiance .hdr) tone-mapped to an LDR equirect (`room_ldr`:
  Reinhard x exposure, sRGB-like gamma) with the exposure solved so its mean grey over the
  band the wrist camera sees (SKY_BAND_DEG, cos-weighted) is a target level.
The targets are drawn per episode within the range of the real asset sets (realism.py), so
the library looks keep the real wrist images' brightness.
"""
import functools
import hashlib
import io
import json
import math
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

MANIFEST = Path(__file__).parent / "assets" / "texture_library.json"
ENV = "SIMGEN_TEXTURE_LIBRARY"
DEFAULT_DIR = "~/grabette-work/simgen_texture_library"
USER_AGENT = "simgen-texture-library/0.1"
TILE_PX = 1024                   # table tiles: square, this many pixels
PANO_W, PANO_H = 2048, 1024      # room LDR equirect size (= the 2k downloads)
SKY_BAND_DEG = (-60.0, 30.0)     # elevations the wrist camera sees most (exposure statistic)
GAMMA = 2.2


def library_dir() -> Path:
    return Path(os.environ.get(ENV, DEFAULT_DIR)).expanduser()


def load_manifest(path: Path | None = None) -> dict:
    return json.loads(Path(MANIFEST if path is None else path).read_text())


def item_file(root: Path, item: dict) -> Path:
    """Where an item's image lives in the library: <kind>/<id>.<jpg | hdr>."""
    ext = ".hdr" if item["kind"] == "room" else ".jpg"
    return Path(root) / item["kind"] / f"{item['id']}{ext}"


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _decodes(b: bytes, hdr: bool) -> bool:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR if hdr else cv2.IMREAD_COLOR)
    return img is not None and img.ndim == 3 and min(img.shape[:2]) >= 64


def fetch(root: Path, manifest: dict, download=_download, log=print) -> dict:
    """Download every manifest item into `root` (see module doc). Idempotent: an item whose
    image is present with the expected sha256 is skipped. A download whose sha256 differs
    from the manifest's is rejected (nothing written, ValueError at the end listing them).
    `download(url) -> bytes` is injectable (tests). Returns counts."""
    root = Path(root)
    n = {"present": 0, "fetched": 0, "rejected": 0}
    bad = []
    for it in manifest["items"]:
        dst = item_file(root, it)
        want = it.get("member_sha256", it["sha256"])           # sha256 of the stored image
        if dst.exists() and _sha256(dst.read_bytes()) == want:
            n["present"] += 1
            continue
        b = download(it["url"])
        if _sha256(b) != it["sha256"]:
            bad.append(f"{it['id']}: sha256 {_sha256(b)[:12]} != manifest {it['sha256'][:12]}")
            n["rejected"] += 1
            continue
        if "member" in it:                                     # ambientCG zip: the colour image only
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                b = z.read(it["member"])
            if "member_sha256" in it and _sha256(b) != it["member_sha256"]:
                bad.append(f"{it['id']}: image sha256 differs from the manifest")
                n["rejected"] += 1
                continue
        if not _decodes(b, it["kind"] == "room"):
            bad.append(f"{it['id']}: not a decodable image")
            n["rejected"] += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(b)
        tmp.replace(dst)
        n["fetched"] += 1
        log(f"  {it['kind']} {it['id']} ({len(b) // 1000} kB)")
    if bad:
        raise ValueError("rejected downloads:\n  " + "\n  ".join(bad))
    return n


@functools.lru_cache(maxsize=2)
def load_library(root: str) -> dict:
    """{"dir", "tables": [{id, size_m}], "rooms": [{id}]}: the manifest items present in
    `root` (sorted by id; ValueError if a kind has none)."""
    r = Path(root)
    items = load_manifest()["items"]
    out = {"dir": str(r), "tables": [], "rooms": []}
    for it in sorted(items, key=lambda i: (i["kind"], i["id"])):
        if item_file(r, it).exists():
            key = "tables" if it["kind"] == "table" else "rooms"
            out[key].append({"id": it["id"], **({"size_m": it["size_m"]} if it["kind"] == "table" else {})})
    if not out["tables"] or not out["rooms"]:
        raise ValueError(f"texture library {r}: no tables or no rooms; run `simgen library fetch`")
    return out


# --- images -----------------------------------------------------------------------------------

def grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


@functools.lru_cache(maxsize=32)
def _tile_raw(root: str, tid: str) -> np.ndarray:
    img = cv2.imread(str(Path(root) / "table" / f"{tid}.jpg"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{root}/table/{tid}.jpg")
    return cv2.cvtColor(cv2.resize(img, (TILE_PX, TILE_PX), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def table_tile(root: str, tid: str, level: float, std_max: float) -> np.ndarray:
    """(TILE_PX, TILE_PX, 3) uint8 tile with mean grey `level` (a gain: keeps the colour's
    channel ratios, an offset would wash a dark wood out to pink) and grey std at most
    `std_max` (contrast reduced about the mean if above)."""
    g = grey(_tile_raw(root, tid))
    m, s = float(g.mean()), float(g.std())
    k = level / max(m, 1e-6)
    t = _tile_raw(root, tid).astype(np.float32) * k
    c = min(1.0, std_max / max(s * k, 1e-6))
    return np.clip((t - level) * c + level, 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=24)
def _hdr(root: str, rid: str) -> np.ndarray:
    """(PANO_H, PANO_W, 3) float32 linear RGB equirect (azimuth 0 at the image centre,
    top row = up, as Poly Haven's)."""
    img = cv2.imread(str(Path(root) / "room" / f"{rid}.hdr"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{root}/room/{rid}.hdr")
    img = cv2.resize(img, (PANO_W, PANO_H), interpolation=cv2.INTER_AREA)
    return np.maximum(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 0).astype(np.float32)


def band_weights(h: int, w: int) -> np.ndarray:
    """(h, w) cos-elevation weights inside SKY_BAND_DEG (0 outside), normalized to sum 1."""
    el = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    wr = np.where((el >= SKY_BAND_DEG[0]) & (el <= SKY_BAND_DEG[1]), np.cos(np.radians(el)), 0.0)
    W = np.repeat(wr[:, None], w, 1)
    return W / W.sum()


def tonemap(hdr: np.ndarray, exposure: float) -> np.ndarray:
    """Reinhard x exposure, then the display gamma: float in [0, 255]."""
    x = hdr * exposure
    return 255.0 * (x / (1.0 + x)) ** (1.0 / GAMMA)


@functools.lru_cache(maxsize=64)
def _exposure(root: str, rid: str, level: float) -> float:
    """Exposure giving the LDR equirect mean grey `level` in the band (bisection in log)."""
    small = cv2.resize(_hdr(root, rid), (256, 128), interpolation=cv2.INTER_AREA)
    W = band_weights(128, 256)
    lum = small @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = -12.0, 12.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if float((tonemap(lum, math.exp(mid)) * W).sum()) < level:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def room_ldr(root: str, rid: str, level: float, yaw_deg: float) -> np.ndarray:
    """(PANO_H, PANO_W, 3) uint8 LDR equirect in realism.py's convention (azimuth 0 = +x at
    column 0 + half a turn, i.e. the image centre is azimuth 0 as in Poly Haven) rotated by
    `yaw_deg` about the vertical, its band mean grey = `level`."""
    ldr = tonemap(_hdr(root, rid), _exposure(root, rid, round(float(level), 2)))
    shift = int(round(yaw_deg / 360.0 * PANO_W))
    return np.roll(np.clip(ldr, 0, 255).astype(np.uint8), shift, axis=1)
