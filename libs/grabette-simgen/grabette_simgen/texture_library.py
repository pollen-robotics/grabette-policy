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

Runtime (realism.py, cached per process; `load_library` refuses a partial / altered library):
* table: the colour image as a square TILE_PX tile at an exposure drawn per episode (its own
  brightness kept: `table_level`, highlights rolled off, contrast capped, softened;
  `table_tile`); the look repeats it every `size_m` metres;
* room: the equirect HDR (Radiance .hdr) tone-mapped to an LDR equirect (`room_ldr`:
  Reinhard x exposure, sRGB-like gamma) with the exposure solved so its mean grey over the
  band the wrist camera sees (SKY_BAND_DEG, cos-weighted) is a level drawn within the real
  panoramas' range (realism.real_ranges), softened.
"""
import functools
import hashlib
import io
import json
import math
import os
import re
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
PANO_W, PANO_H = 1536, 768       # room LDR equirect size (= the real panoramas', realism_build)
SKY_BAND_DEG = (-60.0, 30.0)     # elevations the wrist camera sees most (exposure statistic)
GAMMA = 2.2
# Table brightness (Task 11b fix round 1): per episode an exposure in TABLE_EXPOSURE scales the
# asset's own mean grey, kept in TABLE_LEVEL, so a dark wood stays darker than a white cloth.
# The real tables (s1-s3 table.png) are 179-204; the range reaches down for dark tables and
# was set so that the rendered wrist frames span the real ones' range widened downwards (report)
TABLE_EXPOSURE = (1.3, 2.4)
TABLE_LEVEL = (100.0, 210.0)
KNEE = 200.0                     # `shoulder`: highlights above this roll off instead of clipping
TILE_BLUR_M = 0.001              # table texture blur (m, physical) and room blur (deg): library
SKY_BLUR_DEG = 0.25              # assets are much sharper than the real wrist images (report)


def library_dir() -> Path:
    return Path(os.environ.get(ENV, DEFAULT_DIR)).expanduser()


def load_manifest(path: Path | None = None) -> dict:
    return json.loads(Path(MANIFEST if path is None else path).read_text())


def item_file(root: Path, item: dict) -> Path:
    """Where an item's image lives in the library: <kind>/<id>.<jpg | hdr> (kind and id
    validated: they make a path)."""
    if item["kind"] not in ("table", "room") or not re.fullmatch(r"[A-Za-z0-9_.-]+", item["id"]) \
            or item["id"].startswith("."):
        raise ValueError(f"manifest item {item.get('kind')!r} / {item.get('id')!r}: bad kind or id")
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


@functools.lru_cache(maxsize=128)
def _file_ok(path: str, size: int, mtime_ns: int, sha256: str) -> bool:
    """sha256 check of a library file, cached per (size, mtime): hashed once per process."""
    return _sha256(Path(path).read_bytes()) == sha256


def load_library(root: str) -> dict:
    """{"dir", "tables": [{id, size_m}], "rooms": [{id}]} of the library in `root`, sorted by
    id. EVERY manifest item must be present with its sha256 (checked once per process and file
    version), else ValueError naming `simgen library fetch`: a partial or altered library would
    silently change which table / room a seed draws."""
    r = Path(root)
    out = {"dir": str(r), "tables": [], "rooms": []}
    bad = []
    for it in sorted(load_manifest()["items"], key=lambda i: (i["kind"], i["id"])):
        f = item_file(r, it)
        st = f.stat() if f.exists() else None
        if st is None or not _file_ok(str(f), st.st_size, st.st_mtime_ns, it.get("member_sha256", it["sha256"])):
            bad.append(f"{it['kind']}/{it['id']}: {'missing' if st is None else 'sha256 mismatch'}")
            continue
        key = "tables" if it["kind"] == "table" else "rooms"
        out[key].append({"id": it["id"], **({"size_m": it["size_m"]} if it["kind"] == "table" else {})})
    if bad:
        raise ValueError(f"texture library {r} is incomplete or altered ({len(bad)} items: {', '.join(bad[:5])}"
                         f"{' ...' if len(bad) > 5 else ''}); run `simgen library fetch` (or set ${ENV})")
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


def table_level(native: float, exposure: float) -> float:
    """Mean grey of a table tile of native mean grey `native` at `exposure`: the asset's own
    brightness scaled, kept in TABLE_LEVEL (dark tables stay dark, light ones light)."""
    return float(np.clip(native * exposure, *TABLE_LEVEL))


def shoulder(x: np.ndarray) -> np.ndarray:
    """Per-pixel gain that rolls the brightest channel off above KNEE towards 255 (no channel
    clips, so the hue is kept): x (..., 3) float >= 0 -> x scaled, max channel < 255."""
    v = np.maximum(x.max(axis=-1, keepdims=True), 1e-6)
    over = np.maximum(v - KNEE, 0.0)
    v2 = np.where(v > KNEE, KNEE + (255.0 - KNEE) * (1.0 - np.exp(-over / (255.0 - KNEE))), v)
    return x * (v2 / v)


def table_tile(root: str, tid: str, exposure: float, std_max: float, size_m: float) -> np.ndarray:
    """(TILE_PX, TILE_PX, 3) uint8 tile at `exposure` (Task 11b fix round 1): a gain to the
    mean grey `table_level` (channel ratios kept; highlights rolled off by `shoulder`, not
    clipped), grey std at most `std_max` (contrast reduced about the mean if above), then a
    TILE_BLUR_M blur (the physical tile is `size_m` wide: the real wrist images are soft)."""
    raw = _tile_raw(root, tid)
    g = grey(raw)
    m, s = float(g.mean()), float(g.std())
    level = table_level(m, exposure)
    k = level / max(m, 1e-6)
    c = min(1.0, std_max / max(s * k, 1e-6))
    t = shoulder(np.maximum((raw.astype(np.float32) * k - level) * c + level, 0.0))
    t = cv2.GaussianBlur(t, (0, 0), TILE_BLUR_M / size_m * TILE_PX)
    return np.clip(t, 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=8)
def _hdr(root: str, rid: str) -> np.ndarray:
    """(PANO_H, PANO_W, 3) float32 linear RGB equirect (azimuth 0 at the image centre,
    top row = up, as Poly Haven's), downsampled to the real panoramas' resolution."""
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
    # soft like the real wrist images (SKY_BLUR_DEG); wraps in azimuth
    s = SKY_BLUR_DEG / 360.0 * PANO_W
    pad = int(4 * s) + 1
    ldr = cv2.GaussianBlur(np.concatenate([ldr[:, -pad:], ldr, ldr[:, :pad]], 1), (0, 0), s)[:, pad:-pad]
    shift = int(round(yaw_deg / 360.0 * PANO_W))
    return np.roll(np.clip(ldr, 0, 255).astype(np.uint8), shift, axis=1)
