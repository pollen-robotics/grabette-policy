"""Tests for clean_dataset.copy_dataset: the no-reject copy must stay writable.

The HF cache stores dataset snapshots read-only. When clean_dataset rejects no
episode it copies the snapshot as-is; downstream pipeline steps (for example
normalize_raw's camera rename) then rewrite metadata and data files in the
copy, which failed with PermissionError while the copied modes stayed 0444/0555.

Run from policies/DiffusionPolicy:
    uv run pytest tests/test_clean_dataset.py
"""
import json
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clean_dataset import copy_dataset  # noqa: E402


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    """Set every directory/file under `root` to the given modes (bottom-up)."""
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(dir_mode if path.is_dir() else file_mode)
    root.chmod(dir_mode)


def _readonly_snapshot(root: Path) -> None:
    """Create a minimal dataset tree with HF-cache read-only permissions."""
    (root / "meta" / "episodes").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "observation.images.right_cam0" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({
        "features": {"observation.images.right_cam0": {"dtype": "video"}},
    }))
    (root / "meta" / "stats.json").write_text(json.dumps({
        "observation.images.right_cam0": {"mean": [0.5]},
    }))
    (root / "meta" / "episodes" / "file-000.parquet").write_bytes(b"episodes")
    (root / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"data")
    (root / "videos" / "observation.images.right_cam0" / "chunk-000" / "file-000.mp4").write_bytes(b"video")
    _chmod_tree(root, 0o555, 0o444)


def test_copy_dataset_output_allows_rewrites(tmp_path):
    """The no-reject copy must be rewritable, like the rename step requires."""
    src = tmp_path / "hf_snapshot"
    dst = tmp_path / "cleaned"
    _readonly_snapshot(src)
    try:
        copy_dataset(src, dst, overwrite=False)

        # Content is dereferenced/copied verbatim.
        assert json.loads((dst / "meta" / "info.json").read_text())["features"]
        assert (dst / "data" / "chunk-000" / "file-000.parquet").read_bytes() == b"data"

        # The operations normalize_raw.rename_video_feature performs on the copy:
        # rewrite metadata JSON, rewrite parquet files, rename the video dir.
        (dst / "meta" / "info.json").write_text(json.dumps({"features": {}}))
        (dst / "meta" / "stats.json").write_text(json.dumps({}))
        (dst / "meta" / "episodes" / "file-000.parquet").write_bytes(b"episodes-renamed")
        (dst / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"data-renamed")
        old_dir = dst / "videos" / "observation.images.right_cam0"
        new_dir = dst / "videos" / "observation.images.cam0"
        old_dir.rename(new_dir)
        assert (new_dir / "chunk-000" / "file-000.mp4").is_file()
    finally:
        if src.exists():
            _chmod_tree(src, 0o755, 0o644)
        if dst.exists():
            _chmod_tree(dst, 0o755, 0o644)


def test_copy_dataset_keeps_read_only_source_untouched(tmp_path):
    """Making the copy writable must not alter the read-only source snapshot."""
    src = tmp_path / "hf_snapshot"
    dst = tmp_path / "cleaned"
    _readonly_snapshot(src)
    info = src / "meta" / "info.json"
    try:
        copy_dataset(src, dst, overwrite=False)
        assert stat.S_IMODE(info.stat().st_mode) == 0o444
        assert stat.S_IMODE((src / "meta").stat().st_mode) == 0o555
        assert stat.S_IMODE((dst / "meta" / "info.json").stat().st_mode) & stat.S_IWUSR
    finally:
        _chmod_tree(src, 0o755, 0o644)
        if dst.exists():
            _chmod_tree(dst, 0o755, 0o644)
