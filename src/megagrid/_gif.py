"""GIF timing and publication. The format measures time in centiseconds."""

from __future__ import annotations

import stat
import tempfile
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path

from PIL import Image


def validate(count: int, fps: int) -> None:
    """Check the request before spending time on the simulation."""
    if isinstance(fps, bool) or not isinstance(fps, Integral) or not 1 <= fps <= 100:
        raise ValueError("GIF frame rate must be an integer from 1 to 100 fps")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError("GIF needs at least one frame")


def delays(count: int, fps: int) -> list[int]:
    """Return Pillow delays in ms, rounding frame boundaries to the nearest tick."""
    validate(count, fps)
    rate = int(fps)
    result = []
    previous = 0
    for i in range(1, count + 1):
        end = (100 * i + rate // 2) // rate
        result.append(10 * (end - previous))
        previous = end
    return result


def _state(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular GIF output file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode


def save(path: str | Path, frames: Sequence[Image.Image], fps: int) -> Path:
    """Encode next to the destination so a failed save leaves previous data intact."""
    timing = delays(len(frames), fps)
    target = Path(path)
    initial = _state(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".megagrid-") as directory:
        pending = Path(directory) / "preview.gif"
        frames[0].save(
            pending,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=timing,
            loop=0,
            optimize=True,
        )
        if not pending.stat().st_size:
            raise OSError("The GIF encoder returned an empty file")
        if initial is not None:
            pending.chmod(initial[-1] & 0o777)
        if _state(target) != initial:
            raise OSError(f"Output changed while encoding: {target}")
        pending.replace(target)
    return target
