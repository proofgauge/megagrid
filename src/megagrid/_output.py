"""Publish a finished PNG without truncating the previous image."""

from __future__ import annotations

import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def check_output(path: str | Path, suffix: str) -> tuple[int, ...] | None:
    """Validate the final name and remember the previous file, if any."""
    target = Path(path)
    if target.suffix.lower() != suffix:
        raise ValueError(f"Choose an output filename ending in {suffix}: {target}")
    try:
        info = target.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError(f"Choose a regular file without links: {target}")
    if not info.st_mode & 0o222:
        raise PermissionError(f"Output file is read-only: {target}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode


class PngOutput:
    """Check before rendering, then encode and verify beside the destination."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._previous = check_output(self.path, ".png")

    def save(self, image: Image.Image, *, optimize: bool = False) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".megagrid-", dir=self.path.parent) as directory:
            pending = Path(directory) / "preview.png"
            image.save(pending, format="PNG", optimize=optimize)
            try:
                with Image.open(pending) as encoded:
                    if encoded.format != "PNG" or encoded.size != image.size:
                        raise OSError("Unexpected PNG format or dimensions")
                    encoded.verify()
            except SyntaxError as exc:
                raise OSError("Invalid PNG data") from exc
            if self._previous is not None:
                pending.chmod(self._previous[-1] & 0o777)
            if check_output(self.path, ".png") != self._previous:
                raise OSError(f"Output changed while rendering: {self.path}")
            pending.replace(self.path)
        return self.path
