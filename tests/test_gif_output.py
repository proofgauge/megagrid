from pathlib import Path

import pytest
from PIL import Image, ImageSequence

from megagrid import _gif, renderer


def frames(n):
    return [Image.new("RGB", (12, 8), (i % 251, 119, 0)) for i in range(n)]


def test_rounding_every_frame_boundary():
    for fps in range(1, 101):
        elapsed = 0
        for i, ms in enumerate(_gif.delays(601, fps), 1):
            assert ms >= 10 and ms % 10 == 0
            elapsed += ms
            assert 2 * abs(elapsed * fps - i * 1000) <= 10 * fps


@pytest.mark.parametrize("fps", [0, -1, 101, True, 2.5, float("nan")])
def test_invalid_rate_creates_no_output(tmp_path, fps):
    with pytest.raises(ValueError, match="fps"):
        renderer.render_demo_gif(tmp_path / "bad.gif", fps=fps)
    assert list(tmp_path.iterdir()) == []


def test_empty_sequence(tmp_path):
    with pytest.raises(ValueError, match="frame"):
        _gif.save(tmp_path / "empty.gif", [], 30)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("count", "rate", "total"), [(24, 24, 1000), (3, 8, 380), (44, 30, 1470), (1, 10, 100)]
)
def test_real_encoder(tmp_path, count, rate, total):
    path = tmp_path / "sub dir" / "確認.gif"
    images = frames(count)
    assert _gif.save(path, images, rate) == path
    with Image.open(path) as im:
        assert im.format == "GIF" and im.info["loop"] == 0
        samples = [
            (frame.info["duration"], frame.convert("RGB").getpixel((0, 0)))
            for frame in ImageSequence.Iterator(im)
        ]
    assert sum(ms for ms, _ in samples) == total
    assert [px for _, px in samples] == [src.getpixel((0, 0)) for src in images]


def test_identical_frames_retain_total_time(tmp_path):
    path = _gif.save(tmp_path / "hold.gif", frames(1) * 12 + frames(2)[1:] * 12, 24)
    with Image.open(path) as im:
        assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(im)) == 1000


@pytest.mark.parametrize("failure", ["interrupt", "disk", "empty", "replace", "competing"])
def test_preserves_prior_file_on_error(tmp_path, monkeypatch, failure):
    path = tmp_path / "old.gif"
    path.write_bytes(b"original")

    def write(self, dest, *args, **kwargs):
        Path(dest).write_bytes(b"" if failure == "empty" else b"partial")
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "disk":
            raise OSError("disk full")
        if failure == "competing":
            path.write_bytes(b"newer file")

    def no_replace(self, dest):
        raise PermissionError("in use")

    monkeypatch.setattr(Image.Image, "save", write)
    if failure == "replace":
        monkeypatch.setattr(Path, "replace", no_replace)
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else OSError):
        _gif.save(path, frames(2), 24)
    assert path.read_bytes() == (b"newer file" if failure == "competing" else b"original")
    assert list(tmp_path.iterdir()) == [path]


def test_directory_as_destination(tmp_path):
    with pytest.raises(ValueError, match="regular"):
        _gif.save(tmp_path, frames(1), 10)


def test_single_preset_animation_uses_same_clock(tmp_path, monkeypatch):
    preset = next(iter(renderer.PRESETS))
    monkeypatch.setattr(renderer, "simulate_preset", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        renderer,
        "_render_result",
        lambda *args: Image.new("RGB", (12, 8), (round(args[2] * 100), 0, 0)),
    )
    out = renderer.render_animation_gif(preset, tmp_path / "grid.gif", frames=6, fps=24)
    with Image.open(out) as im:
        assert sum(f.info["duration"] for f in ImageSequence.Iterator(im)) == 250
