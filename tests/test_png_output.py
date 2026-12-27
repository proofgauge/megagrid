"""Exercise image delivery with synthetic tiles, independent of the simulation."""

from io import BytesIO

import pytest
from PIL import Image, ImageFile

from megagrid import cli
from megagrid._output import PngOutput


def test_render_cli_preserves_png_when_encoding_fails(tmp_path, monkeypatch, capsys):
    output = tmp_path / "diagram.png"
    Image.new("RGB", (64, 36), "blue").save(output)
    before = output.read_bytes()
    monkeypatch.setattr(cli, "render_preset_frame", lambda *a, **kw: Image.new("RGB", (64, 36), "green"))

    def fail(*args, **kwargs):
        raise OSError("disk full")

    # Pillow has already opened the file and written the PNG header here.
    monkeypatch.setattr(ImageFile, "_save", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", "--out", str(output)])
    assert exc.value.code == 2 and "disk full" in capsys.readouterr().err
    assert output.read_bytes() == before
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("interrupt", [False, True])
def test_partial_encoder_result_is_not_published(tmp_path, monkeypatch, interrupt):
    output = tmp_path / "sheet.png"
    output.write_bytes(b"approved")

    def partial(self, path, **kwargs):
        path.write_bytes(b"short")
        if interrupt:
            raise KeyboardInterrupt

    monkeypatch.setattr(Image.Image, "save", partial)
    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        PngOutput(output).save(Image.new("RGB", (16, 16)), optimize=True)
    assert output.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [output]


def test_replace_png_without_changing_pixels_or_encoding(tmp_path):
    output = tmp_path / "screen shots" / "sheet.PNG"
    PngOutput(output).save(Image.new("RGB", (32, 18), "blue"))
    tile = Image.new("RGBA", (32, 18), (72, 38, 191, 122))
    expected = BytesIO()
    tile.save(expected, format="PNG", optimize=True)
    assert PngOutput(output).save(tile, optimize=True) == output
    assert output.read_bytes() == expected.getvalue()
    with Image.open(output) as image:
        assert image.tobytes() == tile.tobytes()


def test_do_not_replace_a_file_created_during_render(tmp_path):
    target = tmp_path / "frame.png"
    output = PngOutput(target)
    target.write_bytes(b"newer work")
    with pytest.raises(OSError, match="changed"):
        output.save(Image.new("RGB", (32, 18)))
    assert target.read_bytes() == b"newer work"


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_linked_files_are_left_alone(tmp_path, link):
    original = tmp_path / "original.png"
    original.write_bytes(b"original")
    other = tmp_path / "other.png"
    try:
        getattr(other, link)(original)
    except OSError as exc:
        pytest.skip(f"Link creation unavailable: {exc}")
    with pytest.raises(ValueError, match="regular file"):
        PngOutput(other)
    assert other.samefile(original) and original.read_bytes() == b"original"


@pytest.mark.parametrize("args", [
    ["render", "--out", "old.json"],
    ["sheet", "--out", "old.gif"],
    ["demo", "--out", "old.png"],
])
def test_cli_rejects_incompatible_output_before_render(tmp_path, args, capsys):
    target = tmp_path / args[-1]
    target.write_bytes(b"keep")
    with pytest.raises(SystemExit) as exc:
        cli.main([*args[:-1], str(target)])
    assert exc.value.code == 2 and "filename ending" in capsys.readouterr().err
    assert target.read_bytes() == b"keep"
