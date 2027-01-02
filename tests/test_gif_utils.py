# ruff: noqa: PT009

from importlib.util import module_from_spec, spec_from_file_location
import io
from pathlib import Path
import sys
import unittest

from PIL import Image, ImageDraw

module_path = (
    Path(__file__).resolve().parents[1]
    / "nonebot_plugin_moellmchats"
    / "gif_utils.py"
)
spec = spec_from_file_location("moellmchats_gif_utils_test_module", module_path)
gif_utils = module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = gif_utils
spec.loader.exec_module(gif_utils)


def _make_animated_gif(
    frame_colors: list[tuple[int, int, int]],
    *,
    size: tuple[int, int] = (64, 64),
    durations: list[int] | int = 100,
    transparent: bool = False,
) -> bytes:
    frames: list[Image.Image] = []
    for idx, color in enumerate(frame_colors):
        if transparent:
            im = Image.new("RGBA", size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(im)
            draw.rectangle((10 + idx * 2, 10, 40 + idx * 2, 40), fill=(*color, 255))
            frames.append(im)
        else:
            im = Image.new("RGB", size, color)
            draw = ImageDraw.Draw(im)
            draw.rectangle((8 + idx * 2, 8, 24 + idx * 2, 24), fill=(255, 255, 255))
            frames.append(im)
    buf = io.BytesIO()
    save_kwargs = {
        "format": "GIF",
        "save_all": True,
        "append_images": frames[1:],
        "duration": durations,
        "loop": 0,
        "disposal": 2,
    }
    frames[0].save(buf, **save_kwargs)
    return buf.getvalue()


def _make_animated_webp(frame_colors: list[tuple[int, int, int]], size: tuple[int, int] = (64, 64)) -> bytes:
    frames = [Image.new("RGB", size, color) for color in frame_colors]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
    )
    return buf.getvalue()


def _make_spritesheet(
    colors: list[tuple[int, int, int]],
    *,
    cols: int = 3,
    rows: int = 3,
    cell_size: tuple[int, int] = (90, 90),
    gridline_color: tuple[int, int, int] | None = None,
    gridline_width: int = 0,
    bg_color: tuple[int, int, int] | None = None,
) -> bytes:
    cw, ch = cell_size
    sheet = Image.new("RGB", (cols * cw, rows * ch), bg_color or (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, color in enumerate(colors):
        if idx >= cols * rows:
            break
        col = idx % cols
        row = idx // cols
        x0, y0 = col * cw, row * ch
        if bg_color is not None:
            draw.ellipse((x0 + 20, y0 + 20, x0 + cw - 20, y0 + ch - 20), fill=color)
        else:
            draw.rectangle((x0, y0, x0 + cw - 1, y0 + ch - 1), fill=color)
    if gridline_color is not None and gridline_width > 0:
        half = gridline_width // 2
        for c in range(1, cols):
            x = c * cw
            draw.rectangle((x - half, 0, x + half, rows * ch - 1), fill=gridline_color)
        for r in range(1, rows):
            y = r * ch
            draw.rectangle((0, y - half, cols * cw - 1, y + half), fill=gridline_color)
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


class GifUtilsTest(unittest.TestCase):
    def test_ignores_static_png_and_static_webp(self):
        png_buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(png_buf, format="PNG")
        self.assertIsNone(gif_utils.prepare_animated_image_for_llm(png_buf.getvalue(), "image/png"))

        webp_buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(webp_buf, format="WEBP")
        self.assertIsNone(gif_utils.prepare_animated_image_for_llm(webp_buf.getvalue(), "image/webp"))

    def test_converts_single_frame_gif_to_static_png(self):
        gif_buf = io.BytesIO()
        Image.new("RGB", (40, 30), (200, 100, 50)).save(gif_buf, format="GIF")
        prepared = gif_utils.prepare_animated_image_for_llm(gif_buf.getvalue(), "image/gif")
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertFalse(prepared.is_animated)
        self.assertEqual(prepared.mime_type, "image/png")
        self.assertEqual(prepared.describe_for_llm(), "")
        with Image.open(io.BytesIO(prepared.bytes)) as out:
            self.assertEqual(out.format, "PNG")
            self.assertEqual(out.size, (40, 30))

    def test_stitches_animated_gif_and_samples_long_gif_into_3x3(self):
        colors = [(i * 10 % 255, (i * 25) % 255, (i * 40) % 255) for i in range(18)]
        raw_gif = _make_animated_gif(colors, size=(80, 60), durations=80)
        prepared = gif_utils.prepare_animated_image_for_llm(
            raw_gif, "image/gif", max_frames=9, max_sheet_edge=1024
        )
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertTrue(prepared.is_animated)
        self.assertEqual((prepared.cols, prepared.rows), (3, 3))
        self.assertEqual(prepared.original_frames, 18)
        self.assertEqual(prepared.sampled_frames, 9)
        self.assertEqual(prepared.mime_type, "image/png")
        self.assertIn("3x3 static sprite sheet", prepared.describe_for_llm())
        with Image.open(io.BytesIO(prepared.bytes)) as sheet:
            self.assertEqual(sheet.size, (240, 180))

    def test_stitches_animated_webp_input(self):
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        raw_webp = _make_animated_webp(colors, size=(48, 48))
        prepared = gif_utils.prepare_animated_image_for_llm(raw_webp, "image/webp")
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertTrue(prepared.is_animated)
        self.assertEqual((prepared.cols, prepared.rows), (2, 2))
        self.assertEqual(prepared.sampled_frames, 4)
        self.assertIn("animated WebP", prepared.describe_for_llm())

    def test_spritesheet_to_gif_reconstructs_frames_and_ping_pong(self):
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (128, 0, 0),
            (0, 128, 0),
            (0, 0, 128),
        ]
        sheet_bytes = _make_spritesheet(colors, cols=3, rows=3, cell_size=(80, 80))

        assembled = gif_utils.spritesheet_to_gif(sheet_bytes, cols=3, rows=3, fps=10)
        self.assertTrue(assembled.bytes.startswith((b"GIF87a", b"GIF89a")))
        self.assertEqual(assembled.frame_count, 9)
        self.assertEqual((assembled.width, assembled.height), (80, 80))
        with Image.open(io.BytesIO(assembled.bytes)) as out:
            self.assertEqual(out.n_frames, 9)
            self.assertEqual(out.info.get("loop"), 0)

        ping_pong = gif_utils.spritesheet_to_gif(
            sheet_bytes, cols=3, rows=3, fps=10, frame_count=4, ping_pong=True
        )
        self.assertEqual(ping_pong.frame_count, 6)  # 0,1,2,3,2,1
        with Image.open(io.BytesIO(ping_pong.bytes)) as out:
            self.assertEqual(out.n_frames, 6)

    def test_spritesheet_trims_contrasting_gridlines(self):
        colors = [(220, 40, 40), (40, 220, 40), (40, 40, 220), (220, 220, 40)]
        sheet_bytes = _make_spritesheet(
            colors,
            cols=2,
            rows=2,
            cell_size=(100, 100),
            gridline_color=(0, 0, 0),
            gridline_width=3,
        )
        assembled = gif_utils.spritesheet_to_gif(sheet_bytes, cols=2, rows=2, fps=8)
        self.assertLess(assembled.width, 100)
        self.assertLess(assembled.height, 100)
        with Image.open(io.BytesIO(assembled.bytes)) as out:
            out.seek(0)
            rgb = out.convert("RGB")
            # Edge pixel should no longer be the black gridline.
            r, _g, _b = rgb.getpixel((rgb.width - 1, rgb.height - 1))
            self.assertGreater(r, 150)

    def test_spritesheet_transparent_chroma_key_gif(self):
        colors = [(220, 40, 40), (40, 40, 220), (220, 200, 40), (180, 40, 180)]
        sheet_bytes = _make_spritesheet(
            colors,
            cols=2,
            rows=2,
            cell_size=(96, 96),
            bg_color=(0, 255, 0),
        )
        assembled = gif_utils.spritesheet_to_gif(
            sheet_bytes, cols=2, rows=2, fps=8, transparent_bg=True
        )
        with Image.open(io.BytesIO(assembled.bytes)) as out:
            self.assertEqual(out.n_frames, 4)
            self.assertIn("transparency", out.info)
            out.seek(0)
            rgba = out.convert("RGBA")
            # Corner should be transparent; center should stay opaque.
            self.assertEqual(rgba.getpixel((0, 0))[3], 0)
            self.assertEqual(rgba.getpixel((48, 48))[3], 255)

    def test_detects_transparent_animated_gif_and_notes_in_description(self):
        colors = [(220, 40, 40), (40, 220, 40), (40, 40, 220), (220, 220, 40)]
        transparent_gif = _make_animated_gif(colors, size=(64, 64), transparent=True)
        prepared = gif_utils.prepare_animated_image_for_llm(transparent_gif, "image/gif")
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertTrue(prepared.has_transparency)
        self.assertIn("transparent background", prepared.describe_for_llm())
        self.assertIn("transparent_bg=true", prepared.describe_for_llm())

        opaque_gif = _make_animated_gif(colors, size=(64, 64), transparent=False)
        prepared_opaque = gif_utils.prepare_animated_image_for_llm(opaque_gif, "image/gif")
        self.assertIsNotNone(prepared_opaque)
        assert prepared_opaque is not None
        self.assertFalse(prepared_opaque.has_transparency)
        self.assertNotIn("transparent_bg=true", prepared_opaque.describe_for_llm())

    def test_round_trip_edit_gif_input_to_sheet_to_edited_gif(self):
        # Simulate input GIF -> stitched sprite sheet -> edit every cell -> assemble back to GIF.
        orig_colors = [(240, 60, 60), (60, 240, 60), (60, 60, 240), (240, 240, 60)]
        input_gif = _make_animated_gif(orig_colors, size=(72, 72), durations=125)

        prepared = gif_utils.prepare_animated_image_for_llm(input_gif, "image/gif", max_frames=9)
        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertEqual((prepared.cols, prepared.rows), (2, 2))

        # Apply a deterministic edit (draw a black bar in every cell, like sunglasses).
        with Image.open(io.BytesIO(prepared.bytes)) as sheet:
            edited = sheet.convert("RGB")
            draw = ImageDraw.Draw(edited)
            cw, ch = edited.width // prepared.cols, edited.height // prepared.rows
            for r in range(prepared.rows):
                for c in range(prepared.cols):
                    x0, y0 = c * cw, r * ch
                    draw.rectangle((x0 + 20, y0 + 28, x0 + 52, y0 + 40), fill=(10, 10, 10))
            buf = io.BytesIO()
            edited.save(buf, format="PNG")
            edited_sheet_bytes = buf.getvalue()

        rebuilt = gif_utils.spritesheet_to_gif(
            edited_sheet_bytes, cols=prepared.cols, rows=prepared.rows, fps=8
        )
        self.assertEqual(rebuilt.frame_count, 4)
        self.assertEqual((rebuilt.width, rebuilt.height), (72, 72))
        with Image.open(io.BytesIO(rebuilt.bytes)) as out:
            self.assertEqual(out.n_frames, 4)
            for idx in range(4):
                out.seek(idx)
                px = out.convert("RGB").getpixel((36, 34))
                self.assertLess(max(px), 40)


if __name__ == "__main__":
    unittest.main()
