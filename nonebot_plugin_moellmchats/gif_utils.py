"""Utilities for converting animated GIF/WebP inputs to static sprite sheets and assembling GIF outputs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
import math
from typing import Any

from PIL import Image

DEFAULT_GIF_INPUT_MAX_FRAMES = 9
DEFAULT_GIF_INPUT_MAX_SHEET_EDGE = 1536
DEFAULT_GIF_OUTPUT_MAX_BYTES = 5 * 1024 * 1024
MAX_DECODE_FRAMES = 300
MAX_FRAME_PIXELS = 4_000_000
MAX_INPUT_PNG_BYTES = 4 * 1024 * 1024
MIN_FRAME_DURATION_MS = 40
MAX_FRAME_DURATION_MS = 2000
DEFAULT_FRAME_DURATION_MS = 100
DEFAULT_GIF_FPS = 8.0


@dataclass(frozen=True)
class PreparedAnimatedImage:
    bytes: bytes
    mime_type: str
    is_animated: bool
    original_mime_type: str
    original_frames: int
    sampled_frames: int
    cols: int
    rows: int
    original_size: tuple[int, int]
    frame_size: tuple[int, int]
    avg_duration_ms: int
    total_duration_ms: int
    has_transparency: bool = False

    def describe_for_llm(self) -> str:
        if not self.is_animated:
            return ""
        kind = "GIF" if self.original_mime_type == "image/gif" else "animated WebP"
        orig_w, orig_h = self.original_size
        total_sec = self.total_duration_ms / 1000.0
        orig_fps = round(1000.0 / self.avg_duration_ms, 1) if self.avg_duration_ms > 0 else DEFAULT_GIF_FPS
        sampled_fps = (
            round(self.sampled_frames / total_sec, 1)
            if total_sec > 0
            else orig_fps
        )
        sampled_fps = max(1.0, min(sampled_fps, 25.0))
        transparency_note = (
            "; original had a transparent background (composited onto white here; "
            "if preserving sticker transparency when editing, keep a flat uniform background "
            "and pass transparent_bg=true to assemble_gif)"
            if self.has_transparency
            else ""
        )
        return (
            f"animated {kind} ({self.original_frames} original frames, {orig_w}x{orig_h}, "
            f"~{self.avg_duration_ms}ms/frame, {total_sec:.2f}s total; "
            f"converted to a borderless {self.cols}x{self.rows} static sprite sheet of "
            f"{self.sampled_frames} frames, reading left-to-right top-to-bottom; "
            f"suggested playback fps for this {self.cols}x{self.rows} sheet: {sampled_fps:g}"
            f"{transparency_note})"
        )


@dataclass(frozen=True)
class AssembledGif:
    bytes: bytes
    width: int
    height: int
    frame_count: int
    fps: float
    duration_ms: int
    cols: int
    rows: int
    ping_pong: bool
    transparent_bg: bool

    def scale_label(self) -> str:
        return f"GIF {self.width}x{self.height} · {self.frame_count}帧 @ {self.fps:g}fps"


def normalize_gif_spec(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    try:
        cols = int(raw.get("cols") if raw.get("cols") is not None else 3)
        rows = int(raw.get("rows") if raw.get("rows") is not None else 3)
    except (TypeError, ValueError):
        return None
    if cols < 1 or rows < 1 or cols > 8 or rows > 8 or cols * rows < 2:
        return None

    fps_raw = raw.get("fps")
    try:
        fps = float(fps_raw) if fps_raw is not None else DEFAULT_GIF_FPS
    except (TypeError, ValueError):
        fps = DEFAULT_GIF_FPS
    if not math.isfinite(fps):
        fps = DEFAULT_GIF_FPS
    fps = max(1.0, min(fps, 25.0))

    max_cells = cols * rows
    frame_count_raw = raw.get("frame_count")
    frame_count: int | None = None
    if frame_count_raw is not None:
        try:
            parsed_count = int(frame_count_raw)
        except (TypeError, ValueError):
            parsed_count = max_cells
        frame_count = max(2, min(parsed_count, max_cells))

    loop_raw = raw.get("loop")
    try:
        loop = max(0, int(loop_raw)) if loop_raw is not None else 0
    except (TypeError, ValueError):
        loop = 0

    return {
        "cols": cols,
        "rows": rows,
        "fps": fps,
        "frame_count": frame_count,
        "loop": loop,
        "ping_pong": bool(raw.get("ping_pong", False)),
        "transparent_bg": bool(raw.get("transparent_bg", False)),
    }


def _choose_grid_for_count(count: int, frame_size: tuple[int, int]) -> tuple[int, int]:
    """Choose a clean (cols, rows) grid for `count` frames."""
    fw, fh = max(1, frame_size[0]), max(1, frame_size[1])
    if count <= 1:
        return 1, 1
    if count == 2:
        cols, rows = (2, 1)
    elif count == 3:
        cols, rows = (3, 1)
    elif count == 4:
        cols, rows = (2, 2)
    elif count <= 6:
        cols, rows = (3, 2)
    elif count <= 9:
        cols, rows = (3, 3)
    elif count <= 12:
        cols, rows = (4, 3)
    else:
        cols, rows = (4, 4)

    # Keep portrait frames from becoming overly tall by flipping wide/tall grids when helpful.
    if fh > fw * 1.5 and cols < rows:
        cols, rows = rows, cols
    elif fw > fh * 1.5 and cols > rows and count >= 6:
        cols, rows = rows, cols
    return cols, rows


def _choose_full_grid_within_limit(max_frames: int, frame_size: tuple[int, int]) -> tuple[int, int]:
    """Choose a completely filled (cols, rows) grid whose cell count is <= max_frames."""
    limit = max(2, min(int(max_frames), 16))
    candidates = [
        (4, 4),
        (4, 3),
        (3, 4),
        (3, 3),
        (3, 2),
        (2, 3),
        (2, 2),
        (3, 1),
        (2, 1),
    ]
    fw, fh = max(1, frame_size[0]), max(1, frame_size[1])
    best = (2, 1)
    best_cells = 0
    best_ratio_err = float("inf")
    for cols, rows in candidates:
        cells = cols * rows
        if cells > limit:
            continue
        sheet_ratio = (cols * fw) / (rows * fh)
        ratio_err = abs(math.log(max(sheet_ratio, 1e-3)))
        if cells > best_cells or (cells == best_cells and ratio_err < best_ratio_err):
            best = (cols, rows)
            best_cells = cells
            best_ratio_err = ratio_err
    return best


def _sample_frame_indices(durations_ms: list[int], target_count: int) -> list[int]:
    """Sample `target_count` frame indices uniformly along the animation timeline."""
    total_frames = len(durations_ms)
    if total_frames <= target_count:
        return list(range(total_frames))
    if target_count <= 1:
        return [0]

    total_ms = sum(durations_ms)
    if total_ms > 0:
        cumulative: list[int] = []
        acc = 0
        for d in durations_ms:
            acc += d
            cumulative.append(acc)
        indices: list[int] = []
        cursor = 0
        for step in range(target_count):
            target_t = (step * total_ms) / target_count
            while cursor + 1 < total_frames and cumulative[cursor] <= target_t:
                cursor += 1
            indices.append(cursor)
        if len(set(indices)) >= max(2, target_count // 2):
            return indices

    return [round(step * (total_frames - 1) / (target_count - 1)) for step in range(target_count)]


def _composite_rgba_on_white(frame: Image.Image) -> tuple[Image.Image, bool]:
    rgba = frame.convert("RGBA")
    alpha_min, _alpha_max = rgba.getchannel("A").getextrema()
    has_transparency = int(alpha_min) < 255
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    return bg.convert("RGB"), has_transparency


def _encode_static_sheet(sheet: Image.Image, max_png_bytes: int = MAX_INPUT_PNG_BYTES) -> tuple[bytes, str]:
    png_buf = io.BytesIO()
    sheet.save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()
    if len(png_bytes) <= max_png_bytes:
        return png_bytes, "image/png"
    jpg_buf = io.BytesIO()
    sheet.convert("RGB").save(jpg_buf, format="JPEG", quality=90, optimize=True)
    return jpg_buf.getvalue(), "image/jpeg"


def prepare_animated_image_for_llm(
    image_bytes: bytes,
    mime_type: str,
    *,
    max_frames: int = DEFAULT_GIF_INPUT_MAX_FRAMES,
    max_sheet_edge: int = DEFAULT_GIF_INPUT_MAX_SHEET_EDGE,
    max_decode_frames: int = MAX_DECODE_FRAMES,
) -> PreparedAnimatedImage | None:
    """Convert GIF (and animated WebP) inputs into static PNG/JPEG images for LLM & edit tools.

    Returns None when the input should remain untouched (non-GIF static images).
    """
    normalized_mime = str(mime_type or "").split(";", 1)[0].strip().lower()
    if normalized_mime not in {"image/gif", "image/webp"}:
        return None

    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            n_frames = int(getattr(im, "n_frames", 1) or 1)
            is_animated = bool(getattr(im, "is_animated", n_frames > 1)) and n_frames > 1
            orig_w, orig_h = im.size
            if orig_w <= 0 or orig_h <= 0:
                return None

            if not is_animated:
                if normalized_mime != "image/gif":
                    return None
                single, single_transparent = _composite_rgba_on_white(im)
                if max(single.size) > max_sheet_edge:
                    single.thumbnail((max_sheet_edge, max_sheet_edge), Image.Resampling.LANCZOS)
                encoded, out_mime = _encode_static_sheet(single)
                return PreparedAnimatedImage(
                    bytes=encoded,
                    mime_type=out_mime,
                    is_animated=False,
                    original_mime_type=normalized_mime,
                    original_frames=1,
                    sampled_frames=1,
                    cols=1,
                    rows=1,
                    original_size=(orig_w, orig_h),
                    frame_size=single.size,
                    avg_duration_ms=0,
                    total_duration_ms=0,
                    has_transparency=single_transparent,
                )

            decode_limit = min(n_frames, max(2, int(max_decode_frames)))
            # Downscale huge frames immediately to keep memory bounded.
            pre_scale = 1.0
            if orig_w * orig_h > MAX_FRAME_PIXELS:
                pre_scale = math.sqrt(MAX_FRAME_PIXELS / (orig_w * orig_h))

            decoded_frames: list[Image.Image] = []
            durations_ms: list[int] = []
            any_transparency = False
            for idx in range(decode_limit):
                try:
                    im.seek(idx)
                except EOFError:
                    break
                raw_duration = im.info.get("duration")
                try:
                    duration_ms = int(raw_duration) if raw_duration is not None else 0
                except (TypeError, ValueError):
                    duration_ms = 0
                if duration_ms < 10:
                    duration_ms = DEFAULT_FRAME_DURATION_MS
                frame_rgb, frame_transparent = _composite_rgba_on_white(im)
                if frame_transparent:
                    any_transparency = True
                if pre_scale < 1.0:
                    scaled_w = max(16, round(frame_rgb.width * pre_scale))
                    scaled_h = max(16, round(frame_rgb.height * pre_scale))
                    frame_rgb = frame_rgb.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
                decoded_frames.append(frame_rgb)
                durations_ms.append(duration_ms)
    except Exception:
        return None

    if len(decoded_frames) <= 1:
        if normalized_mime != "image/gif" or not decoded_frames:
            return None
        encoded, out_mime = _encode_static_sheet(decoded_frames[0])
        return PreparedAnimatedImage(
            bytes=encoded,
            mime_type=out_mime,
            is_animated=False,
            original_mime_type=normalized_mime,
            original_frames=len(decoded_frames),
            sampled_frames=len(decoded_frames),
            cols=1,
            rows=1,
            original_size=(orig_w, orig_h),
            frame_size=decoded_frames[0].size,
            avg_duration_ms=0,
            total_duration_ms=0,
            has_transparency=any_transparency,
        )

    base_fw, base_fh = decoded_frames[0].size
    max_frames_clamped = max(2, min(int(max_frames), 16))
    if len(decoded_frames) <= max_frames_clamped:
        cols, rows = _choose_grid_for_count(len(decoded_frames), (base_fw, base_fh))
        sampled_indices = list(range(len(decoded_frames)))
    else:
        cols, rows = _choose_full_grid_within_limit(max_frames_clamped, (base_fw, base_fh))
        sampled_indices = _sample_frame_indices(durations_ms, cols * rows)

    sheet_w = cols * base_fw
    sheet_h = rows * base_fh
    max_edge = max(128, int(max_sheet_edge))
    if max(sheet_w, sheet_h) > max_edge:
        scale = max_edge / max(sheet_w, sheet_h)
        cell_w = max(16, round(base_fw * scale))
        cell_h = max(16, round(base_fh * scale))
    else:
        cell_w, cell_h = base_fw, base_fh

    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (255, 255, 255))
    for slot, frame_idx in enumerate(sampled_indices):
        frame = decoded_frames[frame_idx]
        if frame.size != (cell_w, cell_h):
            frame = frame.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        col = slot % cols
        row = slot // cols
        canvas.paste(frame, (col * cell_w, row * cell_h))

    encoded, out_mime = _encode_static_sheet(canvas)
    total_duration_ms = sum(durations_ms)
    avg_duration_ms = max(10, round(total_duration_ms / len(durations_ms)))

    return PreparedAnimatedImage(
        bytes=encoded,
        mime_type=out_mime,
        is_animated=True,
        original_mime_type=normalized_mime,
        original_frames=len(decoded_frames),
        sampled_frames=len(sampled_indices),
        cols=cols,
        rows=rows,
        original_size=(orig_w, orig_h),
        frame_size=(cell_w, cell_h),
        avg_duration_ms=avg_duration_ms,
        total_duration_ms=total_duration_ms,
        has_transparency=any_transparency,
    )


def _line_uniform_color(pixels: list[tuple[int, int, int]], tolerance: int = 22) -> tuple[int, int, int] | None:
    """Return representative RGB if >=94% of pixels on the line are within tolerance of median."""
    if not pixels:
        return None
    step = max(1, len(pixels) // 128)
    sample = pixels[::step]
    rs = sorted(p[0] for p in sample)
    gs = sorted(p[1] for p in sample)
    bs = sorted(p[2] for p in sample)
    mid = len(sample) // 2
    med = (rs[mid], gs[mid], bs[mid])
    within = sum(
        1
        for r, g, b in sample
        if max(abs(r - med[0]), abs(g - med[1]), abs(b - med[2])) <= tolerance
    )
    if within / len(sample) >= 0.94:
        return med
    return None


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> int:
    return max(abs(c1[0] - c2[0]), abs(c1[1] - c2[1]), abs(c1[2] - c2[2]))


def _detect_symmetric_trim(im: Image.Image, cols: int, rows: int) -> tuple[int, int]:
    """Conservatively detect thin solid-color gridlines along interior seams.

    Returns (trim_x, trim_y) pixels to shave symmetrically from each cell's edges.
    Returns (0, 0) when no contrasting divider lines are present.
    """
    w, h = im.size
    cell_w = w / cols
    cell_h = h / rows
    max_trim_x = max(1, min(8, int(cell_w * 0.035)))
    max_trim_y = max(1, min(8, int(cell_h * 0.035)))
    rgb = im.convert("RGB")
    px = rgb.load()
    assert px is not None

    def col_pixels(x: int) -> list[tuple[int, int, int]]:
        step = max(1, h // 128)
        return [px[x, y] for y in range(0, h, step)]  # type: ignore[misc]

    def row_pixels(y: int) -> list[tuple[int, int, int]]:
        step = max(1, w // 128)
        return [px[x, y] for x in range(0, w, step)]  # type: ignore[misc]

    def measure_seam_trim(cuts: list[int], limit: int, max_trim: int, getter) -> int:
        if not cuts:
            return 0
        detected: list[int] = []
        for cut in cuts:
            left_ref_x = max(0, cut - max_trim - 2)
            right_ref_x = min(limit - 1, cut + max_trim + 2)
            left_ref = _line_uniform_color(getter(left_ref_x))
            right_ref = _line_uniform_color(getter(right_ref_x))

            seam_width = 0
            for offset in range(-max_trim, max_trim + 1):
                pos = cut + offset
                if pos < 0 or pos >= limit:
                    continue
                line_col = _line_uniform_color(getter(pos))
                if line_col is None:
                    continue
                # Consider it a gridline if it contrasts sharply with at least one nearby
                # reference line (or nearby lines are non-uniform scene pixels).
                contrasts_left = left_ref is None or _color_distance(line_col, left_ref) > 35
                contrasts_right = right_ref is None or _color_distance(line_col, right_ref) > 35
                if contrasts_left and contrasts_right:
                    seam_width = max(seam_width, abs(offset) + 1)
            detected.append(seam_width)
        if detected and all(val > 0 for val in detected):
            return min(max_trim, max(detected))
        return 0

    x_cuts = [round(c * w / cols) for c in range(1, cols)]
    y_cuts = [round(r * h / rows) for r in range(1, rows)]
    trim_x = measure_seam_trim(x_cuts, w, max_trim_x, col_pixels)
    trim_y = measure_seam_trim(y_cuts, h, max_trim_y, row_pixels)
    return trim_x, trim_y


def _flood_fill_transparent(frame: Image.Image, tolerance: int = 36) -> Image.Image:
    """Remove contiguous edge-connected background via flood-fill from image borders."""
    rgba = frame.convert("RGBA")
    w, h = rgba.size
    if w < 4 or h < 4:
        return rgba
    px = rgba.load()
    assert px is not None

    corners = [
        px[0, 0][:3],
        px[w - 1, 0][:3],
        px[0, h - 1][:3],
        px[w - 1, h - 1][:3],
    ]
    bg = (
        sorted(c[0] for c in corners)[1],
        sorted(c[1] for c in corners)[1],
        sorted(c[2] for c in corners)[1],
    )
    is_green_chroma = bg[1] >= 170 and (bg[1] - max(bg[0], bg[2])) >= 60

    def is_bg_pixel(r: int, g: int, b: int) -> bool:
        if max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) <= tolerance:
            return True
        if is_green_chroma and g >= 140 and (g - max(r, b)) >= 45:
            return True
        return False

    visited = bytearray(w * h)
    mask = bytearray(w * h)
    queue: deque[tuple[int, int]] = deque()

    def try_seed(x: int, y: int) -> None:
        idx = y * w + x
        if visited[idx]:
            return
        r, g, b, _ = px[x, y]
        if is_bg_pixel(r, g, b):
            visited[idx] = 1
            queue.append((x, y))

    for x in range(w):
        try_seed(x, 0)
        try_seed(x, h - 1)
    for y in range(h):
        try_seed(0, y)
        try_seed(w - 1, y)

    while queue:
        x, y = queue.popleft()
        idx = y * w + x
        mask[idx] = 1
        px[x, y] = (0, 0, 0, 0)
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                nidx = ny * w + nx
                if not visited[nidx]:
                    r, g, b, _ = px[nx, ny]
                    if is_bg_pixel(r, g, b):
                        visited[nidx] = 1
                        queue.append((nx, ny))

    # Mild green-spill suppression on 1px boundary pixels when using green chroma key.
    if is_green_chroma:
        for y in range(h):
            for x in range(w):
                if mask[y * w + x]:
                    continue
                if any(
                    0 <= nx < w and 0 <= ny < h and mask[ny * w + nx]
                    for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                ):
                    r, g, b, a = px[x, y]
                    if g > max(r, b):
                        px[x, y] = (r, max(r, b), b, a)

    return rgba


def _encode_gif_frames(
    frames: list[Image.Image],
    *,
    duration_ms: int,
    loop: int,
    colors: int,
    transparent_bg: bool,
) -> bytes:
    if not frames:
        raise ValueError("No frames to encode into GIF.")

    fw, fh = frames[0].size
    if not transparent_bg:
        # Build a shared global palette from a contact strip of frames to avoid flickering and shrink size.
        strip = Image.new("RGB", (fw * len(frames), fh))
        for i, frame in enumerate(frames):
            strip.paste(frame.convert("RGB"), (i * fw, 0))
        palette_img = strip.quantize(colors=max(16, min(colors, 256)), method=Image.Quantize.MEDIANCUT)
        quantized = [
            frame.convert("RGB").quantize(palette=palette_img, dither=Image.Dither.FLOYDSTEINBERG)
            for frame in frames
        ]
        buf = io.BytesIO()
        quantized[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=quantized[1:],
            duration=duration_ms,
            loop=loop,
            optimize=True,
            disposal=2,
        )
        return buf.getvalue()

    # Transparent GIF: reserve palette index 255 for full transparency.
    max_opaque_colors = max(16, min(colors, 255))
    strip = Image.new("RGB", (fw * len(frames), fh), (255, 255, 255))
    for i, frame in enumerate(frames):
        strip.paste(frame.convert("RGB"), (i * fw, 0))
    palette_img = strip.quantize(colors=max_opaque_colors, method=Image.Quantize.MEDIANCUT)
    raw_palette = list(palette_img.getpalette() or [])
    if len(raw_palette) < 256 * 3:
        raw_palette.extend([0] * (256 * 3 - len(raw_palette)))
    raw_palette[255 * 3 : 256 * 3] = [0, 0, 0]

    quantized_frames: list[Image.Image] = []
    for frame in frames:
        rgba = frame.convert("RGBA")
        alpha = rgba.getchannel("A")
        q = rgba.convert("RGB").quantize(palette=palette_img, dither=Image.Dither.NONE)
        q.putpalette(raw_palette)
        # Map transparent pixels (alpha < 128) to index 255.
        transparent_mask = alpha.point(lambda a: 255 if a < 128 else 0)
        q.paste(255, mask=transparent_mask)
        quantized_frames.append(q)

    buf = io.BytesIO()
    quantized_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=quantized_frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=True,
        disposal=2,
        transparency=255,
    )
    return buf.getvalue()


def spritesheet_to_gif(
    image_bytes: bytes,
    *,
    cols: int = 3,
    rows: int = 3,
    fps: float = DEFAULT_GIF_FPS,
    frame_count: int | None = None,
    loop: int = 0,
    ping_pong: bool = False,
    transparent_bg: bool = False,
    max_output_bytes: int = DEFAULT_GIF_OUTPUT_MAX_BYTES,
) -> AssembledGif:
    """Slice a static grid sprite sheet into an animated GIF."""
    spec = normalize_gif_spec(
        {
            "cols": cols,
            "rows": rows,
            "fps": fps,
            "frame_count": frame_count,
            "loop": loop,
            "ping_pong": ping_pong,
            "transparent_bg": transparent_bg,
        }
    )
    if spec is None:
        raise ValueError(f"Invalid GIF grid specification: cols={cols}, rows={rows}")

    cols = spec["cols"]
    rows = spec["rows"]
    fps = spec["fps"]
    loop = spec["loop"]
    ping_pong = spec["ping_pong"]
    transparent_bg = spec["transparent_bg"]
    total_cells = spec["frame_count"] or (cols * rows)

    with Image.open(io.BytesIO(image_bytes)) as opened:
        sheet = opened.convert("RGB")

    w, h = sheet.size
    if w < cols * 8 or h < rows * 8:
        raise ValueError(f"Sprite sheet is too small ({w}x{h}) for a {cols}x{rows} grid.")

    trim_x, trim_y = _detect_symmetric_trim(sheet, cols, rows)
    base_cell_w = w // cols
    base_cell_h = h // rows
    crop_w = max(8, base_cell_w - 2 * trim_x)
    crop_h = max(8, base_cell_h - 2 * trim_y)

    raw_frames: list[Image.Image] = []
    for r in range(rows):
        for c in range(cols):
            if len(raw_frames) >= total_cells:
                break
            x0 = round(c * w / cols) + trim_x
            y0 = round(r * h / rows) + trim_y
            x1 = min(w, x0 + crop_w)
            y1 = min(h, y0 + crop_h)
            cell = sheet.crop((x0, y0, x1, y1))
            if cell.size != (crop_w, crop_h):
                cell = cell.resize((crop_w, crop_h), Image.Resampling.LANCZOS)
            if transparent_bg:
                cell = _flood_fill_transparent(cell)
            raw_frames.append(cell)

    if len(raw_frames) < 2:
        raise ValueError("Need at least 2 frames to assemble an animated GIF.")

    frames = list(raw_frames)
    if ping_pong and len(frames) >= 3:
        frames.extend(raw_frames[-2:0:-1])

    duration_ms = max(MIN_FRAME_DURATION_MS, min(MAX_FRAME_DURATION_MS, round(1000.0 / fps)))
    effective_fps = round(1000.0 / duration_ms, 2)

    attempts = [
        (1.0, 256),
        (0.8, 192),
        (0.65, 128),
        (0.5, 96),
    ]
    gif_bytes = b""
    out_w, out_h = crop_w, crop_h
    for scale, colors in attempts:
        if scale < 1.0:
            out_w = max(32, round(crop_w * scale))
            out_h = max(32, round(crop_h * scale))
            scaled_frames = [
                frame.resize((out_w, out_h), Image.Resampling.LANCZOS)
                for frame in frames
            ]
        else:
            out_w, out_h = crop_w, crop_h
            scaled_frames = frames
        gif_bytes = _encode_gif_frames(
            scaled_frames,
            duration_ms=duration_ms,
            loop=loop,
            colors=colors,
            transparent_bg=transparent_bg,
        )
        if max_output_bytes <= 0 or len(gif_bytes) <= max_output_bytes:
            break

    return AssembledGif(
        bytes=gif_bytes,
        width=out_w,
        height=out_h,
        frame_count=len(frames),
        fps=effective_fps,
        duration_ms=duration_ms,
        cols=cols,
        rows=rows,
        ping_pong=ping_pong,
        transparent_bg=transparent_bg,
    )
