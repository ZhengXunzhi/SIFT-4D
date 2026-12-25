"""Headless CPU rendering and MP4 export. No browser or OpenGL needed."""

import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def write_video(path: Path, frames, fps: float) -> None:
    """Stream equal-sized RGB images to FFmpeg without saving temporary frames."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()

    frames = iter(frames)
    first = np.asarray(next(frames))
    h, w = first.shape[:2]
    command = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo"]
    command += ["-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    # The YUV 4:2:0 encoder needs even dimensions. Pad odd source sizes.
    command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264"]
    command += [
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in itertools.chain([first], frames):
            rgb = np.asarray(frame)
            if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected equally sized uint8 RGB frames")
            encoder.stdin.write(rgb.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def _view(scene, frusta, size, yaw, pitch):
    """Fit one perspective view to the clip, including the entire camera path."""
    a, b = np.deg2rad([yaw, pitch])
    right = [np.cos(a), np.sin(a), 0]
    front = [-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b)]
    basis = np.array([right, np.cross(front, right), front], dtype=np.float32).T
    # Move back when a long camera path would pass behind the observer.
    camera_depths = (frusta - scene.center) @ basis[:, 2]
    distance = max(2.5 * scene.radius, scene.radius - camera_depths.min())

    def project(xyz):
        with np.errstate(invalid="ignore"):
            view = (xyz - scene.center) @ basis
            view[..., 2] += distance
            view[view[..., 2] < 0.02 * distance] = np.nan
            view[..., :2] /= view[..., 2:3]
        return view

    step = max(1, min(scene.points.shape[1:3]) // 64)
    sample = project(scene.points[:, ::step, ::step]).reshape(-1, 3)
    xy = sample[np.isfinite(sample).all(axis=1), :2]
    if len(xy) == 0:
        raise ValueError("No finite point samples in front of the viewer")
    low, high = np.quantile(xy, [0.002, 0.998], axis=0)
    cameras = project(frusta).reshape(-1, 3)[:, :2]
    low = np.minimum(low, np.nanmin(cameras, axis=0))
    high = np.maximum(high, np.nanmax(cameras, axis=0))
    focal = 0.9 * np.min(size / np.maximum(high - low, 1e-6))
    offset = (size - focal * (high + low)) * 0.5

    def screen(xyz):
        view = project(xyz)
        view[..., :2] = view[..., :2] * focal + offset
        return view

    return screen, focal


def _cloud(view, colors, size, diameter):
    """Splat RGB samples. Smaller depth ranks win at overlapping pixels."""
    w, h = size
    valid = np.isfinite(view).all(axis=-1)
    valid &= (view[..., :2] >= 0).all(axis=-1) & (view[..., :2] < size).all(axis=-1)
    xyz = view[valid]
    order = xyz[:, 2].argsort()
    x, y = xyz[order, :2].astype(np.int32).T
    # Minimise pinholes when only every second or third sample was loaded.
    r = max(1, round(0.55 * min(h / view.shape[0], w / view.shape[1])))
    if len(order):
        r = max(r, round(diameter / (2 * np.median(xyz[:, 2]))))
    r = min(10, r)
    ranks = np.full((h + 2 * r, w + 2 * r), len(order), np.int32)
    indices = np.arange(len(order), dtype=np.int32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= (r + 0.4) ** 2:
                np.minimum.at(ranks, (y + r + dy, x + r + dx), indices)
    palette = np.vstack([colors[valid][order], np.full((1, 3), 255, np.uint8)])
    return Image.fromarray(palette[ranks[r:-r, r:-r]])


def export(
    scene,
    output: Path,
    *,
    width=1280,
    height=720,
    fps=10,
    yaw=25,
    pitch=12,
    trail=12,
    point_size=0.0055,
    line_width=1,
    camera_history=0,
    camera_size=0,
):
    """Export synchronized RGB and 3D clips from a fixed external viewpoint."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    size = np.array([width, height])
    total = len(scene.rgb)
    depth = camera_size or 0.08 * scene.radius
    frusta = np.stack([scene.frustum(i, depth) for i in range(total)])
    screen, focal = _view(scene, frusta, size, yaw, pitch)

    # Draw trajectories and camera glyphs at double resolution for smooth edges.
    cameras = 2 * screen(frusta)[..., :2]
    path = 2 * screen(scene.centers)[:, :2]
    tracks = 2 * screen(scene.tracks)[..., :2]
    colors = [tuple(map(int, color)) for color in scene.line_colors]
    stroke = max(1, round(2 * line_width))

    def frames():
        for i, points in enumerate(scene.points):
            cloud = _cloud(screen(points), scene.colors[i], size, point_size * focal)
            overlay = Image.new("RGBA", (2 * width, 2 * height))
            draw = ImageDraw.Draw(overlay)
            first = max(0, i - trail) if trail else 0
            for line, color in zip(tracks[first : i + 1].swapaxes(0, 1), colors):
                if np.isfinite(line).all():
                    draw.line(line.ravel().tolist(), fill=color, width=stroke)
                else:
                    # Never join two visible segments across the observer plane.
                    for a, b in itertools.pairwise(line):
                        if np.isfinite([a, b]).all():
                            draw.line([tuple(a), tuple(b)], fill=color, width=stroke)
            if camera_history:
                for previous in range(0, i, camera_history):
                    for edge in cameras[previous]:
                        draw.line(edge.ravel().tolist(), fill=(188, 201, 205), width=2)
            draw.line(path[: i + 1].ravel().tolist(), fill=(48, 142, 162), width=3)
            for edge in cameras[i]:
                draw.line(edge.ravel().tolist(), fill=(0, 155, 190), width=4)
            overlay = overlay.resize(cloud.size, Image.Resampling.LANCZOS)
            cloud.paste(overlay, mask=overlay.getchannel("A"))
            yield np.asarray(cloud)

    write_video(output / "tracks.mp4", frames(), fps)
    write_video(output / "input.mp4", scene.rgb, fps)
