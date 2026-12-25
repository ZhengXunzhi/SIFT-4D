"""Interactive gallery playback and fixed-view video export with Viser."""

import threading
import time
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import viser
from PIL import Image

from .offline import write_video


def _attach(client, scene, args):
    """Keep the selected frame and render requests on the same connection."""
    world, gui = client.scene, client.gui
    world.set_background_image(np.full((8, 8, 3), 255, np.uint8))
    total = len(scene.rgb)
    start = args.time % total
    yaw, pitch = np.deg2rad([args.yaw, args.pitch])
    camera = client.camera
    camera.up_direction = (0, 0, 1)
    camera.position = scene.center + 2.5 * scene.radius * np.array(
        [np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
    )
    camera.look_at = scene.center
    camera.fov = np.deg2rad(50)
    depth = args.camera_size or 0.08 * scene.radius

    play = gui.add_checkbox("Play", False)
    frame = gui.add_slider("Frame", 0, total - 1, 1, start)
    cloud = gui.add_checkbox("Point map", True)
    trails = gui.add_checkbox("Tracks", True)
    cameras = gui.add_checkbox("Camera and path", True)
    point = gui.add_slider(
        "Point size",
        args.point_size / 4,
        args.point_size * 5,
        args.point_size / 10,
        args.point_size,
    )
    glyph = gui.add_slider("Frustum depth", 0.1 * depth, 5 * depth, 0.05 * depth, depth)
    preview = gui.add_button("Save preview")
    export = gui.add_button("Export full video", color="green")
    status = gui.add_text(
        "Status", initial_value="Drag to orbit. Keep tab visible.", disabled=True
    )
    image = gui.add_image(scene.rgb[start], label="Input RGB")
    controls = (play, frame, cloud, trails, cameras, point, glyph, preview, export)

    def lines(name, points, colors, width):
        return world.add_line_segments(
            name,
            points,
            colors,
            thickness=width,
            thickness_units="screen",
            visible=False,
        )

    # Preload each frame once. Playback changes visibility instead of sending
    # a new point cloud on every tick.
    clouds, paths, history, segments = [], {}, {}, {}
    centers = scene.centers
    colors = np.repeat(scene.line_colors[:, None, :], 2, axis=1)
    with client.atomic():
        for i, points in enumerate(scene.points):
            valid = np.isfinite(points).all(axis=-1)
            clouds.append(
                world.add_point_cloud(
                    f"/maps/{i}",
                    points[valid],
                    scene.colors[i][valid],
                    point_size=point.value,
                    point_shading="flat",
                    visible=(i == start),
                )
            )
            if args.camera_history and i % args.camera_history == 0:
                history[i] = lines(
                    f"/history/{i}", scene.frustum(i, depth), (188, 201, 205), 1.0
                )
            if i:
                paths[i] = lines(
                    f"/path/{i}", centers[i - 1 : i + 1][None], (48, 142, 162), 1.5
                )
                if len(colors):
                    edges = scene.tracks[i - 1 : i + 1].swapaxes(0, 1)
                    segments[i] = lines(f"/tracks/{i}", edges, colors, args.line_width)
        active = lines("/camera", scene.frustum(start, depth), (0, 155, 190), 2.0)
    lock = threading.RLock()
    busy = False

    def show(i):
        first = max(1, i - args.trail_length + 1) if args.trail_length else 1
        with client.atomic():
            for j, node in enumerate(clouds):
                node.visible = cloud.value and j == i
            for j, node in segments.items():
                node.visible = trails.value and first <= j <= i
            for j, node in paths.items():
                node.visible = cameras.value and j <= i
            for j, node in history.items():
                node.visible = cameras.value and j < i
            active.points = scene.frustum(i, glyph.value)
            active.visible = cameras.value
            image.image = scene.rgb[i]
        client.flush()

    def refresh(_):
        with lock:
            if not busy:
                show(frame.value)

    for control in (frame, cloud, trails, cameras):
        control.on_update(refresh)

    @point.on_update
    def resize_points(_):
        with client.atomic():
            for node in clouds:
                node.point_size = point.value

    @glyph.on_update
    def resize_camera(event):
        for j, node in history.items():
            node.points = scene.frustum(j, glyph.value)
        refresh(event)

    def save(video):
        nonlocal busy
        with lock:
            if busy:
                return
            busy = True
            play.value = False
            for control in controls:
                control.disabled = True
        try:
            args.export_dir.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(dir=args.export_dir, prefix="view-"))
            view = {
                "position": np.array(camera.position),
                "wxyz": np.array(camera.wxyz),
                "fov": float(camera.fov),
            }

            def render(i):
                show(i)
                pixels = client.get_render(
                    height=args.export_height,
                    width=args.export_width,
                    transport_format="png",
                    timeout=90,
                    **view,
                )
                # Viser returns transparent margins when the canvas and export
                # have different aspect ratios. Composite before dropping alpha.
                rgba = Image.fromarray(pixels)
                canvas = Image.new("RGB", rgba.size, "white")
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                return np.asarray(canvas)

            if video:

                def frames():
                    for i in range(total):
                        status.value = f"Rendering {i + 1}/{total}"
                        yield render(i)

                write_video(folder / "tracks.mp4", frames(), args.fps)
                write_video(folder / "input.mp4", scene.rgb, args.fps)
            else:
                Image.fromarray(render(frame.value)).save(folder / "preview.png")
            status.value = f"Saved {folder.name}"
            print(f"Saved {folder}", flush=True)
        except Exception as exc:
            status.value = f"Export failed: {exc}"
            raise
        finally:
            with lock:
                busy = False
                for control in controls:
                    control.disabled = False
                show(frame.value)

    preview.on_click(lambda _: save(False))
    export.on_click(lambda _: save(True))

    def tick():
        with lock:
            if play.value and not busy:
                frame.value = (frame.value + 1) % total
                show(frame.value)

    show(start)
    return tick


def serve(scene, args):
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="SIFT-4D")
    server.scene.world_axes.visible = False
    server.gui.configure_theme(
        control_layout="floating", show_logo=False, show_share_button=False
    )
    clients = {}

    @server.on_client_connect
    def connect(client):
        clients[client.client_id] = _attach(client, scene, args)

    @server.on_client_disconnect
    def disconnect(client):
        clients.pop(client.client_id, None)

    try:
        while True:
            start = time.monotonic()
            for tick in list(clients.values()):
                tick()
            time.sleep(max(0, 1 / args.fps - (time.monotonic() - start)))
    except KeyboardInterrupt:
        server.stop()
