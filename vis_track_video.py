"""View SIFT-4D point maps, trajectories and cameras or export two matching videos."""

import argparse
from pathlib import Path

from visualization.scene import load_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-path",
        "--result_path",
        type=Path,
        required=True,
        help="NPZ from demo.py or a native gallery prediction",
    )
    parser.add_argument("--export-dir", type=Path, default=Path("results/gallery"))
    parser.add_argument(
        "--headless", action="store_true", help="Render two MP4s on CPU"
    )
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument(
        "--time",
        type=int,
        default=-1,
        help="Initial viewer frame, -1 starts at the end",
    )
    parser.add_argument("--export-width", type=int, default=1280)
    parser.add_argument("--export-height", type=int, default=720)
    parser.add_argument(
        "--yaw", type=float, default=25, help="External viewpoint in degrees"
    )
    parser.add_argument("--pitch", type=float, default=12)
    parser.add_argument("--cloud-step", type=int, default=1)
    parser.add_argument(
        "--point-size", type=float, help="Point diameter in scene units"
    )
    parser.add_argument("--track-step", type=int, default=1)
    parser.add_argument(
        "--max-tracks", type=int, default=1000, help="0 draws all eligible queries"
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.025,
        help="Minimum 3D track diameter in model units. 0 disables filtering",
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="First-frame query rectangle, exclusive upper bounds",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trail-length", type=int, default=12, help="0 displays the entire history"
    )
    parser.add_argument("--line-width", type=float, default=1)
    parser.add_argument(
        "--camera-size", type=float, default=0, help="Frustum depth, 0 fits the scene"
    )
    parser.add_argument(
        "--camera-history", type=int, default=0, help="Show every Nth past frustum"
    )
    args = parser.parse_args()
    if min(args.export_width, args.export_height, args.fps, args.line_width) <= 0 or (
        args.point_size is not None and args.point_size <= 0
    ):
        parser.error("Use positive dimensions, FPS, point size and line width.")
    if min(args.trail_length, args.camera_size, args.camera_history) < 0:
        parser.error("Camera and trail settings must be nonnegative.")
    scene = load_scene(
        args.result_path,
        args.cloud_step,
        args.max_tracks,
        args.motion_threshold,
        args.seed,
        args.roi,
        args.track_step,
    )
    if not -1 <= args.time < len(scene.rgb):
        parser.error("Initial frame outside the clip.")
    if args.point_size is None:
        args.point_size = 1.8 * scene.radius / max(scene.points.shape[1:3])
    print(
        f"{len(scene.rgb)} frames, {scene.tracks.shape[1]} selected tracks", flush=True
    )
    if args.headless:
        from visualization.offline import export

        export(
            scene,
            args.export_dir,
            width=args.export_width,
            height=args.export_height,
            fps=args.fps,
            yaw=args.yaw,
            pitch=args.pitch,
            trail=args.trail_length,
            point_size=args.point_size,
            line_width=args.line_width,
            camera_history=args.camera_history,
            camera_size=args.camera_size,
        )
        print(f"Saved input.mp4 and tracks.mp4 in {args.export_dir}")
    else:
        from visualization.viewer import serve

        serve(scene, args)


if __name__ == "__main__":
    main()
