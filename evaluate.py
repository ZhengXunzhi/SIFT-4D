"""Evaluate one SIFT-4D checkpoint on local Stereo4D windows."""

import argparse
import json
from pathlib import Path

from stereo4d.data import load_window, read_manifest
from stereo4d.metrics import sample_tracks, score_tracks, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--stereo4d-root",
        required=True,
        type=Path,
        help="Test directory containing <clip_id>/<clip_id>.npz",
    )
    parser.add_argument(
        "--annotation-root",
        required=True,
        type=Path,
        help="Directory containing <clip_id>/motion_tracks.npz",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        help="Directory containing <clip_id>/frames/ (default: annotation root)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Local CSV specifying 24-frame windows",
    )
    parser.add_argument("--output", type=Path, default=Path("results/stereo4d"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = read_manifest(args.manifest)

    from sift4d import load_images, load_model, predict

    model = load_model(args.checkpoint, args.device)
    records = []
    for index, row in enumerate(rows, 1):
        window = load_window(
            args.stereo4d_root, args.annotation_root, row, args.frames_root
        )
        images = load_images(window.paths, size=504)
        tracks = predict(model, images, estimate_camera=False)["tracks"]
        sparse = sample_tracks(tracks, window)
        del tracks, images
        result = score_tracks(sparse, window.gt, window.motion)
        records.append({**row, **result})
        print(
            f"[{index}/{len(rows)}] {row['clip_id']} "
            f"APD {100 * result['all']['apd']:.2f}%  "
            f"EPE {result['all']['epe']:.4f}  "
            f"dynamic EPE {result['motion']['epe']:.4f}",
            flush=True,
        )

    summary = summarize(records)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in (("per_scene.json", records), ("summary.json", summary)):
        (args.output / filename).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
