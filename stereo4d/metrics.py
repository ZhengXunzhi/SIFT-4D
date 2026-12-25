"""Clip-wise Stereo4D position and displacement metrics."""

import numpy as np

# Keys preserve the original evaluator's labels. Values are in metres.
THRESHOLDS = {"1": 0.1, "2": 0.3, "4": 0.5, "8": 1.0}


def sample_tracks(tracks, window):
    """Gather the first-frame queries at every time before copying to CPU."""
    import torch

    if (
        tracks.ndim != 4
        or tracks.shape[0] != len(window.paths)
        or tracks.shape[-1] != 3
    ):
        raise ValueError("Expected dense tracks of shape [T, H, W, 3]")
    height, width = tracks.shape[1:3]
    w0, h0 = window.size
    x, y = np.floor(window.uv * [width / w0, height / h0]).astype(np.int64).T
    if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
        raise ValueError("Reference queries outside the prediction grid")
    x = torch.as_tensor(x, device=tracks.device)
    y = torch.as_tensor(y, device=tracks.device)
    return tracks[:, y, x, :].detach().float().cpu().numpy()


def _positions(errors):
    distances = np.linalg.norm(errors, axis=-1)
    if not np.isfinite(distances).all():
        raise FloatingPointError("Non-finite position errors")
    fractions = {k: float(np.mean(distances <= m)) for k, m in THRESHOLDS.items()}
    return {
        "apd": float(np.mean(list(fractions.values()))),
        "epe": float(distances.mean()),
        "fractions": fractions,
        "num_entries": int(distances.size),
    }


def score_tracks(pred, gt, motion):
    """Score sparse [T, N, 3] tracks. Only the reference defines validity."""
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    motion = np.asarray(motion, dtype=bool)
    if gt.ndim != 3 or len(gt) < 2 or gt.shape[-1] != 3:
        raise ValueError("Expected [T, N, 3] ground truth with two or more frames")
    if pred.shape != gt.shape or motion.shape != (gt.shape[1],):
        raise ValueError("Expected matching [T, N, 3] tracks and [N] motion labels")
    valid = np.isfinite(gt).all(axis=-1)
    dynamic = valid & motion[None, :]
    if not valid[0].all() or not dynamic[1:].any():
        raise ValueError(
            "Expected valid first-frame queries with later dynamic observations"
        )
    if not np.isfinite(pred[valid]).all():
        raise FloatingPointError(
            "Non-finite prediction at a valid reference observation"
        )

    def median_radius(points):
        radii = np.maximum(np.linalg.norm(points[valid], axis=-1), 1e-12)
        return float(np.median(radii))

    # Both subsets share this scale. No rotation or translation is fitted.
    scale = median_radius(gt) / median_radius(pred)
    aligned = pred * scale
    mask = dynamic[1:]
    gt_delta = (gt[1:] - gt[:1])[mask]
    pred_delta = (aligned[1:] - aligned[:1])[mask]
    return {
        "global_scale": scale,
        "num_query_tracks": int(motion.size),
        "num_motion_tracks": int(motion.sum()),
        "all": _positions(aligned[valid] - gt[valid]),
        "motion": _positions(aligned[dynamic] - gt[dynamic]),
        "motion_displacement_epe": float(
            np.linalg.norm(pred_delta - gt_delta, axis=-1).mean()
        ),
        "zero_motion_displacement_epe": float(np.linalg.norm(gt_delta, axis=-1).mean()),
    }


def summarize(records):
    """Average over windows with equal weight, regardless of track count."""
    if not records:
        raise ValueError("No clips to summarize")

    def positions(key):
        return {
            "apd": float(np.mean([r[key]["apd"] for r in records])),
            "epe": float(np.mean([r[key]["epe"] for r in records])),
            "num_clips": len(records),
        }

    pred = np.array([r["motion_displacement_epe"] for r in records], dtype=np.float64)
    zero = np.array(
        [r["zero_motion_displacement_epe"] for r in records], dtype=np.float64
    )
    if not np.isfinite(pred).all() or not np.isfinite(zero).all():
        raise FloatingPointError("Non-finite displacement metrics")
    error, baseline = float(pred.mean()), float(zero.mean())
    return {
        "all_clips_all_tracks": positions("all"),
        "motion_clips_motion_tracks": positions("motion"),
        "motion_displacement": {
            "motion_displacement_epe": error,
            "zero_motion_displacement_epe": baseline,
            "relative_gain_over_zero": 1.0 - error / baseline
            if baseline > 1e-8
            else None,
            "num_clips_better_than_zero": int((pred < zero).sum()),
            "num_clips": len(records),
        },
    }
