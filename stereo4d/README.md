# Stereo4D evaluation

The evaluator uses your own local inputs. Supply one 24-frame window per
source video in a CSV with columns `clip_id,start_frame,frame_step,num_frames,manual_group`.
Use original zero-based frame IDs, a step of 1 and a length of 24.

| Directory | Required files |
| --- | --- |
| `data/test` | `<clip_id>/<clip_id>.npz` with Stereo4D timestamps, camera poses and track observations |
| `data/labels` | `<clip_id>/motion_tracks.npz` with `frame_ids` and original `motion_track_ids` |
| `data/rgb` | `<clip_id>/frames/00000.jpg` through `00023.jpg` in window order |

Run from the repository root with the inference dependencies installed.

```bash
python evaluate.py --checkpoint checkpoints/sift4d.safetensors \
  --manifest data/windows.csv --stereo4d-root data/test \
  --annotation-root data/labels --frames-root data/rgb
```

Results are written to `results/stereo4d/`. All and dynamic tracks share one
median scale per window. Each window contributes equally to the final scores.
