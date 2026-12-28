<div align="center">
<h1>SIFT-4D: Learning Selective Transfer for Feed-forward 4D Reconstruction and Tracking in Real-world Videos</h1>

[Xunzhi Zheng](mailto:xzhengba@connect.ust.hk), [Dan Xu](https://www.danxurgb.net/)

**The Hong Kong University of Science and Technology**

<p align="center">
  <a href="https://zhengxunzhi.github.io/sift4d/"><img src="docs/project.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.40950"><img src="docs/paper.svg" alt="arXiv 2612.40950"></a>
  <a href="https://zhengxunzhi.github.io/sift4d/#explore"><img src="docs/viewer.svg" alt="Interactive Viewer"></a>
</p>

<a href="https://zhengxunzhi.github.io/sift4d/#explore"><img src="docs/demo.gif" width="560" alt="Rotate the 3D reconstruction in the interactive viewer. Preview of a toy train with motion tracks and depth."></a>

</div>

![SIFT-4D training pipeline showing motion-aware filtering, selective transfer and 4D predictions](docs/pipeline.webp)

## TODO

- [x] Release inference code and checkpoint.
- [ ] Release evaluation benchmark.
- [ ] Release training code.

## Setup

```bash
unzip SIFT-4D-GitHub.zip
# Or use git clone https://github.com/ZhengXunzhi/SIFT-4D.git
cd SIFT-4D

conda create -n sift4d python=3.10 pip -y
conda activate sift4d

python -m pip install --upgrade pip typing_extensions
python -m pip install torch==2.5.1+cu121 xformers==0.0.29.post1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt -r requirements-vis.txt decord==0.6.0
mkdir -p checkpoints
```

## Inference

[Checkpoint download](https://huggingface.co/Sychnajksdf/SIFT-4D/resolve/main/sift4d.safetensors?download=true)

Place the weights at `checkpoints/sift4d.safetensors`.

Run SIFT-4D on 32 frames of the dog video. The output file contains depth maps, 3D point maps, tracks, camera poses and intrinsics.

```bash
python demo.py --input examples/dog/input.mp4 --frames 32 \
  --checkpoint checkpoints/sift4d.safetensors --output results/dog.npz
```

To try another clip, replace `dog` in both commands with `hockey`, `dance-twirl` or `bmx-trees`.

## Visualization

Load the saved predictions in Viser to explore the point maps, 3D trajectories and camera motion.

```bash
python vis_track_video.py --result-path results/dog.npz \
  --yaw -6 --pitch 1 --max-tracks 220 --time 16
```
