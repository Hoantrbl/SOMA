<h1 align="center">SOMA</h1>

<p align="center">
  <strong>Spatial Memory for Out-of-Vision Manipulation in Vision-Language-Action</strong><br>
  ICML 2026
</p>

<p align="center">
  Pengteng Li<sup>1,2</sup> · Weiyu Guo<sup>1,2</sup> · He Zhang<sup>1,2</sup> · Tiefu Cai<sup>1,2</sup><br>
  Xiao He<sup>2</sup> · Yandong Guo<sup>2,✉</sup> · Hui Xiong<sup>1,3,✉</sup>
</p>

<p align="center">
  <sup>1</sup> Thrust of Artificial Intelligence, The Hong Kong University of Science and Technology (Guangzhou), China<br>
  <sup>2</sup> AI<sup>2</sup> Robotics<br>
  <sup>3</sup> Department of Computer Science and Engineering, The Hong Kong University of Science and Technology, Hong Kong SAR, China<br>
  <sub>✉ Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/li26ay.html">Paper</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#robocasa-walkthrough">RoboCasa walkthrough</a> ·
  <a href="#code-map">Code map</a> ·
  <a href="IMPLEMENTATION.md">Implementation notes</a>
</p>

[![SOMA builds a spatial memory from a head scan, updates it during manipulation, and retrieves information about the pink cup to place it in the basket.](assets/framework.png)](assets/framework.png)

**How SOMA works.** A robot can lose sight of the pink cup as it reaches for it. SOMA builds a spatial memory during an initial scan, updates it as the scene changes, and retrieves object features and locations to guide the GR00T policy even when the cup is out of view.

## Installation

Use a Linux machine with an NVIDIA GPU, a CUDA toolkit compatible with PyTorch 2.5.1 and Python 3.10. Run commands from the repository root.

```bash
git clone --recurse-submodules https://github.com/Hoantrbl/SOMA.git
cd SOMA
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel setuptools packaging ninja
python -m pip install -e './vggt' -e '.[base]'
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

For an existing clone, run `git submodule update --init --recursive`. VGGT is installed in editable mode. PyTorch Hub loads DINOv3 from the pinned local checkout.

## Data and weights

Datasets, pretrained weights, fine-tuned checkpoints and simulators are separate downloads.

Use the [GR00T simulation dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim) in LeRobot format. Keep each task's original metadata, videos and episode files. Obtain [GR00T N1.5](https://huggingface.co/nvidia/GR00T-N1.5-3B), [VGGT-1B](https://huggingface.co/facebook/VGGT-1B), [DINOv3 ViT-S+](https://github.com/facebookresearch/dinov3) and [YOLO-World](https://github.com/ultralytics/ultralytics) under their respective terms.

```text
data/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/
  gr1_arms_waist.CupToDrawer/{data,meta,videos}/
checkpoint/
  GR00T-N1.5-3B/
  VGGT-1B/
  yolov8x-worldv2.pt
  dinov3_vits16plus.pth
```

The two directories below default to locations in this checkout. Change them to use external storage. Point the DINOv3 variable at the actual ViT-S+ checkpoint file. If omitted, DINOv3 uses its upstream weight loader.

```bash
export SOMA_DATA="$PWD/data"
export SOMA_WEIGHTS="$PWD/checkpoint"
export SOMA_DINO_WEIGHTS="$SOMA_WEIGHTS/dinov3_vits16plus.pth"
TASK="$SOMA_DATA/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_arms_waist.CupToDrawer"
```

## RoboCasa walkthrough

### 1. Build spatial memory

```bash
python prior_setting/preprocess_all_prior_robocasa_multi.py --dataset-path "$TASK" --sampling-interval 20
test -s "$TASK/meta/scene_understanding_memory_traj_sampled_20_mapped.pkl"
```

Use the same `--sampling-interval` for preprocessing and training. Table 11 reports the best average at 20. Preprocessing writes the pickle into the task's metadata directory and replaces any existing cache with that filename. Only load trusted caches. Omitting the task argument processes the [24 configured tasks](gr00t/soma_paths.py).

### 2. Fine-tune

Start with one task and adjust the batch size to fit available GPU memory.

```bash
bash finetune_robocasa.sh --dataset-path "$TASK" --num-gpus 1 --batch-size 1 \
  --few-shot-num 0 --output-dir ./checkpoints/cup --max-steps 100 --save-steps 100
```

This short run checks the workflow. For the default multi-task configuration, prepare all 24 caches and run `bash finetune_robocasa.sh`. The reference configuration uses 60 samples **per GPU**, 32 GPUs and 30,000 steps. The launcher starts workers on one node. For a multi-node job use an external launcher, for example on each of four 8-GPU nodes with the appropriate rank and rendezvous address set by the scheduler.

```bash
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  scripts/soma_finetune.py --num-gpus 32 --batch-size 60 --few-shot-num 0
```

RoboCasa defaults to 300 randomly selected episodes per task. Set `--few-shot-num` to 30, 100, 300 or 0 (full). The launcher respects `CUDA_VISIBLE_DEVICES`. Logging defaults to TensorBoard. To use W&B, configure credentials outside the repository and pass `--report-to wandb`.

### 3. Evaluate in simulation

Start one local policy server per simulation client. Replace the checkpoint path with a trained checkpoint containing the experiment metadata.

```bash
python scripts/inference_service.py --server --model-path ./checkpoints/cup/checkpoint-100
```

In another terminal, use an environment with the GR00T-compatible RoboCasa and robosuite packages, assets and task registrations. The client imports `robocasa.utils.gym_utils.GrootRoboCasaEnv`.

```bash
python scripts/simulation_service.py --client --host 127.0.0.1 --n_envs 1 --n_episodes 2 \
  --env_name gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env
```

The simulation client calls `get_action_prior` with per-environment episode lengths. The generic `get_action` endpoint bypasses online memory. Keep the service on a trusted local machine. It deserializes Python objects and must not be exposed to untrusted clients.

## Other experiments

| Dataset | Preprocessing under `prior_setting/` | Training under `scripts/` |
| --- | --- | --- |
| Bridge | `preprocess_all_prior_simpler_bridge.py` | `soma_finetune_simpler_bridge.py` |
| Fractal | `preprocess_all_prior_simpler_fractal.py` | `soma_finetune_simpler_fractal.py` |
| Real-world recordings | `preprocess_all_prior_realworld.py` | `soma_finetune_realworld.py` |

Use `--help` for each script's configuration. Check the camera keys, state and action layout against [the data configurations](gr00t/experiment/data_config.py) before using custom recordings.

### Real-world recordings

The default task discovery pattern is `$SOMA_DATA/outofvision/task*-lerobot`. Supply a separate scan for each episode at `videos_overview/chunk-XXX/observation.images.ego_view/episode_XXXXXX_overview.mp4` under the task. Keep the manipulation video under the usual LeRobot video path. Rebuild caches made by earlier preprocessing before training.

```bash
python prior_setting/preprocess_all_prior_realworld.py --sampling-interval 20
python scripts/soma_finetune_realworld.py --num-gpus 1 --batch-size 1 --sampling-interval 20
```

For online memory, call `RobotInferenceClient.get_action_prior` with the normal observation dictionary plus `current_lengths` (one counter per environment, zero on reset). At reset, `overview_frames` can supply a list of sampled RGB scan sequences, one per environment, each shaped `[T,H,W,3]` with uint8 pixels. Without a scan the first observation initializes the bank. The robot controller must supply the target-visibility decision and head trajectory.

### Ablations

Use separate output directories. The training option `--ablation` supports `full`, `no_update`, `no_geometry`, `no_appearance`, `similarity_only` and `gate_only`. These are model-side controls using a common cache. They replace preprocessing variants that could overwrite the full cache. The choice is saved in the checkpoint.

## Code map

| Stage | Entry point | Purpose |
| --- | --- | --- |
| Prepare memory | [RoboCasa preprocessing](prior_setting/preprocess_all_prior_robocasa_multi.py) | Extract object features and 3D boxes, then map sampled observations back to trajectory steps. |
| Load data | [LeRobotPriorDatasetV2](gr00t/data/dataset.py) | Read LeRobot episodes and their cached memory. |
| Train | [Fine-tuning](scripts/soma_finetune.py) · [SOMA](gr00t/model/soma.py) | Fuse spatial features with the backbone before action prediction. |
| Evaluate | [Policy](gr00t/model/policy.py) · [SOMAInfer](gr00t/model/soma_infer.py) | Compute memory online and predict actions. |

Use `from gr00t.model import SOMA, SOMAInfer`. The package name preserves the upstream GR00T layout. See [implementation notes](IMPLEMENTATION.md) for paper settings, checkpoint compatibility and remaining validation limits.

During training, each step is paired with cached observations. During RoboCasa evaluation, the policy maintains a separate memory for each parallel environment and resets it at the start of each episode.

## Checks and attribution

Run `python -m unittest discover -s tests -v` after installing dependencies. CPU tests cover matching, gradients, padding, memory resets, small DiT rollouts and synthetic checkpoint round-trips. These checks do not run CUDA training or a simulator.

Based on [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T). SOMA modifies the dataset, training, model and evaluation code to support spatial memory. See the [project license](LICENSE) and [upstream license](licenses/Isaac-GR00T.txt). Third-party repositories, assets and weights retain their own terms.

## Citation

If you use SOMA in your research, please cite our [ICML 2026 paper](https://proceedings.mlr.press/v306/li26ay.html).

```bibtex
@inproceedings{pmlr-v306-li26ay,
  title     = {Spatial Memory for Out-of-Vision Manipulation in Vision-Language-Action},
  author    = {Li, Pengteng and Guo, Weiyu and Zhang, He and Cai, Tiefu and He, Xiao and Guo, Yandong and Xiong, Hui},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {67119--67142},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/li26ay.html}
}
```
