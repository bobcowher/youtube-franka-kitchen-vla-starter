# Franka Kitchen VLA — Starter Repo

Starter code for the **Franka Kitchen VLA** YouTube series: train a Vision-Language-Action (VLA) policy on top of [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) to control a 9-DOF Franka Panda arm in MuJoCo's `FrankaKitchen-v1` environment.

- **Dataset:** [robertcowher/franka-kitchen-vla-youtube-1.0](https://huggingface.co/datasets/robertcowher/franka-kitchen-vla-youtube-1.0)
- **Completed reference repo:** [bobcowher/franka-kitchen-vla2](https://github.com/bobcowher/franka-kitchen-vla2)

## Hardware Requirements

Measured on the full 5-task dataset (34,379 steps):

| Resource | Requirement | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA Ampere+ (`bfloat16`), **12 GB+ VRAM** | Uses **12.0 GiB VRAM** at `grad_accum_steps=4` (16 GB+ recommended; 12 GB GPUs can use `grad_accum_steps=8`). ~3.5 hours for 5,000 steps on an RTX 3090. |
| **RAM** | **32 GB minimum** (48–64 GB recommended) | Full 5-task frame buffer uses ~29 GB RSS. Use `--tasks microwave` below to train on 16 GB RAM. |
| **Disk** | **~30 GB free** | ~17 GB dataset, ~1 GB SmolVLM2 weights, ~7 GB Python environment, ~66 MB per checkpoint. |

## Setup

Python 3.12 is recommended (`gymnasium-robotics` tightly constrains `mujoco`).

```bash
# 1. Create and activate an environment (Python 3.12)
conda create -n franka-kitchen-vla python=3.12
conda activate franka-kitchen-vla

# 2. Install PyTorch matching your CUDA version first if your CUDA differs from requirements.txt,
#    then install the pinned dependencies:
pip install -r requirements.txt

# 3. Download the dataset from Hugging Face into dataset/
python scripts/download_dataset.py                   # all 5 tasks (~17 GB)
# Or pull a single task to start fast on 16 GB RAM:
# python scripts/download_dataset.py --tasks microwave

# 4. Pre-download SmolVLM2-500M weights into the local Hugging Face cache
python scripts/setup_smolvlm2.py
```

## What's Included vs. What We'll Build

### Included in this starter repo
| Path | Description |
| --- | --- |
| `config.py` | Pinned SmolVLM2-500M model ID, revision, dtype, and embedding dimension |
| `tasks.py` | Task definitions, prompt paraphrases, held-out eval wordings, and `sample_phrases()` |
| `gym_robotics_custom.py` | MuJoCo/Gymnasium wrappers (`RealTimeWrapper`, `HeldSetpointWrapper`, `VLAObservationWrapper`, `ArmHomeWrapper`, `CloseTaskWrapper`) |
| `scripts/download_dataset.py` | Downloads v2 dataset shards (all tasks or a `--tasks` subset) from Hugging Face |
| `scripts/setup_smolvlm2.py` | Pre-downloads SmolVLM2-500M weights |

### We'll write together in the series
- `vlm.py` — `LoRALinear` + `add_lora` from scratch, `OutputHead`, `VisionLanguageModel` (joint binning, cached vision pass, scene-only `done_head`, trainable-only checkpoints)
- `agent.py` — masked action chunk loss, class-balanced done loss, 2-group Adam + warmup/cosine LR, training loop, action-chunk rollout & eval
- `scripts/train.py` — training entrypoint
- `scripts/test.py` — single-task visual rollout CLI
- `scripts/play.py` — interactive multi-command live demo
