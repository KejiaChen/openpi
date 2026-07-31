# OpenPI LoRA Server Training

This document records the workflow we used to move OpenPI pi0.5 LoRA training from the local machine to the GPU server, build the Docker image, run multi-GPU training, and copy checkpoints back for local evaluation.

The same Docker workflow works for both remote/public LeRobot datasets such as LIBERO and local/custom LeRobot datasets such as CRISP. The main differences are dataset preparation, norm stats, and the `TRAIN_ARGS` config name.

The current target setup is:

- Local machine: `/home/tp2/Documents/openpi`
- Server repo path: `~/openpi`
- Server user: `kejia`
- Server host: `kifabrik-server`
- Server GPUs: NVIDIA A40, 48 GB each
- Server driver checked: `535.183.01`, CUDA shown by `nvidia-smi`: `12.2`
- Docker image base: Ubuntu 22.04 + CUDA 12.2 runtime
- Docker commands are run without `sudo`

Configs used here:

```text
CRISP:  pi05_crisp_low_mem_finetune
LIBERO: pi05_libero_low_mem_finetune
```

Current preferred CRISP server run:

```text
4 GPUs
batch-size=128
fsdp-devices=1
wandb enabled
exp-name=crisp_lora_4gpu_b128_dp_wandb
```

Previously tested LIBERO server run:

```text
2 GPUs
batch-size=64
fsdp-devices=2
wandb enabled
exp-name=my_lora_test_2gpu_b64_wandb
```

## 1. Server Checks

On the server:

```bash
nvidia-smi
docker --version
docker compose version
docker run --rm --gpus all nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04 nvidia-smi
```

The server driver must support CUDA 12.2. Driver 535+ is expected to work.

Run the following commands from the OpenPI repo root:

```bash
cd ~/openpi
```

The commands explicitly pass `PWD="$PWD"` because `scripts/docker/compose.yml` mounts the repo with:

```yaml
- $PWD:/app
```

## 2. Prepare Datasets And Norm Stats

### 2.1 CRISP Local Dataset

CRISP is a local/custom LeRobot dataset, so it must be merged locally, copied to the server, and used through `HF_LEROBOT_HOME`.

Assuming datasets have been already collected by CRISP in path ```/home/tp2/Documents/CRISP/dataset/local```, they should be merged into one dataset first.
```bash
env -u LD_LIBRARY_PATH   OPENPI_DATA_HOME=/home/tp2/Documents/openpi/.openpi_cache   uv run scripts/merge_crisp_lerobot_datasets.py --overwrite
```
Variables like ```DEFAULT_SOURCE_DATASET_ROOT```, ```DEFAULT_SOURCE_REPOS``` should be specified in [merge_crisp_lerobot_datasets](scripts/merge_crisp_lerobot_datasets.py).

Then compute statistics
```bash
env -u LD_LIBRARY_PATH   HF_LEROBOT_HOME=/home/tp2/Documents/openpi/datasets/crisp   OPENPI_DATA_HOME=/home/tp2/Documents/openpi/.openpi_cache   uv run scripts/compute_norm_stats.py --config-name pi05_crisp_low_mem_finetune
```
This will save statistics in ```assets```.

### 2.2 LIBERO Remote Dataset

LIBERO uses the remote Hugging Face LeRobot repo:

```text
physical-intelligence/libero
```

For LIBERO, do not run the CRISP merge script and do not upload `datasets/crisp`. If the LIBERO norm stats already exist in `assets/pi05_libero_low_mem_finetune/physical-intelligence/libero`, just sync them with the repo. If they are missing, compute them with:

```bash
env -u LD_LIBRARY_PATH \
  OPENPI_DATA_HOME=/home/tp2/Documents/openpi/.openpi_cache \
  uv run scripts/compute_norm_stats.py --config-name pi05_libero_low_mem_finetune
```

## 3. Transfer to Server

### 3.1 Create a Minimal Bundle

From the local OpenPI repo:

```bash
cd /home/tp2/Documents/openpi
scripts/docker/make_train_bundle.sh /tmp/openpi_train_bundle.tar.gz
```

The bundle includes source/config needed for training and the existing LIBERO assets:

```text
pyproject.toml
uv.lock
src/openpi
packages/openpi-client
scripts/train.py
scripts/compute_norm_stats.py
scripts/docker/*
assets/pi05_libero_low_mem_finetune/physical-intelligence/libero/norm_stats.json
```

The bundle is intentionally lightweight. CRISP datasets and CRISP norm stats are synced separately below because local robot datasets are larger and change more often. LIBERO downloads the dataset from Hugging Face and only needs its local norm stats asset.

It excludes large runtime directories:

```text
.venv
.openpi_cache
.hf_cache
checkpoints
data
.git
```

### 3.2 Upload And Unpack

From the local machine:

```bash
scp /tmp/openpi_train_bundle.tar.gz kejia@kifabrik-server:~/
```

On the server:

```bash
cd ~
tar -xzf openpi_train_bundle.tar.gz
cd ~/openpi
mkdir -p .openpi_cache .hf_cache .wandb_cache checkpoints
```

Confirm the relevant norm stats are present:

```bash
ls -lh assets/pi05_crisp_low_mem_finetune/panda_pick_square_place_plate_50/norm_stats.json
ls -lh assets/pi05_libero_low_mem_finetune/physical-intelligence/libero/norm_stats.json
```

### 3.3 Incremental Sync

After the first upload, use `rsync` for updates.

Update the existing files from the local machine:

```bash
rsync -azP --delete \
  --no-owner --no-group --no-perms --omit-dir-times \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='.openpi_cache/' \
  --exclude='.hf_cache/' \
  --exclude='.wandb_cache/' \
  --exclude='checkpoints/' \
  --exclude='data/' \
  --exclude='third_party/' \
  --exclude='.codex/' \
  --exclude='.agents/' \
  --exclude='wandb/' \
  --exclude='**/__pycache__/' \
  --exclude='*.pyc' \
  /home/tp2/Documents/openpi/ \
  kejia@kifabrik-server:~/openpi/
```

Upload CRISP datasets and CRISP norm stats from the local machine:

```bash
rsync -azP \
  datasets/crisp/panda_pick_square_place_plate_50 \
  kejia@kifabrik-server:/home/kejia/openpi/datasets/crisp/

rsync -azP \
  assets/pi05_crisp_low_mem_finetune/panda_pick_square_place_plate_50 \
  kejia@kifabrik-server:/home/kejia/openpi/assets/pi05_crisp_low_mem_finetune/
```

LIBERO does not need this dataset upload step. It only needs the code, config, assets, and Hugging Face access.

## 4. Docker Images And Rebuild Rules

The server Docker setup is defined by:

```text
scripts/docker/compose.yml
scripts/docker/train.Dockerfile
scripts/docker/serve_policy.Dockerfile
```

It defines two Compose services:

```text
openpi_train  -> used for training, norm-stat checks, GPU visibility checks, and HF/W&B auth inside the mounted cache dirs
openpi_server -> used for serving a trained policy checkpoint
```

Both services mount the repo into the container:

```text
host ~/openpi -> container /app
```

Because the repo is mounted, most Python source edits do not require rebuilding the Docker image.

Rebuild `openpi_train` after changes to:

```text
pyproject.toml
uv.lock
scripts/docker/train.Dockerfile
```

Also rebuild `openpi_train` if you added, removed, or upgraded Python/system dependencies, or if runtime imports fail because a system library is missing.
Rebuild command:

```bash
cd ~/openpi

PWD="$PWD" \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  docker compose -f scripts/docker/compose.yml build openpi_train
```

Do not rebuild for ordinary code/config/data changes. Sync and rerun the container after changes to:

```text
src/openpi/**
scripts/train.py
scripts/compute_norm_stats.py
scripts/merge_crisp_lerobot_datasets.py
assets/**
datasets/**
training config values inside src/openpi/training/config.py
```

For example, changing CRISP normalization behavior in `src/openpi/training/config.py` only needs an rsync and a fresh run. It does not need a Docker rebuild.

Changes to `scripts/docker/compose.yml` usually do not require an image rebuild because Compose settings are applied when the container is created. Examples:

```text
NVIDIA_GPU_COUNT
HF_LEROBOT_HOME
OPENPI_DATA_HOME
HF_HOME
WANDB_HOME
XLA_PYTHON_CLIENT_MEM_FRACTION
shm_size
ipc
ulimits
volume mounts
```

After changing `compose.yml`, just rerun `docker compose ... run`. Use `docker compose -f scripts/docker/compose.yml config --services` to sanity-check the file.

Rebuild `openpi_server` only when serving-specific dependencies or `scripts/docker/serve_policy.Dockerfile` change:

```bash
cd ~/openpi

PWD="$PWD" \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  docker compose -f scripts/docker/compose.yml build openpi_server
```

## 5. Hugging Face Auth

CRISP is loaded from the local LeRobot dataset copied to the server:

```text
~/openpi/datasets/crisp/panda_pick_square_place_plate_50
```

Inside Docker, `HF_LEROBOT_HOME=/app/datasets/crisp` plus the config repo id
`panda_pick_square_place_plate_50` resolves that dataset path.

LIBERO is loaded from Hugging Face:

```text
physical-intelligence/libero
```

For LIBERO, do not pass `HF_LEROBOT_HOME=/app/datasets/crisp`; let LeRobot/Hugging Face use `HF_HOME`.

Hugging Face auth is needed when downloading remote checkpoints or remote datasets. CRISP still downloads the OpenPI base checkpoint from remote storage, and LIBERO also downloads the dataset. If Hugging Face rate-limits the server IP, use a token.

Option A: login inside the container. The token is saved into mounted `.hf_cache`:

```bash
cd ~/openpi

PWD="$PWD" \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  docker compose -f scripts/docker/compose.yml run --rm openpi_train \
  hf auth login
```

Option B: pass `HF_TOKEN` when running:

```bash
HF_TOKEN="hf_xxx"
```

`scripts/docker/compose.yml` passes `HF_TOKEN` into the training container.

Dataset switch checklist:

```text
CRISP:
  config: pi05_crisp_low_mem_finetune
  dataset: local, under datasets/crisp/panda_pick_square_place_plate_50
  needs merge_crisp_lerobot_datasets.py: yes
  needs dataset rsync: yes
  run command needs HF_LEROBOT_HOME=/app/datasets/crisp: yes
  norm stats: assets/pi05_crisp_low_mem_finetune/panda_pick_square_place_plate_50

LIBERO:
  config: pi05_libero_low_mem_finetune
  dataset: remote, physical-intelligence/libero
  needs merge_crisp_lerobot_datasets.py: no
  needs dataset rsync: no
  run command needs HF_LEROBOT_HOME=/app/datasets/crisp: no
  norm stats: assets/pi05_libero_low_mem_finetune/physical-intelligence/libero
```

## 6. Build The Training Image

On the server:

```bash
cd ~/openpi

PWD="$PWD" \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  docker compose -f scripts/docker/compose.yml build openpi_train
```

The training image installs OpenCV runtime libraries (`libgl1`, `libglib2.0-0`), FFmpeg for LeRobot MP4 decoding through torchcodec, and the modern Hugging Face CLI (`hf`).

## 7. Check GPU Visibility In The Container
Four GPUs:

```bash
cd ~/openpi

PWD="$PWD" \
NVIDIA_GPU_COUNT=4 \
OPENPI_DATA_HOME="$PWD/.openpi_cache" \
HF_HOME="$PWD/.hf_cache" \
WANDB_HOME="$PWD/.wandb_cache" \
docker compose -f scripts/docker/compose.yml run --rm openpi_train \
/.venv/bin/python -c "import jax; print(jax.device_count()); print(jax.devices())"
```

Expected for the four-GPU check:

```text
4
[CudaDevice(...), CudaDevice(...), CudaDevice(...), CudaDevice(...)]
```

`NVIDIA_GPU_COUNT=4` controls how many GPUs Docker exposes to the container.

## 8. Smoke Tests

### 8.1 CRISP Smoke Test

Four-GPU CRISP data-parallel smoke test:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=4 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_crisp_low_mem_finetune --exp-name=my_crisp_lora_test_4gpu_smoke_b128_dp --batch-size=128 --fsdp-devices=1 --num-train-steps=20 --save-interval=20 --log-interval=1 --overwrite --no-wandb-enabled" \
  docker compose -f scripts/docker/compose.yml run --rm \
    -e HF_LEROBOT_HOME=/app/datasets/crisp \
    openpi_train
```

`HF_LEROBOT_HOME` points LeRobot at the merged local dataset. Inside Docker, `compose.yml` maps it to `/app/datasets/crisp` by default.

`--fsdp-devices=1` keeps one model replica per GPU and uses the four GPUs for data parallel training. This was faster for CRISP than `--fsdp-devices=2` on four GPUs, which introduced extra sharding/rematerialization overhead. Batch size must be divisible by visible JAX device count.

Our observed two-A40 `batch-size=64`, `fsdp-devices=2` training state:

```text
GPU memory: about 44 GB per A40
GPU utilization: about 100% on both GPUs
speed: about 7.74 s/it
```

This is a healthy high-utilization run, not necessarily the absolute batch-size limit.

Our observed four-GPU `batch-size=128`, `fsdp-devices=1` training state:

```text
speed: starts high during warmup, then stabilizes around 10 s/it
throughput: about 12.8 samples/s
```

### 8.2 LIBERO Smoke Test

Two-GPU LIBERO FSDP smoke test:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=2 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_libero_low_mem_finetune --exp-name=my_lora_test_2gpu_smoke_b64 --batch-size=64 --fsdp-devices=2 --num-train-steps=20 --save-interval=20 --log-interval=1 --overwrite --no-wandb-enabled" \
  docker compose -f scripts/docker/compose.yml run --rm openpi_train
```

LIBERO does not need `HF_LEROBOT_HOME=/app/datasets/crisp` because its repo id points to Hugging Face.

## 9. Full Training With W&B

Default training length is:

```text
30,000 steps
```

### 9.1 CRISP Full Training

Full four-GPU CRISP run with W&B enabled:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=4 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_crisp_low_mem_finetune --exp-name=crisp_lora_4gpu_b128_dp_wandb --batch-size=128 --fsdp-devices=1 --overwrite" \
  docker compose -f scripts/docker/compose.yml run --rm \
    -e HF_LEROBOT_HOME=/app/datasets/crisp \
    openpi_train
```

If using an API key instead of a previous W&B login:

```bash
WANDB_API_KEY="xxx" \
PWD="$PWD" \
  NVIDIA_GPU_COUNT=4 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_crisp_low_mem_finetune --exp-name=crisp_lora_4gpu_b128_dp_wandb --batch-size=128 --fsdp-devices=1 --overwrite" \
  docker compose -f scripts/docker/compose.yml run --rm \
    -e HF_LEROBOT_HOME=/app/datasets/crisp \
    openpi_train
```

### 9.2 LIBERO Full Training

Full two-GPU LIBERO run with W&B enabled:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=2 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_libero_low_mem_finetune --exp-name=my_lora_test_2gpu_b64_wandb --batch-size=64 --fsdp-devices=2 --overwrite" \
  docker compose -f scripts/docker/compose.yml run --rm openpi_train
```

Full four-GPU LIBERO run, if you want to test larger throughput:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=4 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_libero_low_mem_finetune --exp-name=my_lora_test_4gpu_b128_wandb --batch-size=128 --fsdp-devices=4 --overwrite" \
  docker compose -f scripts/docker/compose.yml run --rm openpi_train
```

For the first real LoRA run, keep the default learning rate. If training is stable but loss falls too slowly, a later experiment can try:

```bash
--lr-schedule.peak-lr=5e-5 --lr-schedule.decay-lr=5e-6
```

Do not change batch size and learning rate aggressively in the same first experiment.

## 10. Batch Size Experiments

Two or four A40s can use more than the local RTX 4090. Test each dataset/config separately because the best `fsdp-devices` value can differ.

For CRISP, the observed good choices were:

```text
2 GPUs, batch-size=64,  fsdp-devices=2 -> about 7.74 s/it
4 GPUs, batch-size=128, fsdp-devices=1 -> about 10 s/it after warmup, about 12.8 samples/s
```

For LIBERO, the previously tested good choice was:

```text
2 GPUs, batch-size=64, fsdp-devices=2 -> about 8 s/it
```

The safe progression is:

```text
b64  -> known good
b96  -> try as smoke test
b128 -> try only as a smoke test first
```

Example b96 smoke test:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=2 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_crisp_low_mem_finetune --exp-name=crisp_lora_test_2gpu_smoke_b96 --batch-size=96 --fsdp-devices=2 --num-train-steps=20 --save-interval=20 --log-interval=1 --overwrite --no-wandb-enabled" \
  docker compose -f scripts/docker/compose.yml run --rm \
    -e HF_LEROBOT_HOME=/app/datasets/crisp \
    openpi_train
```

Measure throughput as:

```text
samples/sec = batch_size / seconds_per_step
```

For example, `batch-size=64` at `7.74 s/it` is about `8.3 samples/s`.

## 11. Outputs

Checkpoints are written under:

```text
~/openpi/checkpoints/<config-name>/<exp-name>/
```

Examples:

```bash
ls -lh checkpoints/pi05_crisp_low_mem_finetune/crisp_lora_4gpu_b128_dp_wandb
ls -lh checkpoints/pi05_libero_low_mem_finetune/my_lora_test_2gpu_b64_wandb
```

Monitor GPUs while training:

```bash
watch -n 1 nvidia-smi
```

## 12. Resume Training

To resume an interrupted run, use the same experiment name and `--resume`. Do not combine `--resume` and `--overwrite`.

CRISP example:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=4 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_crisp_low_mem_finetune --exp-name=crisp_lora_4gpu_b128_dp_wandb --batch-size=128 --fsdp-devices=1 --resume" \
  docker compose -f scripts/docker/compose.yml run --rm \
    -e HF_LEROBOT_HOME=/app/datasets/crisp \
    openpi_train
```

LIBERO example:

```bash
cd ~/openpi

PWD="$PWD" \
  NVIDIA_GPU_COUNT=2 \
  OPENPI_DATA_HOME="$PWD/.openpi_cache" \
  HF_HOME="$PWD/.hf_cache" \
  WANDB_HOME="$PWD/.wandb_cache" \
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  TRAIN_ARGS="pi05_libero_low_mem_finetune --exp-name=my_lora_test_2gpu_b64_wandb --batch-size=64 --fsdp-devices=2 --resume" \
  docker compose -f scripts/docker/compose.yml run --rm openpi_train
```

## 13. Copy A Checkpoint Back For Local LIBERO Eval

From the local machine:

```bash
cd /home/tp2/Documents/openpi

mkdir -p checkpoints/pi05_libero_low_mem_finetune/my_lora_test_2gpu_b64_wandb

rsync -av --progress \
  kejia@kifabrik-server:/home/kejia/openpi/checkpoints/pi05_libero_low_mem_finetune/my_lora_test_2gpu_b64_wandb/15000 \
  /home/tp2/Documents/openpi/checkpoints/pi05_libero_low_mem_finetune/my_lora_test_2gpu_b64_wandb/
```

Serve that checkpoint locally:

```bash
cd /home/tp2/Documents/openpi

env -u LD_LIBRARY_PATH \
  OPENPI_DATA_HOME=/home/tp2/Documents/openpi/.openpi_cache \
  uv run scripts/serve_policy.py \
  --port 8001 \
  policy:checkpoint \
  --policy.config pi05_libero_low_mem_finetune \
  --policy.dir checkpoints/pi05_libero_low_mem_finetune/my_lora_test_2gpu_b64_wandb/15000
```

Run LIBERO runtime as the client:

```bash
cd /home/tp2/Documents/openpi

CLIENT_ARGS="--args.host 127.0.0.1 --args.port 8001 --args.num-trials-per-task 50 --args.task-suite-name libero_spatial --args.run-name pi05_lora_15000_libero_spatial" \
docker compose -f examples/libero/compose.yml run --rm --no-deps runtime
```

The enhanced LIBERO eval script writes:

```text
data/libero/videos/<run-name>/episodes.csv
data/libero/videos/<run-name>/task_summary.csv
data/libero/videos/<run-name>/summary.json
```

## 14. Common Issues

If compose reports:

```text
invalid spec: :/app: empty section between colons
```

then `PWD` was not passed to compose. Run from the OpenPI repo root and pass it explicitly:

```bash
PWD="$PWD" docker compose -f scripts/docker/compose.yml config
```

If Hugging Face reports IP rate limiting, login with `hf auth login` or pass `HF_TOKEN`.

If OpenCV import fails with:

```text
ImportError: libGL.so.1: cannot open shared object file
```

sync the latest `scripts/docker/train.Dockerfile` and rebuild `openpi_train`.

If video decoding fails with:

```text
RuntimeError: Could not load libtorchcodec
libavutil.so.*: cannot open shared object file
```

sync the latest `scripts/docker/train.Dockerfile` and rebuild `openpi_train`. The training image installs `ffmpeg` for LeRobot MP4 decoding through torchcodec.

If training says normalization stats are missing, check:

```bash
ls -lh assets/pi05_crisp_low_mem_finetune/panda_pick_square_place_plate_50/norm_stats.json
ls -lh assets/pi05_libero_low_mem_finetune/physical-intelligence/libero/norm_stats.json
```

If the container cannot see the expected GPUs, check:

```bash
PWD="$PWD" NVIDIA_GPU_COUNT=4 docker compose -f scripts/docker/compose.yml config
```

and verify the `openpi_train` service shows:

```text
count: 4
```

If local LIBERO eval creates root/nobody-owned files under `data/`, fix ownership on the local machine:

```bash
cd /home/tp2/Documents/openpi
sudo chown -R "$USER:$USER" data
```
