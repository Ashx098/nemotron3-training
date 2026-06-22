# Nemotron 3 Training

Config-driven launch utilities for Nemotron 3 CPT, DAPT, and SFT experiments with NVIDIA Megatron Bridge.

This repository keeps local experiment inputs, generated logs, and model outputs outside of Git while providing a small Python package for validating a YAML run config and building the matching `torchrun` command.

## What is included

- `src/nemotron_train/launch.py` builds Megatron Bridge launch commands from YAML.
- `configs/nano_lora_sft.yaml` is a starter Nemotron 3 Nano LoRA SFT config.
- `external/Megatron-Bridge/` is the Megatron Bridge checkout used by the launcher.
- `data/`, `logs/`, and `outputs/` are local runtime directories.

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url> nemotron3-training
cd nemotron3-training
```

If you already cloned the repository, move into it:

```bash
cd nemotron3-training
```

### 2. Add Megatron Bridge

Megatron Bridge is used as a Git submodule under `external/Megatron-Bridge`.

For a new checkout that does not already have the submodule registered:

```bash
git submodule add https://github.com/NVIDIA-NeMo/Megatron-Bridge external/Megatron-Bridge
git submodule update --init --recursive
```

For a checkout where the submodule is already registered in `.gitmodules`:

```bash
git submodule update --init --recursive
```

You should end up with this path:

```text
external/Megatron-Bridge
```

### 3. Create the Python environment

Create and activate the local virtual environment named `my_env`:

```bash
python3 -m venv my_env
source my_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install development dependencies too if you want to run tests:

```bash
python -m pip install -e ".[dev]"
```

On Ubuntu/Debian, if `python3 -m venv my_env` fails because `ensurepip` is missing, install the venv package first:

```bash
sudo apt-get update
sudo apt-get install python3.12-venv
python3 -m venv my_env
```

### 4. Configure secrets

Copy the example environment file:

```bash
cp .env.example .env
```

Then edit `.env` with real values:

```bash
WANDB_API_KEY=...
HF_TOKEN=...
```

`WANDB_API_KEY` is required when `wandb.enabled: true` in the YAML config. `HF_TOKEN` is needed when downloading gated or private Hugging Face assets.

### 5. Verify the setup

Run the local tests and a dry-run before launching any training job:

```bash
source my_env/bin/activate
python -m pytest
python -m compileall src tests
WANDB_API_KEY=dummy python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
```

The dry-run should print a `torchrun` command that uses:

```text
external/Megatron-Bridge/examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py
```

## Dry-run a launch

Use dry-run mode first. It validates the config, prints the command, creates the configured output/log folders, and writes a JSONL audit entry.

```bash
source my_env/bin/activate
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
```

The generated log is written to:

```text
logs/nano_hdl_lora_sft_v001.jsonl
```

## Run training

Actual training should run in the NVIDIA container and GPU environment declared in the config:

```yaml
environment:
  container: nvcr.io/nvidia/nemo:25.11.nemotron_3_nano
  nproc_per_node: 8
  cuda_visible_devices: "0,1,2,3,4,5,6,7"
```

After the container has the repository mounted and dependencies available, launch without `--dry-run`:

```bash
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml
```

The launcher runs from `external/Megatron-Bridge` and streams stdout into the configured JSONL log.

## Config guide

The starter config is organized into these sections:

- `run`: experiment name, seed, checkpoint directory, and log path.
- `model`: Nemotron 3 size, Hugging Face model id, Megatron Bridge path, base checkpoint path, and merged HF output path.
- `environment`: container and GPU process settings.
- `data`: SFT input paths and sequence settings.
- `training`: stage, batch sizes, iterations, scheduler, checkpoint interval, and precision.
- `parallelism`: tensor, expert, pipeline, context, and sequence parallelism.
- `lora`: LoRA rank, alpha, dropout, and target modules.
- `wandb`: Weights & Biases logging configuration.

For a new experiment, copy `configs/nano_lora_sft.yaml`, change `run.name`, `run.output_dir`, `run.log_jsonl`, data paths, and training settings, then dry-run the config before launching.

## Runtime data layout

```text
data/raw/            source datasets
data/processed/      processed JSONL training and validation files
data/manifests/      dataset blend/manifests for CPT or DAPT
logs/                launcher JSONL logs
outputs/checkpoints/ Megatron checkpoints
outputs/hf_merged/   merged Hugging Face exports
```

These folders are intentionally ignored except for `.gitkeep` placeholders.

## Development

Useful local checks:

```bash
source my_env/bin/activate
python -m pytest
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
python -m compileall src
```

The launcher currently builds commands for Nemotron 3 Nano and Super. Extend `get_script()` in `src/nemotron_train/launch.py` when adding another model family or script layout.

## More documentation

- [Usage guide](docs/usage.md)
- [Training pipeline](docs/training_pipeline.md)
