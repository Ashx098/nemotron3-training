# Usage

This document is the short operator guide for local setup, dry-runs, and training launches.

For the full explanation of SFT, CPT/DAPT, LoRA, checkpoint flow, and how this wrapper maps YAML to Megatron Bridge, see [Training Pipeline](training_pipeline.md).

## 1. Prepare Python

```bash
python3 -m venv my_env
source my_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## 2. Configure secrets

```bash
cp .env.example .env
```

Set `WANDB_API_KEY` when `wandb.enabled: true`. Set `HF_TOKEN` when downloading models or datasets from Hugging Face.

## 3. Prepare data

For the starter SFT config, place JSONL files here:

```text
data/processed/hdl_sft_train.jsonl
data/processed/hdl_sft_val.jsonl
```

Keep large raw, processed, checkpoint, and merged model files out of Git.

## 4. Validate a run

```bash
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
```

Dry-run mode writes `command_built` and `dry_run_complete` events to the configured JSONL log.

## 5. Launch training

Run training from inside the NVIDIA environment declared by the config:

```bash
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml
```

The launcher sets `CUDA_VISIBLE_DEVICES`, runs `torchrun` from the Megatron Bridge checkout, prints stdout, and mirrors stdout into the JSONL log.

## 6. Add a new config

Copy the starter config:

```bash
cp configs/nano_lora_sft.yaml configs/my_experiment.yaml
```

Update these fields first:

- `run.name`
- `run.output_dir`
- `run.log_jsonl`
- `data.train_file`
- `data.val_file`
- `wandb.name`

Then dry-run the new config before launching.

## 7. Run tests

```bash
source my_env/bin/activate
python -m pytest
python -m compileall src tests
```

The default pytest configuration only collects this repository's tests under `tests/`. It intentionally does not collect the vendored Megatron Bridge tests in `external/`, because those require the full GPU training stack.
