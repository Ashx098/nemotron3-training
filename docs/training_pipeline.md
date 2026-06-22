# Training Pipeline

This document explains how this repository launches Nemotron 3 training with Megatron Bridge, what each command does, and how SFT, CPT/DAPT, and LoRA fit together.

## Big picture

This repository is a thin, config-driven wrapper around NVIDIA Megatron Bridge. The wrapper does not implement model training itself. It:

1. Reads a YAML experiment config.
2. Validates the requested model size, training stage, Megatron Bridge checkout, and secrets.
3. Chooses the correct Megatron Bridge script for Nemotron 3 Nano or Super.
4. Builds a `torchrun` command with Hydra/OmegaConf-style overrides.
5. Runs the command from `external/Megatron-Bridge`.
6. Streams stdout to the terminal and mirrors events into a JSONL log.

The actual distributed training loop, model construction, dataset handling, checkpointing, LoRA adapter injection, optimizer, scheduler, and parallelism are handled by Megatron Bridge and Megatron Core.

## Repository flow

```text
configs/*.yaml
  -> src/nemotron_train/launch.py
    -> external/Megatron-Bridge/examples/models/nemotron/nemotron_3/{nano,super}/*.py
      -> Megatron Bridge recipe
        -> Megatron Core distributed training
          -> outputs/checkpoints/*
          -> logs/*.jsonl
```

For the starter config:

```text
configs/nano_lora_sft.yaml
  -> training.stage: sft_lora
  -> model.size: nano
  -> examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py
  -> --peft lora
```

## Commands

### Prepare the environment

```bash
git submodule update --init --recursive
python3 -m venv my_env
source my_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env`:

```bash
WANDB_API_KEY=...
HF_TOKEN=...
```

### Verify locally

These commands do not launch real training:

```bash
source my_env/bin/activate
python -m pytest
python -m compileall src tests
WANDB_API_KEY=dummy python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
```

Dry-run mode should print a command like:

```bash
torchrun --nproc-per-node=8 \
  examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py \
  --peft lora \
  checkpoint.load=outputs/checkpoints/nano_hdl_lora_sft_v001 \
  checkpoint.save=outputs/checkpoints/nano_hdl_lora_sft_v001 \
  checkpoint.pretrained_checkpoint=outputs/checkpoints/nano_megatron_base \
  train.global_batch_size=128 \
  train.train_iters=100 \
  ...
```

### Launch training

Run this only inside the proper NVIDIA GPU/container environment:

```bash
source my_env/bin/activate
python -m nemotron_train.launch --config configs/nano_lora_sft.yaml
```

The launcher sets `CUDA_VISIBLE_DEVICES` from the config, starts `torchrun`, and writes JSONL events to the configured log file.

## Training stages

### CPT

CPT means continued pretraining. Use it when you want the model to keep learning from domain text with a language-modeling objective.

Typical use:

- Input data is large domain text or tokenized blends.
- The model predicts the next token.
- The training script is a pretraining script.
- Usually all trainable model parameters are updated.
- Checkpoints are full Megatron checkpoints.

In this repository, set:

```yaml
training:
  stage: cpt

data:
  stage: cpt
  blend_path: data/manifests/my_cpt_blend.yaml
```

The launcher chooses:

```text
examples/models/nemotron/nemotron_3/nano/pretrain_nemotron_3_nano.py
```

and passes:

```text
--per-split-data-args-path=data/manifests/my_cpt_blend.yaml
```

### DAPT

DAPT means domain-adaptive pretraining. In practice it is similar to CPT, but the intent is narrower: adapt a base model to a domain such as code, hardware design, legal text, biomedical text, or company documents.

In this launcher, `dapt` follows the same pretraining-script path as `cpt`. The difference is mostly in your dataset, run naming, learning rate, and schedule.

### Full SFT

SFT means supervised fine-tuning. Use it when examples are prompt/response, instruction/answer, chat, or task demonstrations.

Typical use:

- Input data is paired or conversational examples.
- The loss is usually on assistant/answer tokens.
- All model parameters are updated.
- Higher quality curated examples matter more than raw scale.

In this repository, set:

```yaml
training:
  stage: sft_full

lora:
  enabled: false
```

The launcher chooses the Nemotron 3 finetuning script without `--peft lora`.

### LoRA SFT

LoRA SFT is the current starter path in this repo. It uses supervised fine-tuning data, but trains small adapter weights instead of updating the full model.

In the starter config:

```yaml
training:
  stage: sft_lora

lora:
  enabled: true
  rank: 16
  alpha: 32
  dropout: 0.05
  target_modules:
    - linear_qkv
    - linear_proj
    - linear_fc1
    - linear_fc2
    - in_proj
    - out_proj
```

The launcher adds:

```text
--peft lora
```

The Megatron Bridge finetuning script then calls the Nemotron 3 PEFT recipe and applies LoRA adapters.

## How Megatron Bridge LoRA works

LoRA is parameter-efficient fine-tuning. Instead of changing the original weight matrix directly, LoRA learns a low-rank update through two smaller matrices.

In Megatron Bridge:

1. The base model is initialized from `checkpoint.pretrained_checkpoint`.
2. Megatron Bridge builds the Megatron Core model.
3. LoRA transformations are applied to matching target modules before distributed wrapping.
4. Base model weights are frozen.
5. Only adapter parameters receive gradients and optimizer updates.
6. PEFT checkpoints save adapter state, not a full duplicate of the base model.

Important checkpoint rule:

```yaml
checkpoint.pretrained_checkpoint: /path/to/base/full/model/checkpoint
checkpoint.save: /path/to/output/adapter/checkpoints
```

For PEFT resume:

```yaml
checkpoint.pretrained_checkpoint: /same/base/model/checkpoint
checkpoint.load: /path/to/existing/adapter/checkpoints
```

Do not point `checkpoint.pretrained_checkpoint` at a remote Hugging Face model ID. Megatron Bridge expects a local native Megatron checkpoint or a local Hugging Face full-model directory.

## Target modules

Common Megatron Bridge LoRA targets:

| Target | Meaning |
| --- | --- |
| `linear_qkv` | fused query/key/value attention projection |
| `linear_proj` | attention output projection |
| `linear_fc1` | first MLP projection |
| `linear_fc2` | second MLP projection |

Megatron Core fuses some transformer linears for performance. For example, Q, K, and V projections are represented as `linear_qkv`, so performant LoRA applies one adapter to the fused QKV layer.

The starter config also includes:

| Target | Meaning |
| --- | --- |
| `in_proj` | input projection used by some module variants |
| `out_proj` | output projection used by some module variants |

Keep targets aligned with the actual model architecture. If a target does not exist, Megatron Bridge may ignore it or report a module-target mismatch depending on the recipe and strictness.

## What each YAML section controls

### `run`

```yaml
run:
  name: nano_hdl_lora_sft_v001
  seed: 42
  output_dir: outputs/checkpoints/nano_hdl_lora_sft_v001
  log_jsonl: logs/nano_hdl_lora_sft_v001.jsonl
```

Controls local experiment naming, output checkpoint path, and wrapper JSONL logs.

### `model`

```yaml
model:
  size: nano
  megatron_bridge_path: external/Megatron-Bridge
  megatron_checkpoint_path: outputs/checkpoints/nano_megatron_base
```

Controls which Nemotron 3 script is selected and where the base checkpoint lives.

`model.size: nano` chooses:

```text
examples/models/nemotron/nemotron_3/nano/*
```

`model.size: super` chooses:

```text
examples/models/nemotron/nemotron_3/super/*
```

### `environment`

```yaml
environment:
  nproc_per_node: 8
  cuda_visible_devices: "0,1,2,3,4,5,6,7"
```

Controls local distributed launch size and visible GPU IDs.

`nproc_per_node` should normally match the number of GPUs per node.

### `data`

For SFT:

```yaml
data:
  stage: sft
  train_file: data/processed/hdl_sft_train.jsonl
  val_file: data/processed/hdl_sft_val.jsonl
  max_seq_length: 8192
  packed_sequence: true
  assistant_only_loss: true
```

For CPT/DAPT:

```yaml
data:
  stage: cpt
  blend_path: data/manifests/my_blend.yaml
  tokenizer_model: /path/to/tokenizer.model
```

The current launcher only forwards `blend_path` and optional `tokenizer_model` for CPT/DAPT. SFT data fields document the intended files, while the active Nemotron Bridge recipe controls exact dataset construction.

### `training`

```yaml
training:
  stage: sft_lora
  global_batch_size: 128
  micro_batch_size: 1
  train_iters: 100
  lr: 0.0001
  min_lr: 0.00001
  warmup_iters: 10
  save_interval: 50
  log_interval: 5
  precision: bf16
```

Important fields:

- `stage`: chooses pretrain vs finetune and full vs LoRA behavior.
- `global_batch_size`: total batch across data-parallel workers.
- `micro_batch_size`: per-worker microbatch before accumulation.
- `train_iters`: number of optimizer iterations.
- `lr`, `min_lr`, `warmup_iters`: optimizer and scheduler controls.
- `save_interval`: checkpoint frequency.
- `log_interval`: metric/log print frequency.

### `parallelism`

```yaml
parallelism:
  tensor_model_parallel_size: 1
  expert_model_parallel_size: 8
  pipeline_model_parallel_size: 1
  context_parallel_size: 1
  sequence_parallel: true
```

Megatron Bridge and Megatron Core support several parallel dimensions:

| Field | Purpose |
| --- | --- |
| tensor model parallel | shards tensor operations inside layers |
| pipeline model parallel | splits layers across pipeline stages |
| expert model parallel | distributes MoE experts |
| context parallel | shards long sequence/context tensors |
| sequence parallel | reduces activation memory with tensor parallelism |

Parallelism settings must match your GPU count and model recipe constraints. Dry-run validates command construction, but real validation happens inside Megatron Bridge at launch.

## End-to-end flow for the starter LoRA run

1. You prepare a base model checkpoint at:

   ```text
   outputs/checkpoints/nano_megatron_base
   ```

2. You prepare SFT data at:

   ```text
   data/processed/hdl_sft_train.jsonl
   data/processed/hdl_sft_val.jsonl
   ```

3. You dry-run:

   ```bash
   WANDB_API_KEY=dummy python -m nemotron_train.launch --config configs/nano_lora_sft.yaml --dry-run
   ```

4. The launcher validates:

   - `training.stage` is supported.
   - `model.size` is supported.
   - `external/Megatron-Bridge` exists.
   - `lora.enabled` is true for `sft_lora`.
   - `WANDB_API_KEY` exists if W&B is enabled.

5. The launcher builds a `torchrun` command.

6. Without `--dry-run`, `torchrun` starts one process per GPU.

7. Megatron Bridge loads the Nemotron 3 Nano PEFT recipe.

8. The base checkpoint is loaded from `checkpoint.pretrained_checkpoint`.

9. LoRA adapters are inserted into target modules.

10. Base weights are frozen and adapter weights train.

11. Checkpoints are saved under `run.output_dir`.

12. Logs are written to W&B and to the wrapper JSONL log.

## CPT/DAPT flow

For CPT or DAPT:

1. Create a new config from the starter:

   ```bash
   cp configs/nano_lora_sft.yaml configs/nano_cpt.yaml
   ```

2. Change the stage:

   ```yaml
   training:
     stage: cpt
   ```

3. Change data to a pretraining blend:

   ```yaml
   data:
     stage: cpt
     blend_path: data/manifests/nano_cpt_blend.yaml
   ```

4. Usually disable LoRA:

   ```yaml
   lora:
     enabled: false
   ```

5. Dry-run:

   ```bash
   WANDB_API_KEY=dummy python -m nemotron_train.launch --config configs/nano_cpt.yaml --dry-run
   ```

6. Launch inside the GPU/container environment:

   ```bash
   python -m nemotron_train.launch --config configs/nano_cpt.yaml
   ```

## Can CPT use LoRA?

Conceptually, yes: adapter-based domain adaptation is possible. Practically, this repository currently wires LoRA through the Nemotron finetuning path with `training.stage: sft_lora`.

The current CPT/DAPT path uses Megatron Bridge pretraining scripts, and those scripts do not take the same `--peft lora` argument as the finetuning scripts. So in this repo today:

- Use `sft_lora` for LoRA adapter training.
- Use `cpt` or `dapt` for pretraining-style adaptation.
- Add a custom Megatron Bridge recipe or extend `launch.py` if you need LoRA with a pretraining objective.

## Logs and outputs

Wrapper log:

```text
logs/nano_hdl_lora_sft_v001.jsonl
```

Example events:

```json
{"event": "command_built", "config": "configs/nano_lora_sft.yaml", "command": ["torchrun", "..."]}
{"event": "dry_run_complete"}
{"event": "stdout", "line": "..."}
{"event": "process_finished", "return_code": 0}
```

Training checkpoints:

```text
outputs/checkpoints/<run-name>/
```

Merged Hugging Face exports, if you add/export a merge step:

```text
outputs/hf_merged/<run-name>/
```

## Practical checklist

Before training:

- Megatron Bridge submodule exists at `external/Megatron-Bridge`.
- `my_env` is active and package is installed.
- `.env` has real `WANDB_API_KEY` if W&B is enabled.
- Base checkpoint path exists locally.
- Training and validation data paths exist locally.
- `nproc_per_node` matches available GPUs.
- Parallelism settings are compatible with the model and GPU count.
- Dry-run command looks correct.

After training starts:

- Watch terminal stdout.
- Watch W&B if enabled.
- Tail the JSONL log:

  ```bash
  tail -f logs/nano_hdl_lora_sft_v001.jsonl
  ```

- Check checkpoint output:

  ```bash
  find outputs/checkpoints/nano_hdl_lora_sft_v001 -maxdepth 2 -type f | head
  ```

## Source references in this checkout

Useful Megatron Bridge files:

- `external/Megatron-Bridge/docs/training/peft.md`
- `external/Megatron-Bridge/docs/training/checkpointing.md`
- `external/Megatron-Bridge/examples/models/nemotron/nemotron_3/README.md`
- `external/Megatron-Bridge/examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py`
- `external/Megatron-Bridge/examples/models/nemotron/nemotron_3/nano/pretrain_nemotron_3_nano.py`
- `external/Megatron-Bridge/examples/models/nemotron/nemotron_3/nano/slurm_peft.sh`
- `external/Megatron-Bridge/examples/models/nemotron/nemotron_3/nano/slurm_pretrain.sh`
