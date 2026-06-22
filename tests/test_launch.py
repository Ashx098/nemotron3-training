import json
from copy import deepcopy
from pathlib import Path

import pytest

from nemotron_train import launch


@pytest.fixture
def bridge_dir(tmp_path: Path) -> Path:
    path = tmp_path / "Megatron-Bridge"
    path.mkdir()
    return path


@pytest.fixture
def base_config(tmp_path: Path, bridge_dir: Path) -> dict:
    return {
        "run": {
            "name": "unit_test_run",
            "seed": 42,
            "output_dir": str(tmp_path / "outputs" / "checkpoints" / "unit_test_run"),
            "log_jsonl": str(tmp_path / "logs" / "unit_test_run.jsonl"),
        },
        "model": {
            "family": "nemotron3",
            "size": "nano",
            "hf_model_id": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            "megatron_bridge_path": str(bridge_dir),
            "megatron_checkpoint_path": "outputs/checkpoints/nano_megatron_base",
            "hf_output_path": "outputs/hf_merged/unit_test_run",
        },
        "environment": {
            "container": "nvcr.io/nvidia/nemo:25.11.nemotron_3_nano",
            "nproc_per_node": 8,
            "cuda_visible_devices": "0,1,2,3,4,5,6,7",
        },
        "data": {
            "stage": "sft",
            "train_file": "data/processed/train.jsonl",
            "val_file": "data/processed/val.jsonl",
            "max_seq_length": 8192,
            "packed_sequence": True,
            "assistant_only_loss": True,
        },
        "training": {
            "stage": "sft_lora",
            "global_batch_size": 128,
            "micro_batch_size": 1,
            "train_iters": 100,
            "lr": 0.0001,
            "min_lr": 0.00001,
            "warmup_iters": 10,
            "save_interval": 50,
            "log_interval": 5,
            "precision": "bf16",
        },
        "parallelism": {
            "tensor_model_parallel_size": 1,
            "expert_model_parallel_size": 8,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": True,
        },
        "lora": {
            "enabled": True,
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["linear_qkv", "linear_proj"],
        },
        "wandb": {
            "enabled": True,
            "project": "chipforge-nemotron3",
            "entity": "your-team-name",
            "name": "unit_test_run",
            "api_key_env": "WANDB_API_KEY",
        },
    }


def test_validate_config_accepts_valid_config(base_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "test-key")

    launch.validate_config(base_config)


@pytest.mark.parametrize("stage", sorted(launch.SUPPORTED_STAGES))
def test_get_script_selects_nano_scripts(base_config: dict, stage: str) -> None:
    cfg = deepcopy(base_config)
    cfg["training"]["stage"] = stage

    script = launch.get_script(cfg)

    if stage in {"cpt", "dapt"}:
        assert script == "examples/models/nemotron/nemotron_3/nano/pretrain_nemotron_3_nano.py"
    else:
        assert script == "examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py"


@pytest.mark.parametrize("stage", sorted(launch.SUPPORTED_STAGES))
def test_get_script_selects_super_scripts(base_config: dict, stage: str) -> None:
    cfg = deepcopy(base_config)
    cfg["model"]["size"] = "super"
    cfg["training"]["stage"] = stage

    script = launch.get_script(cfg)

    if stage in {"cpt", "dapt"}:
        assert script == "examples/models/nemotron/nemotron_3/super/pretrain_nemotron_3_super.py"
    else:
        assert script == "examples/models/nemotron/nemotron_3/super/finetune_nemotron_3_super.py"


def test_build_command_includes_lora_and_overrides(base_config: dict) -> None:
    cmd = launch.build_command(base_config)

    assert cmd[:3] == [
        "torchrun",
        "--nproc-per-node=8",
        "examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py",
    ]
    assert cmd[3:5] == ["--peft", "lora"]
    assert "checkpoint.save_interval=50" in cmd
    assert "train.global_batch_size=128" in cmd
    assert "train.micro_batch_size=1" in cmd
    assert "optimizer.lr=0.0001" in cmd
    assert "scheduler.min_lr=1e-05" in cmd
    assert "model.sequence_parallel=True" in cmd
    assert "logger.wandb_project=chipforge-nemotron3" in cmd


def test_build_command_adds_pretraining_data_args(base_config: dict) -> None:
    cfg = deepcopy(base_config)
    cfg["training"]["stage"] = "cpt"
    cfg["lora"]["enabled"] = False
    cfg["data"] = {
        "stage": "cpt",
        "blend_path": "data/manifests/blend.yaml",
        "tokenizer_model": "tokenizer.model",
    }

    cmd = launch.build_command(cfg)

    assert "--peft" not in cmd
    assert "examples/models/nemotron/nemotron_3/nano/pretrain_nemotron_3_nano.py" in cmd
    assert "--per-split-data-args-path=data/manifests/blend.yaml" in cmd
    assert "--tokenizer-model=tokenizer.model" in cmd


def test_log_jsonl_creates_parent_and_writes_event(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "events.jsonl"

    launch.log_jsonl(str(log_path), {"event": "unit_test", "value": 7})

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["event"] == "unit_test"
    assert payload["value"] == 7
    assert isinstance(payload["ts"], float)


def test_validate_config_rejects_missing_wandb_key(base_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Missing WANDB_API_KEY"):
        launch.validate_config(base_config)


def test_validate_config_allows_disabled_wandb_without_key(
    base_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    base_config["wandb"]["enabled"] = False

    launch.validate_config(base_config)


def test_validate_config_rejects_missing_bridge(base_config: dict, tmp_path: Path) -> None:
    base_config["model"]["megatron_bridge_path"] = str(tmp_path / "missing")

    with pytest.raises(FileNotFoundError, match="Missing Megatron Bridge checkout"):
        launch.validate_config(base_config)


def test_validate_config_rejects_invalid_stage(base_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    base_config["training"]["stage"] = "not_a_stage"

    with pytest.raises(ValueError, match="Unsupported training.stage"):
        launch.validate_config(base_config)


def test_validate_config_rejects_invalid_size(base_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    base_config["model"]["size"] = "large"

    with pytest.raises(ValueError, match="Unsupported model.size"):
        launch.validate_config(base_config)


def test_validate_config_rejects_lora_stage_when_lora_disabled(
    base_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    base_config["lora"]["enabled"] = False

    with pytest.raises(ValueError, match="requires lora.enabled=true"):
        launch.validate_config(base_config)
