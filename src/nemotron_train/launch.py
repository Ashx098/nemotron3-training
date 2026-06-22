import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv


SUPPORTED_STAGES = {"cpt", "dapt", "sft_full", "sft_lora"}
SUPPORTED_SIZES = {"nano", "super"}


def log_jsonl(path: str, event: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": time.time(), **event}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def validate_config(cfg: dict) -> None:
    stage = cfg["training"]["stage"]
    size = cfg["model"]["size"]
    bridge_path = Path(cfg["model"]["megatron_bridge_path"])

    if stage not in SUPPORTED_STAGES:
        raise ValueError(f"Unsupported training.stage={stage}. Use one of {sorted(SUPPORTED_STAGES)}")

    if size not in SUPPORTED_SIZES:
        raise ValueError(f"Unsupported model.size={size}. Use one of {sorted(SUPPORTED_SIZES)}")

    if not bridge_path.exists():
        raise FileNotFoundError(f"Missing Megatron Bridge checkout: {bridge_path}")

    if stage == "sft_lora" and not cfg.get("lora", {}).get("enabled", False):
        raise ValueError("training.stage=sft_lora requires lora.enabled=true")

    if cfg.get("wandb", {}).get("enabled", False):
        key_env = cfg["wandb"].get("api_key_env", "WANDB_API_KEY")
        if not os.getenv(key_env):
            raise RuntimeError(f"Missing {key_env}. Add it to .env or export it.")


def get_script(cfg: dict) -> str:
    size = cfg["model"]["size"]
    stage = cfg["training"]["stage"]

    if size == "nano":
        if stage in {"cpt", "dapt"}:
            return "examples/models/nemotron/nemotron_3/nano/pretrain_nemotron_3_nano.py"
        return "examples/models/nemotron/nemotron_3/nano/finetune_nemotron_3_nano.py"

    if size == "super":
        if stage in {"cpt", "dapt"}:
            return "examples/models/nemotron/nemotron_3/super/pretrain_nemotron_3_super.py"
        return "examples/models/nemotron/nemotron_3/super/finetune_nemotron_3_super.py"

    raise ValueError(f"Unsupported model size: {size}")


def build_overrides(cfg: dict) -> list[str]:
    run = cfg["run"]
    model = cfg["model"]
    train = cfg["training"]
    par = cfg["parallelism"]
    wandb = cfg.get("wandb", {})

    overrides = [
        f"checkpoint.load={run['output_dir']}",
        f"checkpoint.save={run['output_dir']}",
        f"checkpoint.save_interval={train['save_interval']}",
        f"checkpoint.pretrained_checkpoint={model['megatron_checkpoint_path']}",
        f"train.global_batch_size={train['global_batch_size']}",
        f"train.train_iters={train['train_iters']}",
        f"scheduler.lr_warmup_iters={train['warmup_iters']}",
        f"logger.log_interval={train['log_interval']}",
        f"model.tensor_model_parallel_size={par['tensor_model_parallel_size']}",
        f"model.expert_model_parallel_size={par['expert_model_parallel_size']}",
        f"model.pipeline_model_parallel_size={par['pipeline_model_parallel_size']}",
        f"model.context_parallel_size={par['context_parallel_size']}",
        f"model.sequence_parallel={str(par['sequence_parallel'])}",
    ]

    if "micro_batch_size" in train:
        overrides.append(f"train.micro_batch_size={train['micro_batch_size']}")

    if "lr" in train:
        overrides.append(f"optimizer.lr={train['lr']}")

    if "min_lr" in train:
        overrides.append(f"scheduler.min_lr={train['min_lr']}")

    if wandb.get("enabled", False):
        overrides.extend(
            [
                f"logger.wandb_project={wandb['project']}",
                f"logger.wandb_entity={wandb['entity']}",
                f"logger.wandb_exp_name={wandb['name']}",
            ]
        )

    return overrides


def build_command(cfg: dict) -> list[str]:
    env_cfg = cfg["environment"]
    stage = cfg["training"]["stage"]

    cmd = [
        "torchrun",
        f"--nproc-per-node={env_cfg['nproc_per_node']}",
        get_script(cfg),
    ]

    if stage == "sft_lora":
        cmd.extend(["--peft", "lora"])

    if stage in {"cpt", "dapt"}:
        data = cfg["data"]
        cmd.append(f"--per-split-data-args-path={data['blend_path']}")
        if data.get("tokenizer_model"):
            cmd.append(f"--tokenizer-model={data['tokenizer_model']}")

    cmd.extend(build_overrides(cfg))
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and launch Nemotron 3 Megatron Bridge runs.")
    parser.add_argument("--config", required=True, help="Path to a YAML training config.")
    parser.add_argument("--dry-run", action="store_true", help="Print and log the generated command without launching.")
    args = parser.parse_args()

    load_dotenv()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    validate_config(cfg)

    Path(cfg["run"]["output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["run"]["log_jsonl"]).parent.mkdir(parents=True, exist_ok=True)

    cmd = build_command(cfg)

    log_jsonl(
        cfg["run"]["log_jsonl"],
        {
            "event": "command_built",
            "config": args.config,
            "command": cmd,
        },
    )

    print("\nGenerated command:\n")
    print(" ".join(cmd))
    print()

    if args.dry_run:
        log_jsonl(cfg["run"]["log_jsonl"], {"event": "dry_run_complete"})
        return

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cfg["environment"].get("cuda_visible_devices", "")

    process = subprocess.Popen(
        cmd,
        cwd=cfg["model"]["megatron_bridge_path"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None

    for line in process.stdout:
        print(line, end="")
        log_jsonl(
            cfg["run"]["log_jsonl"],
            {
                "event": "stdout",
                "line": line.rstrip(),
            },
        )

    return_code = process.wait()

    log_jsonl(
        cfg["run"]["log_jsonl"],
        {
            "event": "process_finished",
            "return_code": return_code,
        },
    )

    if return_code != 0:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
