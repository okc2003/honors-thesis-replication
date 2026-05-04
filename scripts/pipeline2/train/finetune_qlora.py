#!/usr/bin/env python3
import os, sys, json, time, argparse, hashlib, random, math
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import yaml

def safe_exp(x):
    try:
        y = math.exp(float(x))
        return y if math.isfinite(y) else None
    except Exception:
        return None

def atomic_write(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    # Determinism-ish settings
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", cfg.get("cublas_workspace_config", ":4096:8"))
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("allow_tf32_matmul", False))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get("allow_tf32_cudnn", False))
    torch.backends.cudnn.deterministic = bool(cfg.get("cudnn_deterministic", True))
    if cfg.get("deterministic_warn", True) and hasattr(torch, "set_deterministic_debug_mode"):
        try: torch.set_deterministic_debug_mode("warn")
        except Exception: pass

    # Seeds
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    random.seed(seed); np.random.seed(seed)

    # Base model (4-bit load)
    base = cfg["base_model"]
    model_dir = base["model_dir"]
    dtype = torch.float16 if str(base.get("dtype","float16")).lower() in ("fp16","float16","half") else torch.bfloat16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # avoid fp16 overflow issues with left padding

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map=base.get("device_map","auto"),
        torch_dtype=dtype,
        quantization_config=bnb_config,
    )

    # Required for k-bit training + checkpointing
    model.config.use_cache = False
    if bool(cfg.get("training",{}).get("gradient_checkpointing", True)):
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    # Prepare for k-bit training BEFORE applying LoRA
    model = prepare_model_for_kbit_training(model)

    # LoRA
    lora_cfg = cfg["lora"]
    peft_cfg = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias","none"),
        task_type=lora_cfg.get("task_type","CAUSAL_LM"),
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_cfg)
    # Optional: print trainable params
    # model.print_trainable_parameters()

    # Data -> materialize 'text'
    train_path = cfg["data"]["train_path"]
    val_path   = cfg["data"]["val_path"]
    template   = cfg["data"]["text_template"]

    def _format_text(example):
        instr = example.get("instruction","")
        out   = example.get("output","")
        return template.format(instruction=instr, output=out)

    train_ds = load_dataset("json", data_files=train_path, split="train")
    val_ds   = load_dataset("json", data_files=val_path,   split="train")
    train_ds = train_ds.map(lambda ex: {"text": _format_text(ex)})
    val_ds   = val_ds.map(lambda ex: {"text": _format_text(ex)})

    # Training args
    trn = cfg["training"]
    out = cfg["output"]
    out_root = Path(out.get("out_root","runs"))
    run_tag  = out.get("run_tag","ft-run")
    ts = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime())
    run_dir = out_root / f"{ts}-{run_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    args_tr = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=int(trn["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(trn["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(trn["gradient_accumulation_steps"]),
        num_train_epochs=float(trn.get("num_train_epochs",1)),
        learning_rate=float(trn["learning_rate"]),
        lr_scheduler_type=trn.get("lr_scheduler_type","cosine"),
        warmup_ratio=float(trn.get("warmup_ratio",0.03)),
        logging_steps=int(trn.get("logging_steps",10)),
        eval_strategy="steps",
        eval_steps=int(trn.get("eval_steps",50)),
        save_steps=int(trn.get("save_steps",50)),
        save_total_limit=int(trn.get("save_total_limit",2)),
        bf16=bool(trn.get("bf16", False)),
        fp16=bool(trn.get("fp16", True)),
        gradient_checkpointing=bool(trn.get("gradient_checkpointing", True)),
        seed=seed,
        report_to=["none"]
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=args_tr,
        packing=bool(trn.get("packing", False)),           # keep False until stable, then True
        max_seq_length=int(trn.get("max_seq_length",4096)),
        dataset_text_field="text"
    )

    trainer.train()
    trainer.save_model(str(run_dir))
    tok.save_pretrained(str(run_dir))
    
    # ===== After trainer.train() =====
    # 1) Evaluate on val split (perplexity = exp(eval_loss))
    eval_metrics = trainer.evaluate()
    eval_metrics = {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}
    eval_metrics["perplexity"] = safe_exp(eval_metrics.get("eval_loss"))

    # 2) Try to grab the last logged training loss (if present)
    #    HF logs training steps as dicts in state.log_history, e.g., {"loss": ..., "learning_rate": ..., "epoch": ..., "step": ...}
    train_history = trainer.state.log_history or []
    final_train_loss = None
    for entry in reversed(train_history):
        if "loss" in entry:
            final_train_loss = float(entry["loss"])
            break

    # 3) Summarize per-epoch & per-eval history
    per_epoch = []
    per_eval  = []
    for entry in train_history:
        # training loss entries typically have 'loss' and 'epoch'
        if "loss" in entry and "epoch" in entry:
            per_epoch.append({
                "step": int(entry.get("step", -1)),
                "epoch": float(entry["epoch"]),
                "train_loss": float(entry["loss"]),
                "learning_rate": float(entry.get("learning_rate", 0.0))
        })
        # eval entries typically have 'eval_loss'
        if "eval_loss" in entry:
            per_eval.append({
                "step": int(entry.get("step", -1)),
                "epoch": float(entry.get("epoch", -1)),
                "eval_loss": float(entry["eval_loss"]),
                "perplexity": safe_exp(entry["eval_loss"])
            })

        # 4) Write metrics.json
    metrics_path = run_dir / "metrics.json"
    summary = {
        "created_utc": int(time.time()),
        "base_model": getattr(model.config, "_name_or_path", None),
        "output_dir": str(run_dir.resolve()),
        "data": {"train_path": train_path, "val_path": val_path},
        "training_args": {
            "epochs": args_tr.num_train_epochs,
            "per_device_train_batch_size": args_tr.per_device_train_batch_size,
            "per_device_eval_batch_size":  args_tr.per_device_eval_batch_size,
            "gradient_accumulation_steps": args_tr.gradient_accumulation_steps,
            "learning_rate": args_tr.learning_rate,
            "lr_scheduler_type": str(args_tr.lr_scheduler_type),
            "fp16": bool(args_tr.fp16),
            "bf16": bool(args_tr.bf16),
            "evaluation_strategy": str(args_tr.evaluation_strategy),
            "logging_steps": args_tr.logging_steps,
            "save_steps": args_tr.save_steps
        },
        "lora": lora_cfg,
        "final": {
            "train_loss": final_train_loss,
            "eval_loss": eval_metrics.get("eval_loss"),
            "perplexity": eval_metrics.get("perplexity"),
            "epoch": float(trainer.state.epoch) if trainer.state.epoch is not None else None,
            "global_step": int(trainer.state.global_step)
        },
        "history": {"per_epoch": per_epoch, "per_eval": per_eval}
    }
    atomic_write(metrics_path, json.dumps(summary, indent=2))

    prov = {
        "timestamp_utc": int(time.time()),
        "seed": seed,
        "base_model": base,
        "data": {
            "train_path": train_path,
            "val_path": val_path,
            "train_sha256": sha256_file(Path(train_path)),
            "val_sha256": sha256_file(Path(val_path))
        },
        "training": trn,
        "lora": lora_cfg,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "trl": __import__("trl").__version__,
            "peft": __import__("peft").__version__,
        }   
    }

    atomic_write(run_dir / "provenance.json", json.dumps(prov, indent=2))
    print(json.dumps({"ok": True, "run_dir": str(run_dir)}, indent=2))

if __name__ == "__main__":
    main()
