#!/usr/bin/env python3
import argparse, json, os, re, sys, time, hashlib
from pathlib import Path

import torch
import pandas as pd
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def make_run_dir(root: Path, tag: str) -> Path:
    ts = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime())
    safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", tag.strip())
    run_dir = root / f"{ts}-{safe_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "items").mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    return run_dir

def stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # ----- config -----
    model_dir  = cfg["model"]["model_dir"]
    model_repo = cfg["model"].get("repo_id", "")
    dtype      = cfg["model"].get("dtype", "float16")
    device_map = cfg["model"].get("device_map", "auto")

    data_pq     = Path(cfg["data"]["questions_parquet"])
    prompt_col  = cfg["data"].get("prompt_field", "prompt_text")
    qid_col     = cfg["data"].get("id_field", "id")
    gen_idx     = int(cfg["data"].get("generation_index", 0))
    per_q       = int(cfg["data"].get("essays_per_prompt", 1))

    system_text = cfg.get("prompting", {}).get("system_text", "You are a helpful assistant.")
    use_chat_template = bool(cfg.get("prompting", {}).get("use_chat_template", True))

    decode = cfg["decode"]
    temperature        = float(decode.get("temperature", 0.7))
    top_p              = float(decode.get("top_p", 0.9))
    repetition_penalty = float(decode.get("repetition_penalty", 1.05))
    max_new_tokens     = int(decode.get("max_new_tokens", 1400))
    do_sample          = bool(decode.get("do_sample", True))

    det = cfg.get("determinism", {})
    seed_base = int(det.get("seed_torch", 42))
    torch.manual_seed(seed_base); torch.cuda.manual_seed_all(seed_base)

    out_cfg   = cfg["output"]
    out_root  = Path(out_cfg.get("out_root", "outputs/generation"))
    run_tag   = out_cfg.get("run_tag", f"repo-g{gen_idx}")
    samples_n = int(out_cfg.get("samples_count", 10))

    # ----- IO -----
    if not data_pq.exists():
        print(f"ERROR: missing questions parquet: {data_pq}", file=sys.stderr)
        sys.exit(2)

    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(out_root, run_tag)
    out_jsonl = run_dir / "essays.jsonl"
    prov_path = run_dir / "provenance.json"
    items_dir = run_dir / "items"
    samples_dir = run_dir / "samples"

    # ----- load data -----
    df = pd.read_parquet(data_pq)
    for col in (qid_col, prompt_col):
        if col not in df.columns:
            print(f"ERROR: missing column '{col}' in {data_pq}. Found: {list(df.columns)}", file=sys.stderr)
            sys.exit(2)

    # ----- load model -----
    torch_dtype = torch.float16 if str(dtype).lower() in ("fp16","float16","half") else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        device_map=device_map
    )

    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, args.adapter)
        adapter_dir = args.adapter
    else:
        model = base_model
        adapter_dir = None

    # Prefer deterministic attention path if possible
    try:
        model.config.attn_implementation = "eager"
    except Exception:
        pass

    # ----- generation loop -----
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    f = tmp_jsonl.open("w", encoding="utf-8")

    wrote = 0
    started_utc = int(time.time())

    for i, row in df.iterrows():
        qid = str(row[qid_col]).strip()
        prompt = str(row[prompt_col] or "").strip()

        # Skip empty prompts until you fill the sheet
        if not prompt:
            continue

        for sidx in range(per_q):
            # Stable sample id: question + generation + sample index
            sample_id = f"{qid}_g{gen_idx}_s{sidx:02d}" if per_q > 1 else f"{qid}_g{gen_idx}"

            messages = []
            if system_text:
                messages.append({"role": "system", "content": system_text})
            messages.append({"role": "user", "content": prompt})

            if hasattr(tok, "apply_chat_template") and use_chat_template:
                prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                # fallback concat
                prompt_text = (system_text + "\n\n" if system_text else "") + prompt + "\n\n"

            inputs = tok(prompt_text, return_tensors="pt").to(model.device)

            # Deterministic-but-distinct per (qid, gen, sidx)
            per_seed = seed_base + (stable_int(f"{qid}|{gen_idx}|{sidx}") % 1_000_000_000)
            torch.manual_seed(per_seed); torch.cuda.manual_seed_all(per_seed)

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )

            gen_text = tok.decode(out[0], skip_special_tokens=True)

            # Light echo-strip: remove prompt prefix if it got copied
            if gen_text.startswith(prompt_text[:80]):
                gen_text = gen_text[len(prompt_text):].lstrip()

            rec = {
                "id": sample_id,                 # NEW primary id
                "question_id": qid,
                "generation_index": gen_idx,
                "sample_index": sidx,
                "prompt_text": prompt,
                "messages": messages,
                "model": {
                    "name": model_repo,
                    "path": model_dir,
                    "adapter_dir": adapter_dir,
                },
                "gen_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "seed_effective": per_seed,
                },
                "response_text": gen_text,
                "checksums": {"sha256_response_text": sha256_text(gen_text)},
                "timings": {"started_utc": started_utc, "ended_utc": int(time.time())},
                "provenance_ref": "provenance.json",
            }

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # per-item JSON
            atomic_write_text(items_dir / f"{sample_id}.json", json.dumps(rec, ensure_ascii=False, indent=2))

            wrote += 1
            # small set of readable samples
            if len(list(samples_dir.glob("*.txt"))) < samples_n:
                atomic_write_text(samples_dir / f"{sample_id}.txt", gen_text)

    f.close()
    os.replace(tmp_jsonl, out_jsonl)

    prov = {
        "created_utc": int(time.time()),
        "run_tag": run_tag,
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "dataset_path": str(data_pq),
        "dataset_sha256": sha256_file(data_pq),
        "generation_index": gen_idx,
        "essays_per_prompt": per_q,
        "system_text": system_text,
        "model_dir": model_dir,
        "adapter_dir": adapter_dir,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        },
        "count_written": wrote,
        "notes": "Repo v2 generator: prompts are just the Question text; ids are question_id + generation.",
    }
    atomic_write_text(prov_path, json.dumps(prov, indent=2))

    print(json.dumps({"ok": True, "run_dir": str(run_dir), "count": wrote, "jsonl": str(out_jsonl)}, indent=2))

if __name__ == "__main__":
    main()
