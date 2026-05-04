#!/usr/bin/env python3
import argparse, os, sys, json, time, uuid, hashlib, shutil, math, re
from pathlib import Path

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
# Allow nondeterministic ops to WARN instead of ERROR (for top-p cumsum)
if hasattr(torch, 'set_deterministic_debug_mode'):
    try:
        torch.set_deterministic_debug_mode('warn')
    except Exception:
        pass
import pandas as pd

# deps ensured in setup
import yaml  # PyYAML
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------- helpers ----------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def fsync_file(fobj):
    fobj.flush()
    os.fsync(fobj.fileno())

def atomic_write_text(path: Path, text: str, mode: str = "w", encoding="utf-8"):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, mode, encoding=encoding) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def make_run_dir(root: Path, tag: str) -> Path:
    ts = time.strftime("%Y-%m-%dT%H%MZ", time.gmtime())
    safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", tag.strip())
    run_dir = root / f"{ts}-{safe_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    return run_dir

def stable_hash_to_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)

def idx_to_letter(i: int) -> str:
    # 0->A, 1->B, ... wrap after Z if ever needed
    return chr(ord('A') + (i % 26))

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--adapter", default=None, help="Optional PEFT/LoRA adapter dir")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(open(cfg_path, "r"))

    # ----- load config values -----
    model_repo = cfg["model"]["repo_id"]
    model_dir  = cfg["model"]["model_dir"]
    dtype      = cfg["model"].get("dtype", "float16")
    device_map = cfg["model"].get("device_map", "auto")

    data_parquet   = Path(cfg["data"]["questions_parquet"])
    essays_per_q   = int(cfg["data"].get("essays_per_prompt", 1))
    generation_idx = int(cfg["data"].get("generation_index", 0))
    prompt_field   = cfg["data"].get("prompt_field", "prompt_text")

    system_prompt_file = Path(cfg["prompting"]["system_prompt_file"])
    use_chat_template  = bool(cfg["prompting"].get("use_chat_template", True))

    decode = cfg["decode"]
    temperature         = float(decode.get("temperature", 0.7))
    top_p               = float(decode.get("top_p", 0.9))
    repetition_penalty  = float(decode.get("repetition_penalty", 1.05))
    max_new_tokens      = int(decode.get("max_new_tokens", 1400))
    do_sample           = bool(decode.get("do_sample", True))

    det = cfg["determinism"]
    seed_py   = int(det.get("seed_python", 42))
    seed_np   = int(det.get("seed_numpy", 42))
    seed_torch= int(det.get("seed_torch", 42))
    cudnn_det = bool(det.get("cudnn_deterministic", True))
    use_det_alg = bool(det.get("use_deterministic_algorithms", True))
    allow_tf32_matmul = bool(det.get("allow_tf32_matmul", False))
    allow_tf32_cudnn  = bool(det.get("allow_tf32_cudnn", False))

    out_cfg = cfg["output"]
    run_tag   = out_cfg.get("run_tag", "essays")
    out_root  = Path(out_cfg.get("out_root", "outputs/generation"))
    write_csv = bool(out_cfg.get("write_csv", True))
    write_samples = bool(out_cfg.get("write_samples", True))
    samples_count = int(out_cfg.get("samples_count", 5))
    flush_every   = int(out_cfg.get("flush_every", 10))

    # ----- determinism & seeds -----
    import random, numpy as np
    random.seed(seed_py)
    np.random.seed(seed_np)
    torch.manual_seed(seed_torch)
    torch.cuda.manual_seed_all(seed_torch)

    torch.backends.cudnn.deterministic = cudnn_det
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(False)

    torch.backends.cuda.matmul.allow_tf32 = allow_tf32_matmul
    torch.backends.cudnn.allow_tf32 = allow_tf32_cudnn

    # ----- io & provenance basics -----
    run_dir = make_run_dir(out_root, run_tag)
    out_jsonl = run_dir / "essays.jsonl"
    out_csv   = run_dir / "essays.csv"
    prov_path = run_dir / "provenance.json"
    samples_dir = run_dir / "samples"
    logs_dir    = run_dir / "logs"
    items_dir = run_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)


    # ensure disk has space (rough heuristic)
    statv = os.statvfs(run_dir)
    free_gb = (statv.f_bavail * statv.f_frsize) / (1<<30)
    if free_gb < 5:
        print(f"WARNING: low free space (~{free_gb:.2f} GB).", file=sys.stderr)

    # ----- load dataset & names -----
    if not data_parquet.exists():
        print(f"ERROR: missing {data_parquet}", file=sys.stderr); sys.exit(2)

    df = pd.read_parquet(data_parquet)
    if "id" not in df.columns:
        print("ERROR: dataset needs an 'id' column", file=sys.stderr); sys.exit(2)
    if prompt_field not in df.columns:
        print(f"ERROR: dataset missing prompt field '{prompt_field}'", file=sys.stderr); sys.exit(2)

    names_path = Path("configs/generation/author_names.txt")
    name_list = [ln.strip() for ln in names_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not name_list:
        print("ERROR: author_names.txt empty", file=sys.stderr); sys.exit(2)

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
    else:
        model = base_model

    # Prefer deterministic attention path
    try:
        model.config.attn_implementation = "eager"
    except Exception:
        pass

    # Resolve base model commit from our museum manifest
    manifest_path = Path("models/manifest.json")
    base_commit = None
    if manifest_path.exists():
        try:
            man = json.loads(manifest_path.read_text())
            entry = man.get("mistral-7b-instruct-v0.3") or {}
            base_commit = entry.get("commit_sha")
        except Exception:
            pass

    # Load system prompt template
    sys_tpl = system_prompt_file.read_text(encoding="utf-8")
    prompt_sha = sha256_text(sys_tpl)


    # Prepare writers (atomic temp file)
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    f_jsonl = open(tmp_jsonl, "w", encoding="utf-8")

    # Records for CSV
    csv_min_rows = []

    total = len(df) * essays_per_q
    started_ts = int(time.time())
    wrote = 0

    for row_idx, row in df.iterrows():
        qid = str(row["id"])
        question = row[prompt_field] or ""
        # deterministic name mapping
        name_idx = stable_hash_to_int(qid) % len(name_list)
        base_name = name_list[name_idx]

        for iter_idx in range(essays_per_q):
            # Build author tag like "Sarah B.E"
            gen_letter = idx_to_letter(generation_idx)
            iter_letter = idx_to_letter(iter_idx)
            author_tag = f"{base_name} {gen_letter}.{iter_letter}"

            # Messages for chat template
            system_text = sys_tpl.replace("{{AUTHOR_TAG}}", author_tag)
            messages = [
                {"role":"system", "content": system_text},
                {"role":"user",   "content": str(question)}
            ]

            # Render prompt via tokenizer chat template
            if hasattr(tok, "apply_chat_template") and use_chat_template:
                prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tok(prompt_text, return_tensors="pt").to(model.device)
            else:
                # Fallback: basic concat
                prompt_text = system_text + "\n\n" + str(question) + "\n\n"
                inputs = tok(prompt_text, return_tensors="pt").to(model.device)

            # Per-sample seed to diversify deterministically
            per_seed = seed_torch + row_idx * essays_per_q + iter_idx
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
                    use_cache=True)
            gen_text = tok.decode(out[0], skip_special_tokens=True)

            # Heuristic: strip the prompt prefix if it's echoed
            if gen_text.startswith(prompt_text[:80]):
                gen_text = gen_text[len(prompt_text):].lstrip()
                
            # Additional cleanup: if model echoed the system prompt itself
            if gen_text.startswith(system_text):
                gen_text = gen_text[len(system_text):].lstrip()
                
            # Strip echoed user question (exact, quoted, or with flexible whitespace)
            qt = str(question).strip()
            if qt:
                # 1) exact match
                if gen_text.startswith(qt):
                    gen_text = gen_text[len(qt):].lstrip()
                else:
                    # 2) quoted variants
                    for qmark in ('"', '“', '”', "'"):
                        pref = f"{qmark}{qt}{qmark}"
                        if gen_text.startswith(pref):
                            gen_text = gen_text[len(pref):].lstrip()
                            break
                    else:
                        # 3) whitespace-flexible, case-insensitive front paragraph removal
                        import re as _re
                        qt_ws = _re.escape(qt).replace(r"\ ", r"\s+")
                        pat = _re.compile(rf'^\s*["“”\']?\s*{qt_ws}\s*["“”\']?\s*', _re.IGNORECASE)
                        gen_text2 = pat.sub('', gen_text, count=1).lstrip()
                        if len(gen_text2) < len(gen_text):
                            gen_text = gen_text2



            rec_id = str(uuid.uuid4())
            response_sha = sha256_text(gen_text)
            ended_ts = int(time.time())

            record = {
                "id": rec_id,
                "question_id": qid,
                "author_tag": author_tag,
                "prompt_text": str(question),
                "messages": messages,
                "model": {
                    "name": model_repo,
                    "path": model_dir,
                    "commit": base_commit,
                    "adapter_dir": args.adapter or None
                },
                "gen_params": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "seed_base": seed_torch,
                    "seed_effective": per_seed
                },
                "response_text": gen_text,
                "timings": {"started": started_ts, "ended": ended_ts},
                "checksums": {"sha256_response_text": response_sha},
                "provenance_ref": "provenance.json",
                "system_prompt_sha256": prompt_sha

            }

            f_jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            wrote += 1
            if (wrote % flush_every) == 0:
                f_jsonl.flush()
                os.fsync(f_jsonl.fileno())
                
            # ---- per-essay JSON file ----
            safe_author = author_tag.replace(" ", "_").replace(".", "")
            fname = f"{qid}_{iter_idx:02d}_{safe_author}.json"

            # atomic write
            atomic_write_text(items_dir / fname, json.dumps(record, ensure_ascii=False, indent=2))


            # CSV minimal row
            csv_min_rows.append({
                "id": rec_id,
                "question_id": qid,
                "author_tag": author_tag,
                "response_sha256": response_sha
            })

            # Write a few readable samples
            if write_samples and len(os.listdir(samples_dir)) < samples_count:
                sample_name = f"{wrote:05d}_{author_tag.replace(' ','_').replace('.','')}.txt"
                atomic_write_text(Path(samples_dir)/sample_name, gen_text)

    # Close and atomically place JSONL
    f_jsonl.close()
    os.replace(tmp_jsonl, out_jsonl)

    # Write CSV if requested
    if write_csv and csv_min_rows:
        tmp_csv = out_csv.with_suffix(".csv.tmp")
        pd.DataFrame(csv_min_rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, out_csv)

    # ----- provenance -----
    # dataset hash
    ds_sha = sha256_file(data_parquet)
    # config hash
    cfg_sha = sha256_file(cfg_path)
    # software snapshot (minimal)
    prov = prov = {
    "timestamp_utc": int(time.time()),
    "run_tag": run_tag,
    "dataset": {
        "path": str(data_parquet),
        "sha256": ds_sha,
        "rows": int(len(df))
    },
    "config": {
        "path": str(cfg_path),
        "sha256": cfg_sha
    },
    "determinism": {
        "seed_python": seed_py,
        "seed_numpy": seed_np,
        "seed_torch": seed_torch,
        "cudnn_deterministic": cudnn_det,
        "use_deterministic_algorithms": use_det_alg,
        "allow_tf32_matmul": allow_tf32_matmul,
        "allow_tf32_cudnn": allow_tf32_cudnn
    },
    "model": {
        "repo_id": model_repo,
        "dir": model_dir,
        "commit": base_commit
    },
    "adapter": {"path": args.adapter} if args.adapter else None,
    "system_prompt_sha256": prompt_sha,
    "software": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__
    },
    "notes": "Essays generated for discourse analysis. No extra guardrails beyond base model."
}

    atomic_write_text(prov_path, json.dumps(prov, indent=2))

    print(json.dumps({
        "ok": True,
        "run_dir": str(run_dir),
        "jsonl": str(out_jsonl),
        "csv": str(out_csv) if write_csv else None,
        "samples_dir": str(samples_dir),
        "count": wrote
    }, indent=2))
    
       # --- Quick provenance summary ---
    import numpy as np
    lengths = []
    with open(out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                txt = rec.get("response_text", "")
                if txt:
                    lengths.append(len(txt.split()))
            except json.JSONDecodeError:
                continue

    if lengths:
        summary = {
            "count": len(lengths),
            "mean_length": float(np.mean(lengths)),
            "std_length": float(np.std(lengths)),
            "min_length": int(np.min(lengths)),
            "max_length": int(np.max(lengths))
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
