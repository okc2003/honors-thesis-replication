#!/usr/bin/env python3
import argparse, json, os, sys, hashlib, time, uuid, random
from pathlib import Path
import re as _re


def sha256_bytes(b: bytes) -> str:
    h = hashlib.sha256(); h.update(b); return h.hexdigest()


def _strip_preamble(txt: str) -> str:
    if not isinstance(txt, str):
        return ""
    t = txt.strip()

    # Remove "Your name is <Tag>." style preface
    t = _re.sub(r'^\s*Your name is [^\n]+\.\s*', '', t, flags=_re.IGNORECASE)

    # Remove the quoted-question block we injected originally (system prompt)
    t = _re.sub(
        r'You have been tasked.*?following question:\s*\n\n"[^"]+"\s*\n\nPlease generate.*?\n\n',
        '',
        t,
        flags=_re.DOTALL | _re.IGNORECASE
    )

    # If the model echoed the question again verbatim at top, drop that first line/para heuristically
    t = _re.sub(r'^\s*"?[A-Z][^?\n]{10,400}\?\s*"?\s*', '', t)

    return t.strip()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))

def atomic_write_lines(path: Path, lines):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln)
            if not ln.endswith("\n"): f.write("\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def load_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            yield json.loads(line)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="paths to outputs/generation/*/essays.jsonl; default = newest run only")
    ap.add_argument("--outdir", default="data/processed/sft")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_frac", type=float, default=0.90)
    ap.add_argument("--val_frac", type=float, default=0.05)   # test gets the remainder
    args = ap.parse_args()

    root = Path.cwd()
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # Discover runs if not provided
    essay_files = []
    if args.runs:
        for r in args.runs:
            p = Path(r)
            if p.is_dir(): p = p / "essays.jsonl"
            if not p.exists():
                print(f"WARNING: missing {p}", file=sys.stderr); continue
            essay_files.append(p)
    else:
        # newest run only
        gens = sorted((root/"outputs/generation").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not gens:
            print("ERROR: no outputs/generation/* found", file=sys.stderr); sys.exit(2)
        essay_files = [gens[0]/"essays.jsonl"]

    # Load, validate, dedupe (by response sha or full text)
    records = []
    seen_sha = set()
    for ef in essay_files:
        for rec in load_jsonl(ef):
            txt = (rec.get("response_text") or "").strip()
            txt = _strip_preamble(txt)
            txt = _strip_preamble(txt)
            txt = _strip_preamble(txt)
            txt = _strip_preamble(txt)
            if not txt: continue
            # prefer stored checksum if present
            sha = rec.get("checksums",{}).get("sha256_response_text") or sha256_text(txt)
            if sha in seen_sha: continue
            seen_sha.add(sha)

            qid = rec.get("question_id") or ""
            instr = rec.get("prompt_text") or ""
            author_tag = rec.get("author_tag") or ""
            model_name = rec.get("model",{}).get("name")
            model_commit = rec.get("model",{}).get("commit")
            source_run = str(Path(ef).parent)

            # SFT item
            sft = {
                "id": str(uuid.uuid4()),
                "instruction": instr,
                "input": "",
                "output": txt,
                "meta": {
                    "author_tag": author_tag,
                    "question_id": qid,
                    "source_run": source_run,
                    "model_name": model_name,
                    "model_commit": model_commit
                }
            }
            records.append(sft)

    if not records:
        print("ERROR: no valid records loaded", file=sys.stderr); sys.exit(2)

    # Deterministic split by question_id
    random.seed(args.seed)
    # Bucket by question_id
    by_q = {}
    for r in records:
        qid = r["meta"]["question_id"]
        by_q.setdefault(qid, []).append(r)

    qids = list(by_q.keys())
    qids.sort()
    random.shuffle(qids)

    n_q = len(qids)
    n_train = int(n_q * args.train_frac)
    n_val = int(n_q * args.val_frac)
    n_test = n_q - n_train - n_val

    q_train = set(qids[:n_train])
    q_val   = set(qids[n_train:n_train+n_val])
    q_test  = set(qids[n_train+n_val:])

    train, val, test = [], [], []
    for qid, items in by_q.items():
        if qid in q_train: train.extend(items)
        elif qid in q_val: val.extend(items)
        else: test.extend(items)

    # Shuffle within splits (deterministic)
    for part in (train, val, test):
        random.shuffle(part)

    # Write files atomically
    out_train = outdir/"train.jsonl"
    out_val   = outdir/"val.jsonl"
    out_test  = outdir/"test.jsonl"
    atomic_write_lines(out_train, (json.dumps(r, ensure_ascii=False) for r in train))
    atomic_write_lines(out_val,   (json.dumps(r, ensure_ascii=False) for r in val))
    atomic_write_lines(out_test,  (json.dumps(r, ensure_ascii=False) for r in test))

    # Manifest
    sources = [str(p) for p in essay_files]
    manifest = {
        "created_utc": int(time.time()),
        "seed": args.seed,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "counts": {"train": len(train), "val": len(val), "test": len(test), "total": len(records)},
        "num_questions": {"train": len(q_train), "val": len(q_val), "test": len(q_test), "total": n_q},
        "sources": sources,
        "schema": {
            "id":"str", "instruction":"str", "input":"str", "output":"str",
            "meta.author_tag":"str", "meta.question_id":"str", "meta.source_run":"str",
            "meta.model_name":"str", "meta.model_commit":"str"
        }
    }
    tmpm = (outdir/"manifest.json").with_suffix(".json.tmp")
    with open(tmpm, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmpm, outdir/"manifest.json")

    # Dataset card
    card = f"""# SFT dataset

- Built: {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}
- Seed: {args.seed}
- Source runs:
{os.linesep.join('- ' + s for s in sources)}

## Splits (by question_id)
- Train: {len(train)} examples
- Val:   {len(val)} examples
- Test:  {len(test)} examples

## Schema
- instruction: research question
- input: empty (unused)
- output: essay text
- meta: author_tag, question_id, source_run, model_name, model_commit
"""
    with open(outdir/"dataset_card.md", "w", encoding="utf-8") as f:
        f.write(card)

    print(json.dumps({
        "ok": True,
        "out_dir": str(outdir),
        "counts": manifest["counts"],
        "sources": sources
    }, indent=2))

if __name__ == "__main__":
    main()
