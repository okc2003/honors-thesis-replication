#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path

IN_DIR = Path("data/processed/sft")
OUT_DIR = Path("data/processed/sft_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def strip_preamble(text: str, instruction: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.strip()

    # 1) Drop "Your name is <Tag>." preface if present
    t = re.sub(r'^\s*Your name is [^\n]+\.\s*', '', t, flags=re.IGNORECASE)

    # 2) Drop our old system block that quoted the question (if present)
    t = re.sub(
        r'You have been tasked.*?following question:\s*\n\n"[^"]+"\s*\n\nPlease generate.*?\n\n',
        '',
        t,
        flags=re.DOTALL | re.IGNORECASE
    )

    # 3) If the model echoed the instruction at the very top, remove that first paragraph/line
    # Try exact or loose match for the instruction/question
    instr = (instruction or "").strip()
    if instr:
        # exact (case-insensitive)
        pattern_exact = r'^\s*"?{}"?\s*\n+'.format(re.escape(instr))
        t = re.sub(pattern_exact, '', t, flags=re.IGNORECASE)

        # loose: if first line ends with '?', treat as question echo and drop that line
        t = re.sub(r'^\s*["“]?[A-Z][^\n]{5,400}\?\s*["”]?\s*\n+', '', t)

    return t.strip()

def process_file(name: str):
    src = IN_DIR / name
    dst = OUT_DIR / name
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    count_in = count_out = 0
    with open(src, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            count_in += 1
            rec = json.loads(line)
            instr = rec.get("instruction", "")
            out = rec.get("output", "")
            clean = strip_preamble(out, instr)
            rec["output"] = clean
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count_out += 1
        fout.flush(); os.fsync(fout.fileno())
    os.replace(tmp, dst)
    return count_in, count_out

tot = {}
for fname in ("train.jsonl", "val.jsonl", "test.jsonl"):
    ci, co = process_file(fname)
    tot[fname] = {"in": ci, "out": co}

print(json.dumps({"ok": True, "out_dir": str(OUT_DIR), "counts": tot}, indent=2))
