#!/usr/bin/env python3
import argparse, json, time, hashlib, os, sys
from pathlib import Path

import pandas as pd

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_atomic_parquet(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-xlsx", required=True, help="Path to Question_Repo.xlsx")
    ap.add_argument("--sheet", default="Repo", help="Sheet name (default: Repo)")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--out-name", default="questions_repo.parquet")
    ap.add_argument("--require-nonempty-question", action="store_true",
                    help="If set, error if any Question cells are empty.")
    args = ap.parse_args()

    in_path = Path(args.input_xlsx)
    if not in_path.exists():
        print(f"ERROR: missing input file: {in_path}", file=sys.stderr)
        sys.exit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / args.out_name

    df = pd.read_excel(in_path, sheet_name=args.sheet)

    required_cols = ["Question ID", "Question Genre", "Question Type", "Snippet", "Question"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"ERROR: Missing columns in sheet '{args.sheet}': {missing}", file=sys.stderr)
        print(f"Found columns: {list(df.columns)}", file=sys.stderr)
        sys.exit(2)

    # Normalize
    df = df[required_cols].copy()
    for c in required_cols:
        df[c] = df[c].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Question ID -> string (stable, human-readable)
    df["Question ID"] = df["Question ID"].apply(lambda x: str(x).strip())

    # If you want: enforce filled questions at run time
    if args.require_nonempty_question:
        empties = df["Question"].isna() | (df["Question"].astype(str).str.strip() == "")
        if empties.any():
            bad = df.loc[empties, "Question ID"].head(20).tolist()
            print(f"ERROR: {int(empties.sum())} empty Question cells. Example IDs: {bad}", file=sys.stderr)
            sys.exit(2)

    # Build output schema expected by generator
    out = pd.DataFrame({
        "id": df["Question ID"],                      # stable question id
        "prompt_text": df["Question"].fillna(""),     # the actual prompt/question
        "question_genre": df["Question Genre"].fillna(""),
        "question_type": df["Question Type"].fillna(""),
        "snippet": df["Snippet"].fillna(""),
        "source_xlsx": str(in_path),
        "source_sheet": args.sheet,
        "created_utc": int(time.time()),
    })

    # Deterministic ordering by id (so diffs are stable)
    out = out.sort_values("id", kind="stable").reset_index(drop=True)

    write_atomic_parquet(out, out_pq)

    manifest = {
        "created_utc": int(time.time()),
        "input_xlsx": str(in_path),
        "input_sha256": sha256_file(in_path),
        "sheet": args.sheet,
        "rows": int(len(out)),
        "output_parquet": str(out_pq),
        "schema": {c: str(out[c].dtype) for c in out.columns},
        "notes": "questions_repo.parquet built from Excel Repo sheet. id=Question ID, prompt_text=Question.",
    }
    mpath = out_dir / "questions_repo.manifest.json"
    tmpm = mpath.with_suffix(".json.tmp")
    with tmpm.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmpm, mpath)

    print(json.dumps({"ok": True, "out_parquet": str(out_pq), "rows": int(len(out))}, indent=2))

if __name__ == "__main__":
    main()
