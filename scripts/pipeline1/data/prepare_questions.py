import argparse, json, hashlib, os, sys, uuid, time
from pathlib import Path
import pandas as pd

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def write_atomic(path: Path, df: pd.DataFrame):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)  # atomic rename on POSIX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--run-tag", default="questions")
    args = ap.parse_args()

    in_path = Path(args.input_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV (UTF-8 assumed; Excel-export usually fine)
    df = pd.read_csv(in_path)

    # Validate expected columns (case-insensitive)
    cols = {c.lower(): c for c in df.columns}
    required = ["journal","title","author","rq","link"]
    missing = [c for c in required if c not in cols]
    if missing:
        print(f"ERROR: Missing columns {missing}. Found: {list(df.columns)}", file=sys.stderr)
        sys.exit(2)

    # Normalize column names (lowercase) and strip whitespace
    df = df.rename(columns={cols[k]:k for k in required})
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

    # Clean/prepare fields
    # - prompt_text comes from rq
    # - strip obviously non-http links (e.g., chrome-extension://) but preserve in meta
    def clean_link(s):
        if not isinstance(s, str): return ""
        s = s.strip()
        return s if s.startswith("http://") or s.startswith("https://") else ""

    # Build processed frame
    out_rows = []
    for _, row in df.iterrows():
        prompt = row["rq"] if isinstance(row["rq"], str) else ""
        meta = {
            "journal": row.get("journal",""),
            "title":   row.get("title",""),
            "author":  row.get("author",""),
            "raw_link": row.get("link",""),
        }
        out_rows.append({
            "id": str(uuid.uuid4()),
            "prompt_text": prompt,
            "meta": json.dumps(meta, ensure_ascii=False),
            "source_sha256": sha256_text(prompt),
            "created_utc": int(time.time()),
            "link": clean_link(row.get("link","")),
        })
    out = pd.DataFrame(out_rows)

    # Deterministic ordering
    out = out[["id","prompt_text","meta","source_sha256","created_utc","link"]]

    # Write Parquet atomically
    pq_path = out_dir / "questions.parquet"
    write_atomic(pq_path, out)

    # Manifest with schema & counts
    manifest = {
        "source_csv": str(in_path),
        "output_parquet": str(pq_path),
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "schema": {c: str(out[c].dtype) for c in out.columns},
        "created_utc": int(time.time()),
        "source_file_sha256": hashlib.sha256(Path(in_path).read_bytes()).hexdigest(),
        "notes": "Prompt text derived from CSV column 'RQ'. Links preserved in meta; only http(s) kept in 'link'.",
    }
    # Atomic write manifest
    mpath = out_dir / "manifest.json"
    tmpm = mpath.with_suffix(".json.tmp")
    with open(tmpm, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmpm, mpath)

    print(json.dumps({
        "ok": True,
        "out_parquet": str(pq_path),
        "manifest": str(mpath),
        "rows": len(out)
    }, indent=2))

if __name__ == "__main__":
    main()
