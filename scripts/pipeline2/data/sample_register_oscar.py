#!/usr/bin/env python3
import argparse
import csv
import json
import re
import time
import hashlib
import random
from pathlib import Path
from collections import Counter
from typing import Dict, Tuple, Optional, List, Set

import langid
from datasets import load_dataset


EN_STOP = {
    "the", "and", "of", "to", "in", "is", "that", "it", "for", "on", "with",
    "as", "are", "was", "be", "by", "this", "from", "at", "or", "an", "have",
    "has", "had", "not", "but", "we", "you", "they", "he", "she", "his", "her",
    "their", "our", "will", "would", "can", "could", "should", "if", "then",
    "than", "there", "which", "what", "when", "where", "who", "how", "why"
}


STRICTNESS_PRESETS: Dict[str, Dict[str, float]] = {
    # More permissive (higher recall, lower precision)
    "medium": {
        "langid_min_score": -35.0,
        "ascii_ratio_min": 0.85,
        "letters_ratio_min": 0.50,
        "stop_ratio_min": 0.020,
        "max_http": 10,
        "token_min": 80,
    },
    # Balanced strictness
    "high": {
        "ascii_ratio_min": 0.85,
        "letters_ratio_min": 0.50,
        "stop_ratio_min": 0.02,
        "max_http": 8,
        "token_min": 80,
    },
    # Very strict English precision
    "very_high": {
        "langid_min_score": -22.0,
        "ascii_ratio_min": 0.93,
        "letters_ratio_min": 0.58,
        "stop_ratio_min": 0.035,
        "max_http": 4,
        "token_min": 150,
    },
}


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def tokenize_alpha(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def choose_register(labels: List[str], quotas: Dict[str, int], got: Counter) -> Optional[str]:
    """
    Choose a register among matching labels by greatest remaining need.
    This reduces bias from fixed key order when multi-label rows appear.
    """
    candidates = [k for k in quotas.keys() if k in labels and got[k] < int(quotas[k])]
    if not candidates:
        return None
    # Largest deficit first
    candidates.sort(key=lambda k: (int(quotas[k]) - int(got[k])), reverse=True)
    return candidates[0]


def english_filter(
    text: str,
    min_chars: int,
    preset: Dict[str, float],
) -> Tuple[bool, str, str, float, float, float, float, int]:
    """
    Returns:
      (ok, reason, pred_lang, lang_score, ascii_ratio, letters_ratio, stop_ratio, http_count)
    """
    if not isinstance(text, str):
        return False, "non_string", "unk", -999.0, 0.0, 0.0, 0.0, 0

    t = text.strip()
    if len(t) < min_chars:
        return False, "too_short", "unk", -999.0, 0.0, 0.0, 0.0, 0

    sample = t[:5000]

    # 1) Language ID
    pred_lang, lang_score = langid.classify(sample)
    if pred_lang != "en":
        return False, "lang_not_en", pred_lang, float(lang_score), 0.0, 0.0, 0.0, 0
    # DO NOT threshold on lang_score


    # 2) ASCII ratio (still allow some unicode)
    ascii_ratio = sum(1 for c in t if ord(c) < 128) / max(1, len(t))
    if ascii_ratio < float(preset["ascii_ratio_min"]):
        return False, "ascii_ratio_low", pred_lang, float(lang_score), float(ascii_ratio), 0.0, 0.0, 0

    # 3) Letters density
    letters = sum(1 for c in t if c.isalpha())
    letters_ratio = letters / max(1, len(t))
    if letters_ratio < float(preset["letters_ratio_min"]):
        return False, "letters_ratio_low", pred_lang, float(lang_score), float(ascii_ratio), float(letters_ratio), 0.0, 0

    # 4) Stopword ratio among alphabetic tokens
    toks = tokenize_alpha(t)
    if len(toks) < int(preset["token_min"]):
        return False, "too_few_tokens", pred_lang, float(lang_score), float(ascii_ratio), float(letters_ratio), 0.0, 0

    toks_head = toks[:1200]
    stop_hits = sum(tok in EN_STOP for tok in toks_head)
    stop_ratio = stop_hits / max(1, len(toks_head))
    if stop_ratio < float(preset["stop_ratio_min"]):
        return False, "stop_ratio_low", pred_lang, float(lang_score), float(ascii_ratio), float(letters_ratio), float(stop_ratio), 0

    # 5) Link farm guard
    low = t.lower()
    http_count = low.count("http")
    if http_count > int(preset["max_http"]):
        return False, "too_many_links", pred_lang, float(lang_score), float(ascii_ratio), float(letters_ratio), float(stop_ratio), int(http_count)

    return True, "ok", pred_lang, float(lang_score), float(ascii_ratio), float(letters_ratio), float(stop_ratio), int(http_count)
    

def multi_snippets(text: str, k: int = 400):
    t = re.sub(r"\s+", " ", text).strip()
    n = len(t)
    if n <= k:
        return t, t, t

    start = t[:k]
    mid_start = max(0, n//2 - k//2)
    mid = t[mid_start:mid_start+k]
    end = t[-k:]
    return start, mid, end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--quota-json", required=True,
                    help='e.g. \'{"IN":400,"HI":150,"ID":150,"IP":100,"NA":100,"OP":100}\'')
    ap.add_argument("--dataset", default="TurkuNLP/register_oscar")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-scan", type=int, default=250000)
    ap.add_argument("--min-chars", type=int, default=900)
    ap.add_argument("--shuffle-buffer", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=8)

    ap.add_argument("--strictness", choices=["medium", "high", "very_high"], default="high")
    ap.add_argument("--write-full-text", action="store_true",
                    help="If set, include full source_text_raw in output CSV. Otherwise writes empty string for that column.")

    ap.add_argument("--reject-csv", default=None,
                    help="Optional path to write rejected rows with reasons for auditing.")
    ap.add_argument("--max-reject-log", type=int, default=5000)

    args = ap.parse_args()

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    quotas = json.loads(args.quota_json)
    for k, v in quotas.items():
        if int(v) < 0:
            raise ValueError(f"Quota for {k} must be >= 0, got {v}")

    preset = STRICTNESS_PRESETS[args.strictness]
    got = Counter()
    reject_reasons = Counter()

    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    ds = ds.shuffle(buffer_size=args.shuffle_buffer, seed=args.seed)

    fieldnames = [
    "row_id",
    "oscar_doc_id",
    "labels",
    "language_guess",
    "source_url",
    "source_text_raw",
    "source_text_snippet_start",
    "source_text_snippet_mid",
    "source_text_snippet_end",
    "created_utc",
]


    reject_fieldnames = [
        "scan_idx",
        "reason",
        "pred_lang",
        "lang_score",
        "ascii_ratio",
        "letters_ratio",
        "stop_ratio",
        "http_count",
        "labels",
        "source_url",
        "snippet",
    ]

    scanned = 0
    written = 0
    row_id = 0
    seen_ids: Set[str] = set()
    rejected_logged = 0

    reject_writer = None
    reject_file = None
    if args.reject_csv:
        reject_path = Path(args.reject_csv)
        reject_path.parent.mkdir(parents=True, exist_ok=True)
        reject_file = reject_path.open("w", newline="", encoding="utf-8")
        reject_writer = csv.DictWriter(reject_file, fieldnames=reject_fieldnames)
        reject_writer.writeheader()

    try:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()

            for row in ds:
                scanned += 1
                if scanned > args.max_scan:
                    break

                labels = row.get("labels") or []
                text = row.get("text") or ""
                url_val = row.get("url", "")
                source_url = url_val if isinstance(url_val, str) else ""

                ok, reason, pred_lang, lang_score, ascii_ratio, letters_ratio, stop_ratio, http_count = english_filter(
                    text=text,
                    min_chars=args.min_chars,
                    preset=preset,
                )

                if not ok:
                    reject_reasons[reason] += 1
                    if reject_writer is not None and rejected_logged < args.max_reject_log:
                        snippet = re.sub(r"\s+", " ", (text[:300] if isinstance(text, str) else "")).strip()
                        reject_writer.writerow({
                            "scan_idx": scanned,
                            "reason": reason,
                            "pred_lang": pred_lang,
                            "lang_score": lang_score,
                            "ascii_ratio": ascii_ratio,
                            "letters_ratio": letters_ratio,
                            "stop_ratio": stop_ratio,
                            "http_count": http_count,
                            "labels": ";".join(labels) if isinstance(labels, list) else str(labels),
                            "source_url": source_url,
                            "snippet": snippet,
                        })
                        rejected_logged += 1
                    continue

                if not isinstance(labels, list):
                    continue

                reg = choose_register(labels, quotas=quotas, got=got)
                if reg is None:
                    reject_reasons["quota_or_label_miss"] += 1
                    continue

                doc_id = stable_id(text)
                if doc_id in seen_ids:
                    reject_reasons["duplicate_doc_id"] += 1
                    continue
                seen_ids.add(doc_id)

                row_id += 1
                snippet, snippet_mid, snippet_end = multi_snippets(text, k=400)


                w.writerow({
                    "row_id": row_id,
                    "oscar_doc_id": doc_id,
                    "labels": ";".join(labels),
                    "language_guess": pred_lang,
                    "source_url": source_url,
                    "source_text_raw": text if args.write_full_text else "",
                    "source_text_snippet_start": snippet,
                    "source_text_snippet_mid": snippet_mid,
                    "source_text_snippet_end": snippet_end,
                    "created_utc": int(time.time()),
                })


                got[reg] += 1
                written += 1

                if all(got[k] >= int(quotas[k]) for k in quotas):
                    break

    finally:
        if reject_file is not None:
            reject_file.close()

    print(json.dumps({
        "ok": True,
        "dataset": args.dataset,
        "split": args.split,
        "strictness": args.strictness,
        "thresholds": preset,
        "scanned": scanned,
        "written": written,
        "got": dict(got),
        "remaining": {k: int(quotas[k]) - int(got[k]) for k in quotas},
        "reject_reasons_top": dict(reject_reasons.most_common(15)),
        "out_csv": str(out_path),
        "reject_csv": str(args.reject_csv) if args.reject_csv else None,
        "write_full_text": bool(args.write_full_text),
    }, indent=2))


if __name__ == "__main__":
    main()

