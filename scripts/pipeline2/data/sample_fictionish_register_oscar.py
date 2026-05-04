import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict

import langid
from datasets import load_dataset


# ---------- Fiction-ish heuristics ----------
CHAPTER_RE = re.compile(r"\b(chapter|prologue|epilogue|scene)\b\s*([ivxlcdm]+|\d+)?\b", re.I)
DIALOGUE_RE = re.compile(r'["“”].{12,}["“”]')  # quoted spans
SAID_RE = re.compile(r"\b(he|she|they|i)\s+(said|asked|whispered|shouted|replied|murmured)\b", re.I)
NARR_VOICE_RE = re.compile(r"\b(i|we)\b", re.I)
PAST_TENSE_RE = re.compile(r"\b(was|were|had|walked|looked|felt|turned|opened|closed)\b", re.I)

# Some webby / non-fictiony signals to penalize
NAV_RE = re.compile(r"\b(cookie|privacy policy|terms of service|all rights reserved|subscribe|newsletter)\b", re.I)
LISTICLE_RE = re.compile(r"\b(top \d+|best \d+|how to|step \d+)\b", re.I)
HEAVY_NUM_RE = re.compile(r"\d{4,}|\b\d{2,}\b")  # lots of digits


def fiction_score(text: str) -> float:
    """Cheap, explainable score. Higher == more fiction-like."""
    if not text:
        return -1e9

    t = text.strip()
    # Basic cleanliness: too many URLs / boilerplate => not fiction
    score = 0.0

    # Strong fiction cues
    if CHAPTER_RE.search(t): score += 3.0
    if DIALOGUE_RE.search(t): score += 2.0
    if SAID_RE.search(t): score += 1.5

    # Softer cues
    # Past tense + narrative voice often show up in fiction
    score += 0.5 * min(6, len(PAST_TENSE_RE.findall(t)))
    score += 0.2 * min(8, len(NARR_VOICE_RE.findall(t)))

    # Penalize obvious web boilerplate / how-to / listicle
    if NAV_RE.search(t): score -= 4.0
    if LISTICLE_RE.search(t): score -= 1.5
    score -= 0.2 * min(10, len(HEAVY_NUM_RE.findall(t)))

    # Penalize excessive line noise (common in lyrics/transcripts scraped badly)
    non_letter = sum(1 for c in t if not c.isalnum() and not c.isspace())
    score -= 0.002 * non_letter

    return score


def guess_english(text: str, min_score: float = -40.0) -> bool:
    # langid returns (lang, score) where higher is "more confident" but scores are negative
    lang, score = langid.classify(text[:2000])
    return (lang == "en") and (score >= min_score)


def iter_register_oscar(streaming=True, split="train"):
    # If you used TurkuNLP/register_oscar before, this should match your setup
    return load_dataset("TurkuNLP/register_oscar", split=split, streaming=streaming)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--reject-csv", default=None)

    # Quotas per register code, e.g. {"NA":120,"ID":60,"OP":60}
    ap.add_argument("--quota-json", required=True)

    # Oversample factor: collect this many candidates per needed item before scoring
    ap.add_argument("--oversample-factor", type=int, default=30)

    ap.add_argument("--max-scan", type=int, default=2_000_000)
    ap.add_argument("--min-chars", type=int, default=250)
    ap.add_argument("--shuffle-buffer", type=int, default=200_000)

    # Language filter
    ap.add_argument("--langid-min-score", type=float, default=-40.0)

    # RNG for reproducibility
    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()
    random.seed(args.seed)

    quotas = json.loads(args.quota_json)
    want_regs = set(quotas.keys())

    # We will collect candidates then keep top scoring
    candidates = defaultdict(list)  # reg -> list[(score, row)]
    reject_reasons = Counter()

    ds = iter_register_oscar(streaming=True)

    # Shuffle-ish streaming: maintain a buffer and randomly pop
    buf = []
    scanned = 0

    def push_row(row):
        buf.append(row)
        if len(buf) >= args.shuffle_buffer:
            # randomly yield one to approximate shuffle
            idx = random.randrange(len(buf))
            return buf.pop(idx)
        return None

    def drain():
        while buf:
            idx = random.randrange(len(buf))
            yield buf.pop(idx)

    for row in ds:
        scanned += 1
        if scanned > args.max_scan:
            break

        maybe = push_row(row)
        if maybe is None:
            continue

        labels = maybe.get("labels", [])
        text = maybe.get("text", "")
        doc_id = maybe.get("id", None) or maybe.get("_id", None) or ""

        # Must contain at least one of the desired registers
        regs = [lab for lab in labels if lab in want_regs]
        if not regs:
            reject_reasons["wrong_register"] += 1
            continue

        if not isinstance(text, str) or len(text) < args.min_chars:
            reject_reasons["too_short"] += 1
            continue

        if not guess_english(text, min_score=args.langid_min_score):
            reject_reasons["not_english"] += 1
            continue

        # For each matching register, store as candidate
        # Stop collecting for registers that are already "oversampled enough"
        for reg in regs:
            needed = quotas[reg]
            target_cands = needed * args.oversample_factor
            if len(candidates[reg]) >= target_cands:
                continue

            score = fiction_score(text)
            candidates[reg].append((score, {
                "oscar_doc_id": doc_id,
                "register": reg,
                "labels": ";".join(labels),
                "fiction_score": round(score, 4),
                "text": text,
                "created_utc": int(time.time()),
            }))

    # Drain remaining buffer
    for maybe in drain():
        labels = maybe.get("labels", [])
        text = maybe.get("text", "")
        doc_id = maybe.get("id", None) or maybe.get("_id", None) or ""

        regs = [lab for lab in labels if lab in want_regs]
        if not regs:
            continue
        if not isinstance(text, str) or len(text) < args.min_chars:
            continue
        if not guess_english(text, min_score=args.langid_min_score):
            continue

        for reg in regs:
            needed = quotas[reg]
            target_cands = needed * args.oversample_factor
            if len(candidates[reg]) >= target_cands:
                continue
            score = fiction_score(text)
            candidates[reg].append((score, {
                "oscar_doc_id": doc_id,
                "register": reg,
                "labels": ";".join(labels),
                "fiction_score": round(score, 4),
                "text": text,
                "created_utc": int(time.time()),
            }))

    # Select top-K by score per register
    selected = []
    for reg, need in quotas.items():
        cands = candidates.get(reg, [])
        cands.sort(key=lambda x: x[0], reverse=True)
        keep = [row for _, row in cands[:need]]
        selected.extend(keep)

    # Write outputs
    fieldnames = ["oscar_doc_id", "register", "labels", "fiction_score", "text", "created_utc"]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in selected:
            w.writerow(r)

    print("scanned:", scanned)
    print("selected_total:", len(selected))
    print("selected_by_register:", {r: sum(1 for x in selected if x["register"] == r) for r in quotas})
    print("candidates_by_register:", {r: len(candidates[r]) for r in quotas})
    print("top_reject_reasons:", reject_reasons.most_common(12))


if __name__ == "__main__":
    main()
