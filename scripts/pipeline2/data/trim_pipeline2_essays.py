
#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

SYSTEM_PREFIX_RE = re.compile(r'^\s*You are a helpful assistant\.\s*', re.IGNORECASE)

# Generic bridgey openings that often remain after removing the echoed prompt.
LEADING_FILLER_PATTERNS = [
    re.compile(r'^\s*(sure|certainly|of course|absolutely|glad to help|here(?:\'s| is)|let\'s walk through|below is)\b[^\n]*\n+', re.IGNORECASE),
]

BOTTOM_ANCHOR_PATTERNS = [
    # explicit tails / meta
    re.compile(r'(?im)^\s*\*{0,2}\s*(?:p\.s\.|ps[:.])\s*\*{0,2}'),
    re.compile(r'(?im)^\s*\*{0,2}\s*(?:disclaimer|note|important note|warning|legal notice|copyright|license|terms of service|privacy policy|cookie policy|accessibility statement|code of conduct|contributing|mission|vision|values|support|donate)\b'),
    re.compile(r'(?im)^\s*\*{0,2}\s*(?:best regards|regards|sincerely|stay tuned)\b'),
    re.compile(r'(?im)^\s*\*{0,2}\s*(?:contact us|contact me|contact:|for more information|follow me|follow us|join (?:our )?(?:discord|community)|subscribe|visit our website|open an issue|star this repository)\b'),
    re.compile(r'(?im)^\s*#(?:\s*#\s*#|[A-Za-z][\w-]*)'),   # hashtags / ### tails
    re.compile(r'(?im)^\s*\[End(?: of [^\]]+)?\]\s*$'),
    re.compile(r'(?im)^\s*\[(?:Your|Contact|Phone|Email|Address|Website|Social Media|Date|City|State|Zip Code|Your Name|Your Position|Your Organization|Your Company Name|Your Assistant)[^\]]*\]\s*$'),
    re.compile(r'(?im)^\s*\[(?:Shop Now|Learn More|Contact Us|About Us|FAQs|Privacy Policy|Terms ?& ?Conditions|Customer Service|Returns Policy|Shipping Information|Order Tracking|Wishlist|My Account|Login|Register|Search Bar|Cart Icon|Newsletter[^\]]*|Cookie Consent[^\]]*|Back to Top Button|Product [^\]]+|Checkout[^\]]*|Order [^\]]+|Payment [^\]]+|Billing [^\]]+|Shipping [^\]]+|Help [^\]]+|Live Chat[^\]]*|Account [^\]]+)\]\s*$'),
]

URL_RE = re.compile(r'https?://|www\.', re.IGNORECASE)
HASHTAG_LINE_RE = re.compile(r'^\s*(?:#\w+\s*){2,}$')
BRACKET_UI_RE = re.compile(r'^\s*\[[^\]]+\]\s*$')

def normalize_newlines(text: str) -> str:
    return text.replace('\r\n', '\n').replace('\r', '\n')

def strip_top(text: str, prompt_text: str) -> Tuple[str, List[str]]:
    rules = []
    t = normalize_newlines(text).strip()

    new_t = SYSTEM_PREFIX_RE.sub('', t, count=1)
    if new_t != t:
        rules.append('removed_system_prefix')
        t = new_t.lstrip()

    prompt = normalize_newlines(prompt_text or '').strip()
    if prompt:
        # exact echo at very top
        if t.lower().startswith(prompt.lower()):
            t = t[len(prompt):].lstrip()
            rules.append('removed_exact_prompt_echo')
        else:
            # quoted or lightly punctuated version at the top
            escaped = re.escape(prompt)
            patt = re.compile(r'^\s*[\'"“”`]*' + escaped + r'[\'"“”`]*[:\-\s]*', re.IGNORECASE)
            new_t = patt.sub('', t, count=1)
            if new_t != t:
                t = new_t.lstrip()
                rules.append('removed_fuzzy_prompt_echo')

    # Remove up to two canned helper lines if they occur before the body really starts.
    for _ in range(2):
        changed = False
        for patt in LEADING_FILLER_PATTERNS:
            new_t = patt.sub('', t, count=1)
            if new_t != t:
                t = new_t.lstrip()
                rules.append('removed_leading_filler')
                changed = True
                break
        if not changed:
            break

    return t.strip(), rules

def line_noise_score(line: str) -> int:
    score = 0
    s = line.strip()
    if not s:
        return score
    if URL_RE.search(s):
        score += 2
    if HASHTAG_LINE_RE.match(s):
        score += 2
    if BRACKET_UI_RE.match(s):
        score += 2
    if sum(ch in '#[]@' for ch in s) >= 3:
        score += 1
    if len(set(s)) <= 5 and len(s) >= 30:
        score += 2
    # repetitive emoji / symbol tail
    non_alnum = sum(not c.isalnum() and not c.isspace() for c in s)
    if len(s) > 0 and non_alnum / len(s) > 0.35:
        score += 1
    return score

def looks_like_body_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if BRACKET_UI_RE.match(s):
        return False
    if HASHTAG_LINE_RE.match(s):
        return False
    if len(s) < 4:
        return False
    # strong prose-ish signal
    alpha = sum(c.isalpha() for c in s)
    return alpha >= 12

def strip_bottom(text: str) -> Tuple[str, List[str]]:
    t = normalize_newlines(text).strip()
    rules = []

    # First: direct anchored truncation on clear tail markers.
    anchor_positions = []
    for patt in BOTTOM_ANCHOR_PATTERNS:
        m = patt.search(t)
        if m:
            anchor_positions.append((m.start(), patt.pattern))
    if anchor_positions:
        cut = min(pos for pos, _ in anchor_positions)
        if cut > 0:
            t = t[:cut].rstrip()
            rules.append('removed_anchor_tail')
            return t, rules

    # Second: from bottom upward, peel off noisy footer blocks conservatively.
    lines = t.split('\n')
    keep_end = len(lines)
    removed_any = False
    consecutive_noise = 0

    for i in range(len(lines) - 1, -1, -1):
        ln = lines[i]
        score = line_noise_score(ln)
        if not ln.strip():
            if removed_any:
                keep_end = i
            continue

        if score >= 2:
            removed_any = True
            consecutive_noise += 1
            keep_end = i
            continue

        # If we already entered a noisy footer, allow a short bridge line to go too.
        if removed_any and consecutive_noise >= 2 and score >= 1:
            keep_end = i
            continue

        # stop once we hit plausible body text
        if looks_like_body_line(ln):
            break

    if removed_any and keep_end < len(lines):
        t = '\n'.join(lines[:keep_end]).rstrip()
        rules.append('removed_noisy_footer_block')

    return t.strip(), rules

def clean_response(response_text: str, prompt_text: str) -> Tuple[str, List[str]]:
    t, top_rules = strip_top(response_text, prompt_text)
    t2, bottom_rules = strip_bottom(t)
    all_rules = top_rules + bottom_rules
    return t2, all_rules

def process_file(in_path: Path, out_path: Path, log_rows: List[Dict[str, Any]], overwrite: bool = False) -> None:
    if out_path.exists() and not overwrite:
        raise FileExistsError(f'{out_path} already exists. Use --overwrite to replace.')

    data = json.loads(in_path.read_text(encoding='utf-8'))
    response_text = data.get('response_text', '')
    prompt_text = data.get('prompt_text', '')

    cleaned, rules = clean_response(response_text, prompt_text)

    cleaned_data = dict(data)
    cleaned_data['response_text_trimmed'] = cleaned
    cleaned_data['trim_rules_fired'] = rules
    cleaned_data['trim_stats'] = {
        'orig_chars': len(response_text or ''),
        'trimmed_chars': len(cleaned or ''),
        'chars_removed': max(0, len(response_text or '') - len(cleaned or '')),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cleaned_data, ensure_ascii=False, indent=2), encoding='utf-8')

    log_rows.append({
        'file': str(in_path),
        'question_id': data.get('question_id', ''),
        'generation_index': data.get('generation_index', ''),
        'chars_removed': cleaned_data['trim_stats']['chars_removed'],
        'rules': '|'.join(rules),
    })

def main() -> None:
    ap = argparse.ArgumentParser(description='Trim prompt echoes from the top and boilerplate add-on sections from the bottom of per-essay JSON files.')
    ap.add_argument('--input-dir', required=True, help='Directory containing per-essay .json files.')
    ap.add_argument('--output-dir', required=True, help='Directory to write cleaned .json files.')
    ap.add_argument('--glob', default='*.json', help='Glob pattern for input files (default: *.json).')
    ap.add_argument('--recursive', action='store_true', help='Recurse through subdirectories.')
    ap.add_argument('--overwrite', action='store_true', help='Overwrite output files if they already exist.')
    ap.add_argument('--log-csv', default=None, help='Optional CSV log path.')
    args = ap.parse_args()

    in_root = Path(args.input_dir)
    out_root = Path(args.output_dir)

    if args.recursive:
        files = sorted(in_root.rglob(args.glob))
    else:
        files = sorted(in_root.glob(args.glob))

    if not files:
        raise SystemExit(f'No files matched under {in_root} with pattern {args.glob}')

    log_rows: List[Dict[str, Any]] = []
    for in_path in files:
        rel = in_path.relative_to(in_root)
        out_path = out_root / rel
        process_file(in_path, out_path, log_rows, overwrite=args.overwrite)

    if args.log_csv:
        import csv
        log_path = Path(args.log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['file', 'question_id', 'generation_index', 'chars_removed', 'rules'])
            w.writeheader()
            w.writerows(log_rows)

    print(json.dumps({
        'ok': True,
        'files_processed': len(log_rows),
        'output_dir': str(out_root),
        'log_csv': args.log_csv,
    }, indent=2))

if __name__ == '__main__':
    main()
