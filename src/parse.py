import re, math
from math import comb

BOXED = re.compile(r"\\boxed\{")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")

def last_boxed(text):
    """Content of the last \\boxed{...}, braces balanced; None if absent."""
    starts = [m.end() for m in BOXED.finditer(text)]
    if not starts:
        return None
    i = starts[-1]; depth = 1; j = i
    while j < len(text) and depth:
        if text[j] == "{": depth += 1
        elif text[j] == "}": depth -= 1
        j += 1
    return text[i:j-1] if depth == 0 else None

def to_number(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("\\$", "").replace("$", "").replace("\\!", "")
    s = re.sub(r"\\text\{[^}]*\}", " ", s)
    s = re.sub(r"\\(d?frac)\{(-?\d+)\}\{(\d+)\}", r"\2/\3", s)
    m = NUM.search(s)
    if not m:
        return None
    tok = m.group(0)
    try:
        if "/" in tok:
            a, b = tok.split("/"); return float(a) / float(b)
        return float(tok)
    except (ValueError, ZeroDivisionError):
        return None

def extract_answer(text):
    """Returns (value, source): source is 'boxed', 'last_number' or 'none'."""
    b = last_boxed(text)
    if b is not None:
        v = to_number(b)
        if v is not None:
            return v, "boxed"
    nums = NUM.findall(text.replace(",", ""))
    if nums:
        v = to_number(nums[-1])
        if v is not None:
            return v, "last_number"
    return None, "none"

def gold_answer(solution):
    return float(solution.split("####")[-1].strip().replace(",", ""))

def is_correct(pred, gold, tol=1e-6):
    return pred is not None and abs(pred - gold) <= tol * max(1.0, abs(gold))

def p_no_signal_unbiased(k, K, G):
    """Unbiased estimate of p^G + (1-p)^G from k successes in K draws (needs K >= G)."""
    assert K >= G
    return comb(k, G) / comb(K, G) + comb(K - k, G) / comb(K, G)
