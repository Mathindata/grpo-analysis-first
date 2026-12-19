import re
from scipy.stats import binomtest

def strip_math(s):
    s = s.strip().strip("$").replace(" ", "")
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
                 ("^{\\circ}", ""), ("^\\circ", ""), ("\\%", ""), ("%", "")]:
        s = s.replace(a, b)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".")

def math_equal(pred_str, gold_str):
    """MATH-500 check: math_verify if installed, else normalized string or numeric match (a lower bound)."""
    if pred_str is None:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold_str + "$"), parse("$" + pred_str + "$")))
    except Exception:
        a, b = strip_math(pred_str), strip_math(gold_str)
        if a == b:
            return True
        try:
            return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
        except ValueError:
            return False

def mcnemar(base, new):
    """Paired comparison on the same questions. base, new: lists of 0/1. Exact two-sided test."""
    b = sum(1 for x, y in zip(base, new) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(base, new) if x == 0 and y == 1)
    p = binomtest(c, b + c, 0.5).pvalue if b + c else 1.0
    n = len(base)
    return dict(n=n, base_acc=sum(base) / n, new_acc=sum(new) / n, diff=(c - b) / n, lost=b, gained=c, p_value=p)
