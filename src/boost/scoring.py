"""Answer extraction, normalization, correctness, and bootstrap CIs.

One scoring path is shared by every method so a win cannot come from a method
parsing its own answers more leniently. The normalize key is also the voting
key, so two agents that produce the same value always land on the same bucket.
"""
from __future__ import annotations

import random
import re

_NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def to_num(s: str):
    if s is None:
        return None
    s = str(s).replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def canon(s: str) -> str:
    """Canonical key used both for gold comparison and for voting buckets."""
    n = to_num(s)
    if n is not None:
        if abs(n - round(n)) < 1e-9:
            return str(int(round(n)))
        return repr(round(n, 6))
    return str(s).strip().lower()


def extract_answer(text: str) -> str:
    """Pull a final numeric answer from a chain-of-thought completion."""
    if not text:
        return ""
    m = re.findall(r"answer\s*(?:is|:|=)?\s*\$?(-?[\d,]+\.?\d*)", text, re.I)
    if m:
        return canon(m[-1])
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return canon(m[-1])
    nums = _NUM.findall(text)
    if nums:
        return canon(nums[-1])
    return ""


def is_correct(pred_canon: str, gold_canon: str) -> bool:
    if not pred_canon:
        return False
    if pred_canon == gold_canon:
        return True
    a, b = to_num(pred_canon), to_num(gold_canon)
    if a is not None and b is not None:
        return abs(a - b) < 1e-6
    return False


# --- MATH (latex) answer handling --------------------------------------------
# MATH answers are expressions (fractions, roots, symbols), not plain numbers,
# so they get a dedicated extract + normalize + equality path. sympy gives
# symbolic equivalence as a fallback; antlr is absent so latex is normalized to
# a sympy-parseable form by hand rather than via parse_latex.

def last_boxed(text: str):
    """Return the content of the last balanced \\boxed{...}, or None."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = idx + len("\\boxed")
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    depth, start = 0, i
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j]
    return None


def normalize_math(s: str) -> str:
    """Canonical key for a MATH answer, used for gold, extraction, and voting."""
    if s is None:
        return ""
    s = str(s).strip()
    # keep the content of \text{...}/\mbox{...}, so a word answer like
    # \text{Evelyn} canonicalizes to "evelyn" instead of vanishing to ""
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\s*\{([^{}]*)\}", r"\1", s)
    for a, b in [
        ("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
        ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
        ("\\$", ""), ("\\%", ""), ("%", ""), ("^{\\circ}", ""), ("^\\circ", ""),
        ("\\circ", ""), ("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"),
        ("\\pi", "pi"), ("\\,", ""), ("\\ ", ""),
    ]:
        s = s.replace(a, b)
    # unicode math the model sometimes emits instead of LaTeX
    s = re.sub(r"√\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"√\s*(\d+)", r"sqrt(\1)", s)
    s = s.replace("√", "sqrt").replace("π", "pi").replace("×", "*").replace("÷", "/")
    # \frac{a}{b} -> ((a)/(b)), repeat for nesting
    for _ in range(6):
        new = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\w)", r"sqrt(\1)", s)
    s = s.replace("\\", "")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("$", "").replace(" ", "")
    s = s.rstrip(".").replace(",", "")
    # drop a trailing/leading equals-variable like "x=" in "x=5"
    if s.count("=") == 1:
        s = s.split("=")[-1]
    return s.lower()


def _sympy_equal(a: str, b: str) -> bool:
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations, implicit_multiplication_application,
        )
        tr = standard_transformations + (implicit_multiplication_application,)
        ea = parse_expr(a.replace("^", "**"), transformations=tr)
        eb = parse_expr(b.replace("^", "**"), transformations=tr)
        return sympy.simplify(ea - eb) == 0
    except Exception:
        return False


def extract_math_answer(text: str) -> str:
    """Pull the final MATH answer (boxed preferred, then 'answer is')."""
    if not text:
        return ""
    boxed = last_boxed(text)
    if boxed is not None:
        return normalize_math(boxed)
    m = re.findall(r"answer\s*(?:is|:|=)?\s*\$?([^\n.$]+)", text, re.I)
    if m:
        return normalize_math(m[-1])
    return ""


def is_correct_math(pred: str, gold: str) -> bool:
    if not pred:
        return False
    p, g = normalize_math(pred), normalize_math(gold)
    if p == g and p != "":
        return True
    a, b = to_num(p), to_num(g)
    if a is not None and b is not None:
        return abs(a - b) < 1e-4
    return _sympy_equal(p, g)


def bootstrap_mean_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of a per-problem value list."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return (sum(values) / n, lo, hi)


def paired_bootstrap_diff(a, b, n_boot=2000, alpha=0.05, seed=0):
    """Problem-level paired bootstrap of (mean a - mean b).

    a and b are aligned per-problem correctness lists for two methods on the
    same problems. Returns (point_diff, lo, hi).
    """
    rng = random.Random(seed)
    n = len(a)
    if n == 0 or n != len(b):
        return (0.0, 0.0, 0.0)
    diffs = []
    for _ in range(n_boot):
        d = 0.0
        for _ in range(n):
            j = rng.randrange(n)
            d += a[j] - b[j]
        diffs.append(d / n)
    diffs.sort()
    lo = diffs[int(alpha / 2 * n_boot)]
    hi = diffs[int((1 - alpha / 2) * n_boot)]
    return (sum(a) / n - sum(b) / n, lo, hi)
