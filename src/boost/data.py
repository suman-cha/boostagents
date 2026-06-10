"""GSM8K loader.

Downloads the raw train and test jsonl from the official grade-school-math repo
once, caches them locally, and exposes a list of Problem records. Each record
carries the question, the gold final answer, and the full worked solution so a
specialist can use a train problem as a hard-example few-shot exemplar.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from .scoring import canon, to_num

_RAW = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"


@dataclass
class Problem:
    id: str
    question: str
    solution: str        # full worked solution, without the "#### answer" line
    gold: str            # canonical gold answer string
    gold_num: float | None


def _gold_from_answer(answer_field: str) -> str:
    m = re.search(r"####\s*(.+?)\s*$", answer_field.strip())
    return (m.group(1) if m else answer_field).strip()


def _download(split: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"gsm8k_{split}.jsonl")
    if not os.path.exists(path):
        urllib.request.urlretrieve(_RAW.format(split=split), path)
    return path


def load_gsm8k(split: str, cache_dir: str) -> list[Problem]:
    path = _download(split, cache_dir)
    problems: list[Problem] = []
    with open(path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            raw_gold = _gold_from_answer(row["answer"])
            solution = re.split(r"####", row["answer"])[0].strip()
            problems.append(
                Problem(
                    id=f"{split}-{i}",
                    question=row["question"].strip(),
                    solution=solution,
                    gold=canon(raw_gold),
                    gold_num=to_num(raw_gold),
                )
            )
    return problems


def slice_problems(problems: list[Problem], n: int, offset: int) -> list[Problem]:
    return problems[offset:offset + n]


# --- MATH --------------------------------------------------------------------
# Eval on HuggingFaceH4/MATH-500 (test-only, has a clean `answer` field). Fit on
# the original Hendrycks MATH train split (gold parsed from the \boxed in the
# solution). The two are disjoint corpora, satisfying the frozen-after-fit
# contract (G3): no evaluated problem's answer is ever read during fitting.

def _load_math_eval(n: int, offset: int) -> list[Problem]:
    from datasets import load_dataset
    from .scoring import normalize_math, to_num
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = ds.select(range(offset, min(offset + n, len(ds))))
    out = []
    for i, r in enumerate(rows):
        gold = normalize_math(r["answer"])
        out.append(Problem(
            id=f"math500-{offset + i}", question=r["problem"].strip(),
            solution=r.get("solution", "").strip(), gold=gold, gold_num=to_num(gold),
        ))
    return out


def _load_math_train(n: int, offset: int) -> list[Problem]:
    from datasets import load_dataset
    from .scoring import last_boxed, normalize_math, to_num
    ds = load_dataset("EleutherAI/hendrycks_math", "algebra", split="train")
    out, idx = [], offset
    # walk forward until we collect n problems with a parseable boxed gold
    while len(out) < n and idx < len(ds):
        r = ds[idx]
        boxed = last_boxed(r["solution"])
        idx += 1
        if boxed is None:
            continue
        gold = normalize_math(boxed)
        if not gold:
            continue
        out.append(Problem(
            id=f"mathtrain-{idx - 1}", question=r["problem"].strip(),
            solution=r["solution"].strip(), gold=gold, gold_num=to_num(gold),
        ))
    return out


def load_split(dataset: str, split: str, n: int, offset: int, cache_dir: str) -> list[Problem]:
    """Unified loader. split is 'test' (eval) or 'train' (fit)."""
    if dataset == "gsm8k":
        return slice_problems(load_gsm8k(split, cache_dir), n, offset)
    if dataset == "math":
        return _load_math_eval(n, offset) if split == "test" else _load_math_train(n, offset)
    raise ValueError(f"unknown dataset {dataset!r}")
