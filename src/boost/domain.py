"""Per-dataset task spec.

A Domain bundles everything that changes between datasets: the solver and
aggregator system prompts, the residual instruction for sequential agents, the
answer extractor, the correctness check, and the few-shot exemplar format. The
methods stay dataset-agnostic by looking up the domain from cfg.dataset, so the
exact same boosting and baseline code runs on GSM8K and MATH.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .scoring import (
    canon, extract_answer, is_correct, extract_math_answer, is_correct_math, normalize_math,
)


@dataclass
class Domain:
    name: str
    solve_sys: str
    agg_sys: str
    residual_instr: str
    extract: Callable[[str], str]
    correct: Callable[[str, str], bool]
    exemplar: Callable[[object], str]
    gold_key: Callable[[str], str]
    typed_instr: str = ""    # typed-residual routing instruction (boost_typed)
    improve_instr: str = ""  # answer-hidden relay improvement (boost_judge, agents 1..T-2)
    judge_instr: str = ""    # final judge that reads refined reasoning and gives the answer (boost_judge)


# --- GSM8K (numeric) ---------------------------------------------------------

_GSM_SOLVE = (
    "You are an expert mathematician. Solve the problem with clear step-by-step "
    "reasoning. End your response with a line of the exact form 'The answer is X.' "
    "where X is a single number."
)
_GSM_AGG = (
    "You are an expert aggregator. You are given several candidate solutions to a "
    "math problem. Critically compare them, find the correct line of reasoning, and "
    "synthesize one final solution. Do not blindly follow the majority if it is "
    "wrong. End with a line of the exact form 'The answer is X.'"
)
_GSM_RESIDUAL = (
    "Earlier solvers attempted this problem above. They may have made arithmetic "
    "slips, missed a case, or misread the question. First state, in one sentence, "
    "the most likely error or gap in their attempts. Then produce your own "
    "independent and corrected solution. End with a line of the exact form "
    "'The answer is X.'"
)
_GSM_TYPED = (
    "Earlier solvers attempted this problem above. Diagnose their work before you "
    "answer. On the FIRST line output exactly one diagnosis tag:\n"
    "  DIAGNOSIS: CORRECT   — the latest attempt is right; do not change it.\n"
    "  DIAGNOSIS: LOCAL     — the approach is right but there is a small slip "
    "(an arithmetic error, a wrong sign, one mis-step); keep the strategy and fix only that step.\n"
    "  DIAGNOSIS: GLOBAL    — the approach itself is a dead end; discard it entirely "
    "and solve from scratch with a different strategy.\n"
    "Then act on your diagnosis. If CORRECT, restate that answer. If LOCAL, redo from "
    "the faulty step. If GLOBAL, ignore the prior work and start over with a new method. "
    "End with a line of the exact form 'The answer is X.'"
)


_GSM_IMPROVE = (
    "A previous solver's reasoning for this problem is shown above, with its final "
    "answer hidden on purpose. Improve the reasoning: continue it, repair any flawed "
    "step, and make it as clear and correct as you can. Change the line of reasoning "
    "only if you identify a specific fatal error in it. Do NOT state a final numeric "
    "answer. End with a line of the exact form 'Confidence: NN%' giving how confident "
    "you are that the corrected reasoning now leads to the right answer."
)
_GSM_JUDGE = (
    "Below is a refined chain of reasoning for the problem, with its final answer "
    "deliberately withheld. Read the reasoning, verify it, and state only the final "
    "answer it leads to. End with a line of the exact form 'The answer is X.' where X "
    "is a single number."
)


def _gsm_exemplar(problem) -> str:
    return f"{problem.solution}\nThe answer is {problem.gold}."


# --- MATH (latex expressions) ------------------------------------------------

_MATH_SOLVE = (
    "You are an expert mathematician solving competition problems. Reason step by "
    "step, then give your final answer enclosed in \\boxed{}. Put only the final "
    "answer inside \\boxed{}."
)
_MATH_AGG = (
    "You are an expert aggregator. You are given several candidate solutions to a "
    "competition math problem. Critically compare them, find the correct reasoning, "
    "and synthesize one final solution. Do not blindly follow the majority if it is "
    "wrong. Give your final answer enclosed in \\boxed{}."
)
_MATH_RESIDUAL = (
    "Earlier solvers attempted this problem above. They may have made an algebra "
    "slip, missed a case, or mishandled the final simplification. First state, in "
    "one sentence, the most likely error or gap in their attempts. Then produce "
    "your own independent and corrected solution, with the final answer in \\boxed{}."
)
_MATH_TYPED = (
    "Earlier solvers attempted this problem above. Diagnose their work before you "
    "answer. On the FIRST line output exactly one diagnosis tag:\n"
    "  DIAGNOSIS: CORRECT   — the latest attempt is right; do not change it.\n"
    "  DIAGNOSIS: LOCAL     — the overall approach is sound but there is a small slip "
    "(an algebra error, a sign, one mis-simplification); keep the strategy and fix only that step.\n"
    "  DIAGNOSIS: GLOBAL    — the chosen approach cannot reach the answer; discard it "
    "entirely and solve from scratch with a genuinely different strategy.\n"
    "Then act on your diagnosis. If CORRECT, restate that answer. If LOCAL, redo from "
    "the faulty step keeping the method. If GLOBAL, ignore the prior work and start over "
    "with a new approach. Give your final answer enclosed in \\boxed{}."
)


_MATH_IMPROVE = (
    "A previous solver's reasoning for this competition problem is shown above, with "
    "its final answer hidden on purpose. Improve the reasoning: continue it, repair any "
    "flawed algebra or strategy, and make it as clear and correct as you can. Change the "
    "line of reasoning only if you identify a specific fatal error in it. Do NOT put any "
    "answer in \\boxed{}. End with a line of the exact form 'Confidence: NN%' giving how "
    "confident you are that the corrected reasoning now leads to the right answer."
)
_MATH_JUDGE = (
    "Below is a refined chain of reasoning for the competition problem, with its final "
    "answer deliberately withheld. Read the reasoning, verify it, and state only the "
    "final answer it leads to, enclosed in \\boxed{}."
)


def _math_exemplar(problem) -> str:
    sol = problem.solution or ""
    if "\\boxed" not in sol:
        sol = f"{sol}\nThe final answer is \\boxed{{{problem.gold}}}."
    return sol


_DOMAINS = {
    "gsm8k": Domain(
        name="gsm8k", solve_sys=_GSM_SOLVE, agg_sys=_GSM_AGG, residual_instr=_GSM_RESIDUAL,
        extract=extract_answer, correct=is_correct, exemplar=_gsm_exemplar, gold_key=canon,
        typed_instr=_GSM_TYPED, improve_instr=_GSM_IMPROVE, judge_instr=_GSM_JUDGE,
    ),
    "math": Domain(
        name="math", solve_sys=_MATH_SOLVE, agg_sys=_MATH_AGG, residual_instr=_MATH_RESIDUAL,
        extract=extract_math_answer, correct=is_correct_math, exemplar=_math_exemplar,
        gold_key=normalize_math, typed_instr=_MATH_TYPED,
        improve_instr=_MATH_IMPROVE, judge_instr=_MATH_JUDGE,
    ),
}


def get_domain(dataset: str) -> Domain:
    if dataset not in _DOMAINS:
        raise ValueError(f"unknown dataset {dataset!r}, have {sorted(_DOMAINS)}")
    return _DOMAINS[dataset]
