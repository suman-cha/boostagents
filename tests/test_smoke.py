"""Offline smoke test of the method layer.

Builds synthetic problems and the deterministic MockAdapter, then exercises
every method plus the AdaBoost fit and deploy path. No network and no API key.
Run: python tests/test_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from boost.adaboost import AdaBoost
from boost.adapters import MockAdapter
from boost.config import RunConfig
from boost.data import Problem
from boost.methods import (
    MethodResult, run_boost_pps, run_moa, run_self_consistency, run_single,
)
from boost.domain import get_domain
from boost.scoring import (
    canon, extract_answer, is_correct, extract_math_answer, is_correct_math,
)


def synthetic_problems(n):
    out = []
    for i in range(n):
        out.append(Problem(
            id=f"syn-{i}",
            question=f"If a box holds {i} apples and you add {i}, how many apples?",
            solution=f"Start with {i} and add {i} to get {2 * i}.",
            gold=canon(str(2 * i)),
            gold_num=float(2 * i),
        ))
    return out


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


def main():
    print("[smoke] scoring")
    check(extract_answer("blah. The answer is 42.") == "42", "extract 'answer is'")
    check(extract_answer("the result is \\boxed{7}") == "7", "extract boxed")
    check(extract_answer("we get 3, then 12 total") == "12", "extract last number")
    check(is_correct("12", "12.0"), "numeric correctness")
    check(not is_correct("", "5"), "empty pred is wrong")

    print("[smoke] MATH scoring")
    check(is_correct_math(extract_math_answer(r"so \boxed{\frac{1}{2}}"), r"\frac{1}{2}"), "math boxed frac")
    check(is_correct_math(extract_math_answer(r"\boxed{2\sqrt{3}}"), r"\sqrt{12}"), "math sympy equiv")
    check(not is_correct_math(extract_math_answer(r"\boxed{12}"), "7"), "math wrong is wrong")
    check(get_domain("math").name == "math" and get_domain("gsm8k").name == "gsm8k", "domain registry")

    cfg = RunConfig(method="all", eval_n=6, budget=3, seeds=(0, 1), fit_n=8, rounds=3, hard_k=2,
                    max_tokens=128, model="mock")
    adapter = MockAdapter()
    probs = synthetic_problems(cfg.eval_n)

    print("[smoke] per-problem methods")
    for name, fn, sample in [
        ("single", run_single, False),
        ("self_consistency", run_self_consistency, True),
        ("moa", run_moa, True),
        ("boost_pps", run_boost_pps, False),
    ]:
        res = fn(adapter, probs[0], cfg, 0) if sample else fn(adapter, probs[0], cfg)
        check(isinstance(res, MethodResult), f"{name} returns MethodResult")
        check(res.n_calls >= 1, f"{name} made calls")
        check(res.total_tokens > 0, f"{name} counted tokens")

    # budget honored
    sc = run_self_consistency(adapter, probs[0], cfg, 0)
    check(sc.n_calls == cfg.budget, "self_consistency uses B calls")
    pps = run_boost_pps(adapter, probs[0], cfg)
    check(pps.n_calls == cfg.budget, "boost_pps uses B calls")
    moa = run_moa(adapter, probs[0], cfg, 0)
    check(moa.n_calls == cfg.budget, "moa uses B-1 proposers + 1 aggregator")

    print("[smoke] adaboost fit + deploy")
    train = synthetic_problems(cfg.fit_n)
    ab = AdaBoost(adapter, cfg)
    fit = ab.fit(train)
    check("rounds" in fit and len(fit["rounds"]) >= 1, "adaboost fit produced rounds")
    check(all("eps" in r and "alpha" in r for r in fit["rounds"]), "each round has eps and alpha")
    check(0.0 <= fit["error_correlation"] <= 1.0 or fit["error_correlation"] == 0.0, "error correlation in range")
    if fit["specialists"]:
        dep = ab.deploy(probs[0], fit["specialists"])
        check(isinstance(dep, MethodResult), "adaboost deploy returns MethodResult")
        check(dep.n_calls == len(fit["specialists"]), "deploy uses one call per specialist")

    print("\n[smoke] PASSED")


if __name__ == "__main__":
    main()
