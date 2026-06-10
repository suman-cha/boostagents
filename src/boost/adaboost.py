"""Cross-problem AdaBoost over frozen LLM agents (the paper's core method).

Fit phase, on a labeled train subset only:
  D_1 uniform over N train problems.
  For t = 1..T:
    build specialist t (round 1 = plain solver, round >= 2 = solver primed with
      the hard_k highest-weight train problems as worked few-shot exemplars).
    run it on every train problem, observe correctness c_t(i).
    eps_t = sum_i D_t(i) (1 - c_t(i)).
    stop if eps_t >= 1/2 - edge_margin (no weak-learning edge, G5 fallback).
    alpha_t = 0.5 ln((1 - eps_c)/eps_c) on eps_t clipped to [1/(2N), 1/2) (G9).
    D_{t+1}(i) proportional to D_t(i) exp(+alpha_t) if wrong else exp(-alpha_t).

Deploy phase, frozen after fit, on each test problem:
  run the kept specialists, combine by alpha-weighted plurality over normalized
  answers, ties broken by the single largest alpha (G2).

The train and test splits are disjoint by construction (the dataset's own train
vs test split), so no gold label of an evaluated problem is ever read (G3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .domain import get_domain
from .methods import MethodResult, solve_messages, _tally, _winner

SPECIALIST_HINT = (
    " The worked examples above are the kind of problem that earlier approaches "
    "tended to get wrong. Study their structure and apply the same care here."
)


@dataclass
class Specialist:
    round: int
    system: str
    fewshot: list
    alpha: float


def _avg_error_correlation(correctness_rows):
    """Mean pairwise Pearson correlation of the per-round error vectors. High
    correlation means the specialists fail on the same problems (collapse)."""
    rows = [[1 - c for c in row] for row in correctness_rows]
    m = len(rows)
    if m < 2:
        return 0.0
    n = len(rows[0])
    pairs, total = 0, 0.0
    for a in range(m):
        for b in range(a + 1, m):
            xa, xb = rows[a], rows[b]
            ma, mb = sum(xa) / n, sum(xb) / n
            va = sum((v - ma) ** 2 for v in xa)
            vb = sum((v - mb) ** 2 for v in xb)
            if va == 0 or vb == 0:
                continue
            cov = sum((xa[i] - ma) * (xb[i] - mb) for i in range(n))
            pairs += 1
            total += cov / math.sqrt(va * vb)
    return total / pairs if pairs else 0.0


class AdaBoost:
    def __init__(self, adapter, cfg):
        self.adapter = adapter
        self.cfg = cfg

    def fit(self, train) -> dict:
        cfg = self.cfg
        dom = get_domain(cfg.dataset)
        n = len(train)
        D = [1.0 / n] * n
        specialists: list[Specialist] = []
        rounds_info = []
        correctness_rows = []
        fit_pt = fit_ct = fit_calls = 0

        for t in range(cfg.rounds):
            if t == 0:
                system, fewshot = dom.solve_sys, []
            else:
                order = sorted(range(n), key=lambda i: -D[i])[: cfg.hard_k]
                fewshot = [(train[i].question, dom.exemplar(train[i])) for i in order]
                system = dom.solve_sys + SPECIALIST_HINT

            c = []
            for i, prob in enumerate(train):
                r = self.adapter.chat(
                    solve_messages(prob.question, system, fewshot),
                    temperature=cfg.deploy_temperature, max_tokens=cfg.max_tokens, nonce=("fit", t, i),
                )
                fit_pt += r.prompt_tokens
                fit_ct += r.completion_tokens
                fit_calls += 1
                c.append(1 if dom.correct(dom.extract(r.text), prob.gold) else 0)

            eps = sum(D[i] * (1 - c[i]) for i in range(n))
            train_acc = sum(c) / n
            tail = sorted(range(n), key=lambda i: -D[i])[: max(n // 4, 1)]
            tail_acc = sum(c[i] for i in tail) / len(tail)
            info = {
                "round": t,
                "eps": eps,
                "gamma": 0.5 - eps,
                "train_acc": train_acc,
                "tail_acc": tail_acc,
            }

            if eps >= 0.5 - cfg.edge_margin:
                info["alpha"] = 0.0
                info["stopped"] = True
                rounds_info.append(info)
                break

            eps_c = min(max(eps, 1.0 / (2 * n)), 0.5 - 1e-9)
            alpha = 0.5 * math.log((1 - eps_c) / eps_c)
            info["alpha"] = alpha
            rounds_info.append(info)
            correctness_rows.append(c)
            specialists.append(Specialist(t, system, fewshot, alpha))

            z = 0.0
            newD = [0.0] * n
            for i in range(n):
                newD[i] = D[i] * math.exp(alpha if c[i] == 0 else -alpha)
                z += newD[i]
            D = [d / z for d in newD]

        return {
            "specialists": specialists,
            "rounds": rounds_info,
            "fit_prompt_tokens": fit_pt,
            "fit_completion_tokens": fit_ct,
            "fit_calls": fit_calls,
            "error_correlation": _avg_error_correlation(correctness_rows),
            "final_weights": D,
        }

    def deploy(self, problem, specialists) -> MethodResult:
        cfg = self.cfg
        dom = get_domain(cfg.dataset)
        preds, weights, calls = [], [], []
        pt = ct = 0
        for s in specialists:
            r = self.adapter.chat(
                solve_messages(problem.question, s.system, s.fewshot),
                temperature=cfg.deploy_temperature, max_tokens=cfg.max_tokens, nonce=("deploy", s.round),
            )
            p = dom.extract(r.text)
            preds.append(p)
            weights.append(s.alpha)
            pt += r.prompt_tokens
            ct += r.completion_tokens
            calls.append({"role": f"specialist{s.round}", "alpha": s.alpha, "pred": p, "ct": r.completion_tokens, "cached": r.cached})
        votes = _tally(preds, weights)
        final = _winner(votes, preds, weights)
        return MethodResult(final, dom.correct(final, problem.gold), len(specialists), pt, ct, calls, votes)
