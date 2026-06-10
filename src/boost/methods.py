"""The methods under comparison.

All methods share one solver prompt, one answer parser, and one scoring path for
a given dataset, supplied by the Domain looked up from cfg.dataset. They differ
only in how many calls they make and how those calls are related (independent
samples, parallel propose-then-aggregate, or sequential residual-targeted
boosting). Each returns a MethodResult that records every call so a run is fully
reconstructable from artifacts.

The cross-problem AdaBoost variant (adaboost.py) follows the corrected
0/1-correctness form (G1): there is no signed label, the weak learner is the
per-problem correctness indicator c_t(i), the weighted error is
eps_t = sum_i D_t(i) (1 - c_t(i)), alpha_t = 0.5 ln((1-eps_t)/eps_t) on the
clipped eps_t (G9), failures are upweighted and solves downweighted, and the
deploy-time combine is an alpha-weighted plurality over normalized answers (G2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .domain import get_domain

# Max characters of each prior output carried into a context-fusing request (the
# MoA aggregator prompt, and each prior solver in boost_pps residual prompts).
# The binding constraint is Groq's free tier 6000 tokens-per-minute ceiling,
# which counts prompt + reserved max_tokens per request. Dense math LaTeX is
# token-heavy (~1.5 chars/token), so several full proposals plus a 2048 token
# reservation exceed 6000 and the API returns 413. Keeping the tail of each
# output preserves the conclusion and final answer while bounding the request.
# Applied symmetrically to MoA and boost_pps so neither method gets more context
# budget than the other.
AGG_PROPOSAL_CHARS = 600


@dataclass
class MethodResult:
    final: str
    correct: bool
    n_calls: int
    prompt_tokens: int
    completion_tokens: int
    calls: list = field(default_factory=list)
    votes: dict | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def solve_messages(question, system, fewshot=None):
    msgs = [{"role": "system", "content": system}]
    for q, a in (fewshot or []):
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": question})
    return msgs


def _tally(preds, weights=None):
    """Bucket predictions into a vote dict. weights aligns with preds, else 1."""
    votes: dict[str, float] = {}
    for i, p in enumerate(preds):
        if not p:
            continue
        w = 1.0 if weights is None else weights[i]
        votes[p] = votes.get(p, 0.0) + w
    return votes


def _winner(votes, preds, weights=None):
    """argmax over the vote dict. Ties break toward the latest contributing pred,
    which is the most informed agent in a sequential method."""
    if not votes:
        return ""
    best = max(votes.values())
    tied = {k for k, v in votes.items() if abs(v - best) < 1e-12}
    if len(tied) == 1:
        return next(iter(tied))
    for p in reversed(preds):
        if p in tied:
            return p
    return next(iter(tied))


# --- per-problem methods -------------------------------------------------------

def run_single(adapter, problem, cfg):
    dom = get_domain(cfg.dataset)
    r = adapter.chat(solve_messages(problem.question, dom.solve_sys),
                     temperature=cfg.deploy_temperature, max_tokens=cfg.max_tokens)
    pred = dom.extract(r.text)
    calls = [{"role": "solver", "temp": cfg.deploy_temperature, "pred": pred,
              "ct": r.completion_tokens, "cached": r.cached}]
    return MethodResult(pred, dom.correct(pred, problem.gold), 1,
                        r.prompt_tokens, r.completion_tokens, calls)


def run_self_consistency(adapter, problem, cfg, seed=0):
    dom = get_domain(cfg.dataset)
    preds, calls = [], []
    pt = ct = 0
    for i in range(cfg.budget):
        r = adapter.chat(solve_messages(problem.question, dom.solve_sys),
                         temperature=cfg.sample_temperature, max_tokens=cfg.max_tokens, nonce=(seed, i))
        p = dom.extract(r.text)
        preds.append(p)
        pt += r.prompt_tokens
        ct += r.completion_tokens
        calls.append({"role": f"sample{i}", "temp": cfg.sample_temperature, "pred": p,
                      "ct": r.completion_tokens, "cached": r.cached})
    votes = _tally(preds)
    final = _winner(votes, preds)
    return MethodResult(final, dom.correct(final, problem.gold), cfg.budget, pt, ct, calls, votes)


def run_moa(adapter, problem, cfg, seed=0):
    dom = get_domain(cfg.dataset)
    n_prop = max(cfg.budget - 1, 1)
    proposals, calls = [], []
    pt = ct = 0
    for i in range(n_prop):
        r = adapter.chat(solve_messages(problem.question, dom.solve_sys),
                         temperature=cfg.sample_temperature, max_tokens=cfg.max_tokens, nonce=(seed, i))
        proposals.append(r.text)
        pt += r.prompt_tokens
        ct += r.completion_tokens
        calls.append({"role": f"proposer{i}", "temp": cfg.sample_temperature, "pred": dom.extract(r.text),
                      "ct": r.completion_tokens, "cached": r.cached})
    # Cap each proposal fed to the aggregator. Concatenating several full-length
    # (max_tokens) proposals overruns the provider request-size limit (HTTP 413
    # on Groq). The tail of a solution carries the conclusion and final answer,
    # so keep the last AGG_PROPOSAL_CHARS characters of each.
    agg_user = problem.question + "\n\nCandidate solutions:\n" + "\n\n".join(
        f"[Solution {j + 1}]\n{p[-AGG_PROPOSAL_CHARS:]}" for j, p in enumerate(proposals)
    )
    r = adapter.chat(
        [{"role": "system", "content": dom.agg_sys}, {"role": "user", "content": agg_user}],
        temperature=cfg.deploy_temperature, max_tokens=cfg.max_tokens, nonce=(seed, "agg"),
    )
    pt += r.prompt_tokens
    ct += r.completion_tokens
    final = dom.extract(r.text)
    calls.append({"role": "aggregator", "temp": cfg.deploy_temperature, "pred": final,
                  "ct": r.completion_tokens, "cached": r.cached})
    return MethodResult(final, dom.correct(final, problem.gold), n_prop + 1, pt, ct, calls)


def run_boost_pps(adapter, problem, cfg):
    """Per-problem sequential boosting: agent t reads agents 1..t-1 and targets
    their residual. Greedy decoding, so diversity comes from conditioning rather
    than sampling. Combined by plurality vote, the clean matched contrast to
    self-consistency at the same budget."""
    dom = get_domain(cfg.dataset)
    prev_texts, preds, calls = [], [], []
    pt = ct = 0
    for t in range(cfg.budget):
        if t == 0:
            msgs = solve_messages(problem.question, dom.solve_sys)
        else:
            block = "\n\n".join(
                f"[Previous solver {j + 1}] (answer={dom.extract(txt)})\n{txt[-AGG_PROPOSAL_CHARS:]}"
                for j, txt in enumerate(prev_texts)
            )
            msgs = [
                {"role": "system", "content": dom.solve_sys},
                {"role": "user", "content": f"{problem.question}\n\n{block}\n\n{dom.residual_instr}"},
            ]
        r = adapter.chat(msgs, temperature=cfg.deploy_temperature, max_tokens=cfg.max_tokens, nonce=t)
        prev_texts.append(r.text)
        p = dom.extract(r.text)
        preds.append(p)
        pt += r.prompt_tokens
        ct += r.completion_tokens
        calls.append({"role": f"agent{t}", "temp": cfg.deploy_temperature, "pred": p,
                      "ct": r.completion_tokens, "cached": r.cached})
    votes = _tally(preds)
    final = _winner(votes, preds)
    return MethodResult(final, dom.correct(final, problem.gold), cfg.budget, pt, ct, calls, votes)


def _parse_diagnosis(text):
    """Pull the CORRECT / LOCAL / GLOBAL tag from a typed-residual completion."""
    import re
    m = re.search(r"DIAGNOSIS\s*:?\s*(CORRECT|LOCAL|GLOBAL)", text or "", re.I)
    return m.group(1).upper() if m else "NONE"


def run_boost_typed(adapter, problem, cfg):
    """Typed-residual sequential boosting. Each agent first diagnoses the
    predecessors' error as CORRECT / LOCAL / GLOBAL and acts accordingly (confirm,
    fix-in-place, or discard-and-restart-with-a-different-approach), and the
    diagnosis label is propagated to the next agent. Temperature is asymmetric,
    hot for the first diversity-generating agent and cooling toward the last
    correcting agent, so a late corrector stays stable instead of injecting a
    fresh wrong path. Combined by plurality vote at the same budget B as the
    other sequential and parallel methods.

    Grounding: typed local/global routing operationalizes LEMMA's Fix&Continue
    vs Fresh&Restart and the Error-Depth-Hypothesis (shallow vs deep error) at
    inference time over frozen agents; the CORRECT route guards against the
    over-correction Huang 2023 and Tyen 2023 document; asymmetric temperature
    follows the diversity-vs-stability tradeoff (Wang 2022, 2502.05234, Wynn 2025).
    """
    dom = get_domain(cfg.dataset)
    prev_texts, preds, calls, diags = [], [], [], []
    pt = ct = 0
    B = cfg.budget
    for t in range(B):
        # asymmetric temperature: linearly cool from hot (first) to cool (last)
        if B == 1:
            temp = cfg.typed_temp_cool
        else:
            temp = cfg.typed_temp_hot + (cfg.typed_temp_cool - cfg.typed_temp_hot) * (t / (B - 1))
        if t == 0:
            msgs = solve_messages(problem.question, dom.solve_sys)
        else:
            block = "\n\n".join(
                f"[Previous solver {j + 1}] (answer={dom.extract(txt)}, "
                f"diagnosis={diags[j] if j < len(diags) else 'NONE'})\n{txt[-AGG_PROPOSAL_CHARS:]}"
                for j, txt in enumerate(prev_texts)
            )
            msgs = [
                {"role": "system", "content": dom.solve_sys},
                {"role": "user", "content": f"{problem.question}\n\n{block}\n\n{dom.typed_instr}"},
            ]
        r = adapter.chat(msgs, temperature=temp, max_tokens=cfg.max_tokens, nonce=("typed", t))
        prev_texts.append(r.text)
        diag = _parse_diagnosis(r.text) if t > 0 else "INITIAL"
        diags.append(diag)
        p = dom.extract(r.text)
        preds.append(p)
        pt += r.prompt_tokens
        ct += r.completion_tokens
        calls.append({"role": f"agent{t}", "temp": round(temp, 3), "diagnosis": diag,
                      "pred": p, "ct": r.completion_tokens, "cached": r.cached})
    votes = _tally(preds)
    final = _winner(votes, preds)
    return MethodResult(final, dom.correct(final, problem.gold), B, pt, ct, calls, votes)


def _mask_answer(text, dom):
    """Hide the final answer in a reasoning trace so a downstream agent cannot
    anchor on the number and must engage with the reasoning itself."""
    import re
    masked = text or ""
    # remove a final \boxed{...} (math) and 'The answer is X.' lines (gsm), and a
    # trailing answer the extractor would pick up
    masked = re.sub(r"\\boxed\s*\{[^{}]*\}", r"\\boxed{?}", masked)
    masked = re.sub(r"[Tt]he (final )?answer is[^\n.]*\.?", "(final answer hidden)", masked)
    masked = re.sub(r"[Cc]onfidence\s*:?\s*\d+\s*%", "", masked)
    return masked.strip()


def _parse_confidence(text):
    """Pull a 'Confidence: NN%' value, or None."""
    import re
    m = re.findall(r"[Cc]onfidence\s*:?\s*(\d{1,3})\s*%", text or "")
    if m:
        v = int(m[-1])
        return max(0, min(100, v))
    return None


def _confidence_note(conf):
    """Render a predecessor's confidence as a value plus a use-instruction, so the
    next agent actually receives and acts on it rather than it being logged only.
    A low value pushes the next agent to verify harder, a high value pushes it to
    preserve the reasoning (the over-correction guard, Huang 2023)."""
    if conf is None:
        return ""
    return (f"\n\n[Previous solver confidence: {conf}%] "
            "If this confidence is low (below 50), scrutinize the reasoning more "
            "critically and be readier to correct a genuine error. If it is high, "
            "preserve the reasoning and change it only on a specific fatal error.")


def run_boost_judge(adapter, problem, cfg):
    """Answer-hidden relay refinement with a final judge.

    The first B-1 agents form a sequential relay that improves the reasoning but
    whose final answers are HIDDEN from each other, so a later agent cannot simply
    echo a predecessor's number (the anchoring / sycophancy failure that makes a
    plain refine chain flip correct answers to wrong ones, Wynn 2025). Each relay
    agent is told to change the reasoning only if it finds a specific fatal error
    (the over-correction guard, Huang 2023 / Tyen 2023), and to emit a confidence
    that the next agent sees. The final agent is a JUDGE that reads only the
    refined, answer-stripped reasoning and states the answer it leads to.

    With budget B: agents 0..B-2 are the relay (B>=2), agent B-1 is the judge.
    For B==1 it degenerates to a single solve.
    """
    dom = get_domain(cfg.dataset)
    calls = []
    pt = ct = 0
    B = cfg.budget
    if B == 1:
        return run_single(adapter, problem, cfg)

    n_relay = B - 1
    cur_reasoning = None
    cur_conf = None  # predecessor's confidence, propagated forward
    for t in range(n_relay):
        if t == 0:
            msgs = solve_messages(problem.question, dom.solve_sys)
        else:
            msgs = [
                {"role": "system", "content": dom.solve_sys},
                {"role": "user", "content": f"{problem.question}\n\n[Previous reasoning]\n"
                                            f"{cur_reasoning[-AGG_PROPOSAL_CHARS:]}\n\n{dom.improve_instr}"
                                            f"{_confidence_note(cur_conf)}"},
            ]
        # relay agents run warm for genuine improvement diversity
        r = adapter.chat(msgs, temperature=cfg.typed_temp_hot, max_tokens=cfg.max_tokens,
                         nonce=("judge_relay", t))
        cur_reasoning = _mask_answer(r.text, dom)
        cur_conf = _parse_confidence(r.text)
        pt += r.prompt_tokens
        ct += r.completion_tokens
        calls.append({"role": f"relay{t}", "temp": cfg.typed_temp_hot,
                      "confidence": cur_conf, "hidden_pred": dom.extract(r.text),
                      "ct": r.completion_tokens, "cached": r.cached})

    # final judge reads the refined, answer-stripped reasoning and decides (cool),
    # also receiving the last relay's confidence so it weights its verification.
    judge_msgs = [
        {"role": "system", "content": dom.judge_instr},
        {"role": "user", "content": f"{problem.question}\n\n[Refined reasoning]\n{cur_reasoning}"
                                    f"{_confidence_note(cur_conf)}"},
    ]
    r = adapter.chat(judge_msgs, temperature=cfg.typed_temp_cool, max_tokens=cfg.max_tokens,
                     nonce=("judge_final",))
    final = dom.extract(r.text)
    pt += r.prompt_tokens
    ct += r.completion_tokens
    calls.append({"role": "judge", "temp": cfg.typed_temp_cool, "pred": final,
                  "ct": r.completion_tokens, "cached": r.cached})
    return MethodResult(final, dom.correct(final, problem.gold), B, pt, ct, calls)
