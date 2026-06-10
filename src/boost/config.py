"""Run configuration.

Every run resolves to a RunConfig, writes the config plus a short content hash,
and tags all artifacts with that hash so a result always traces back to the
exact setup that produced it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class RunConfig:
    # what to run
    method: str = "all"              # single | self_consistency | moa | boost_pps | boost_adaboost | all
    dataset: str = "gsm8k"
    eval_n: int = 200                # number of test problems evaluated
    eval_offset: int = 0
    budget: int = 5                  # B, deploy-time model calls per test problem
    seeds: tuple = (0, 1, 2)         # repetitions for sampling-based methods

    # model / provider (OpenAI-compatible)
    provider: str = "groq"
    model: str = "llama-3.1-8b-instant"
    base_url: str = "https://api.groq.com/openai/v1"
    max_tokens: int = 1024
    deploy_temperature: float = 0.0  # greedy for single agent and boost agents
    sample_temperature: float = 0.7  # sampling for self-consistency and MoA proposers
    rpm: int = 28                    # client-side rate limit, just under Groq free 30 rpm

    # adaboost fit (cross-problem boosting)
    fit_n: int = 300                 # train problems used to fit the specialist sequence
    fit_offset: int = 0
    rounds: int = 5                  # T, maximum boosting rounds
    hard_k: int = 4                  # hard-tail few-shot exemplars baked into each specialist
    edge_margin: float = 0.0         # stop a round early unless eps_t < 0.5 - edge_margin

    # fairness control (G8): shared few-shot exemplars for the baselines, 0 = zero-shot
    baseline_fewshot: int = 0

    # typed-residual sequential boosting (boost_typed): each agent first diagnoses
    # the predecessors' error as CORRECT / LOCAL (fix the slip, keep the strategy)
    # / GLOBAL (discard, restart from a different approach), and the diagnosis is
    # propagated down the chain. Temperature is asymmetric: early agents decode
    # hot for diversity (weak-learner decorrelation), late correcting agents cool
    # for stability, since a hot late corrector tends to inject a fresh wrong path
    # rather than a targeted fix (Wynn 2025 correct->incorrect flips).
    typed_temp_hot: float = 0.7      # first agent, diversity generation
    typed_temp_cool: float = 0.3     # last agent, stable correction

    # io
    out_dir: str = "results"
    cache_dir: str = "data/cache"

    def hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["config_hash"] = self.hash()
        return d
