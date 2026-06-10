"""Experiment runner and CLI.

Runs one or all methods on a GSM8K eval slice under one shared model and budget,
writing per-problem JSONL, the resolved config and its hash, fit diagnostics for
AdaBoost, and a summary with accuracy, bootstrap CIs, and token accounting.

Examples
  python run.py --smoke
  python run.py --method all --eval-n 200 --budget 5 --seeds 0
  python run.py --method boost_adaboost --eval-n 200 --fit-n 300 --rounds 5
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .adaboost import AdaBoost
from .adapters import MockAdapter, OpenAICompatAdapter
from .config import RunConfig
from .data import load_gsm8k, load_split, slice_problems
from .methods import (
    run_moa, run_self_consistency, run_single, run_boost_pps, run_boost_typed, run_boost_judge,
)
from .scoring import bootstrap_mean_ci, paired_bootstrap_diff

PER_PROBLEM = {
    "single": ("det", run_single),
    "self_consistency": ("sample", run_self_consistency),
    "moa": ("sample", run_moa),
    "boost_pps": ("det", run_boost_pps),
    "boost_typed": ("det", run_boost_typed),
    "boost_judge": ("det", run_boost_judge),
}
ALL_METHODS = ["single", "self_consistency", "moa", "boost_pps", "boost_typed",
               "boost_judge", "boost_adaboost"]


def load_env(path=".env"):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())


def build_adapter(cfg: RunConfig, use_mock: bool):
    if use_mock:
        return MockAdapter(model="mock")
    # Pick the key by provider/base_url so one .env can hold several providers.
    if cfg.provider == "openrouter" or "openrouter" in cfg.base_url:
        key = os.environ.get("OPENROUTER_API_KEY")
        hint = "OPENROUTER_API_KEY"
    else:
        key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
        hint = "GROQ_API_KEY"
    if not key:
        raise SystemExit(
            f"No API key found. Put {hint}=... in harness/.env (see .env.example) "
            "or run with --smoke to use the offline mock adapter."
        )
    return OpenAICompatAdapter(cfg.model, cfg.base_url, key, cfg.cache_dir, rpm=cfg.rpm)


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def run_per_problem(name, adapter, eval_problems, cfg, run_dir):
    kind, fn = PER_PROBLEM[name]
    seeds = list(cfg.seeds) if kind == "sample" else [0]
    # per-problem correctness averaged over seeds
    per_correct = [0.0] * len(eval_problems)
    rows = []
    calls = tokens = 0
    for seed in seeds:
        for idx, prob in enumerate(eval_problems):
            res = fn(adapter, prob, cfg, seed) if kind == "sample" else fn(adapter, prob, cfg)
            per_correct[idx] += 1.0 if res.correct else 0.0
            calls += res.n_calls
            tokens += res.total_tokens
            rows.append({
                "problem_id": prob.id, "seed": seed, "gold": prob.gold,
                "final": res.final, "correct": res.correct,
                "n_calls": res.n_calls, "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens, "votes": res.votes,
                "calls": res.calls,
            })
    per_correct = [c / len(seeds) for c in per_correct]
    _write_jsonl(os.path.join(run_dir, f"{name}.jsonl"), rows)
    n_eval = len(eval_problems)
    return {
        "method": name,
        "n_eval": n_eval,
        "seeds": seeds,
        "per_correct": per_correct,
        "deploy_calls_per_q": calls / (n_eval * len(seeds)),
        "deploy_tokens_per_q": tokens / (n_eval * len(seeds)),
    }


def run_adaboost(adapter, train, eval_problems, cfg, run_dir):
    ab = AdaBoost(adapter, cfg)
    t0 = time.time()
    fit = ab.fit(train)
    fit_secs = time.time() - t0
    specs = fit["specialists"]
    fit_diag = {k: v for k, v in fit.items() if k not in ("specialists", "final_weights")}
    fit_diag["fit_seconds"] = fit_secs
    fit_diag["n_specialists"] = len(specs)
    fit_diag["alphas"] = [s.alpha for s in specs]
    with open(os.path.join(run_dir, "boost_adaboost_fit.json"), "w") as f:
        json.dump(fit_diag, f, indent=2)

    per_correct = []
    rows = []
    calls = tokens = 0
    for prob in eval_problems:
        res = ab.deploy(prob, specs)
        per_correct.append(1.0 if res.correct else 0.0)
        calls += res.n_calls
        tokens += res.total_tokens
        rows.append({
            "problem_id": prob.id, "gold": prob.gold, "final": res.final,
            "correct": res.correct, "n_calls": res.n_calls,
            "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
            "votes": res.votes, "calls": res.calls,
        })
    _write_jsonl(os.path.join(run_dir, "boost_adaboost.jsonl"), rows)
    n_eval = len(eval_problems)
    return {
        "method": "boost_adaboost",
        "n_eval": n_eval,
        "seeds": [0],
        "per_correct": per_correct,
        "deploy_calls_per_q": calls / n_eval if n_eval else 0,
        "deploy_tokens_per_q": tokens / n_eval if n_eval else 0,
        "fit": fit_diag,
    }


def summarize(method_summaries, cfg, run_dir):
    by = {m["method"]: m for m in method_summaries}
    out = {"config": cfg.to_dict(), "methods": {}}
    base = by.get("single", {}).get("per_correct")
    sc = by.get("self_consistency", {}).get("per_correct")
    for m in method_summaries:
        acc, lo, hi = bootstrap_mean_ci(m["per_correct"])
        entry = {
            "accuracy": acc, "ci95": [lo, hi], "n_eval": m["n_eval"],
            "deploy_calls_per_q": m["deploy_calls_per_q"],
            "deploy_tokens_per_q": m["deploy_tokens_per_q"],
        }
        if base is not None and m["method"] != "single":
            d, dlo, dhi = paired_bootstrap_diff(m["per_correct"], base)
            entry["vs_single_diff"] = d
            entry["vs_single_ci95"] = [dlo, dhi]
        if sc is not None and m["method"] not in ("single", "self_consistency"):
            d, dlo, dhi = paired_bootstrap_diff(m["per_correct"], sc)
            entry["vs_self_consistency_diff"] = d
            entry["vs_self_consistency_ci95"] = [dlo, dhi]
        if "fit" in m:
            entry["fit"] = m["fit"]
        out["methods"][m["method"]] = entry
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def print_summary(summary):
    print("\n=== SUMMARY ===")
    print(f"config_hash={summary['config']['config_hash']}  model={summary['config']['model']}  "
          f"eval_n={summary['config']['eval_n']}  budget={summary['config']['budget']}")
    print(f"{'method':<18}{'acc':>7}{'ci95':>18}{'calls/q':>9}{'tok/q':>9}{'vs_SC':>9}")
    for name, e in summary["methods"].items():
        ci = f"[{e['ci95'][0]:.3f},{e['ci95'][1]:.3f}]"
        vs = f"{e.get('vs_self_consistency_diff', float('nan')):+.3f}" if "vs_self_consistency_diff" in e else "  -  "
        print(f"{name:<18}{e['accuracy']:>7.3f}{ci:>18}{e['deploy_calls_per_q']:>9.1f}{e['deploy_tokens_per_q']:>9.0f}{vs:>9}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="all")
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    ap.add_argument("--smoke", action="store_true", help="offline mock adapter, tiny sizes")
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--eval-offset", type=int, default=0)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--model", default="llama-3.1-8b-instant")
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    ap.add_argument("--rpm", type=int, default=28)
    ap.add_argument("--fit-n", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--hard-k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--cache-dir", default="data/cache")
    args = ap.parse_args()

    load_env()

    if args.smoke:
        cfg = RunConfig(method="all", eval_n=8, budget=3, seeds=(0,), fit_n=12, rounds=3,
                        hard_k=2, max_tokens=256, model="mock", out_dir="results",
                        cache_dir=os.path.join(args.cache_dir, "mock"))
    else:
        cfg = RunConfig(
            method=args.method, dataset=args.dataset,
            eval_n=args.eval_n, eval_offset=args.eval_offset,
            budget=args.budget, seeds=tuple(args.seeds), model=args.model,
            provider=args.provider, base_url=args.base_url, rpm=args.rpm,
            fit_n=args.fit_n, rounds=args.rounds, hard_k=args.hard_k,
            max_tokens=args.max_tokens, out_dir=args.out_dir, cache_dir=args.cache_dir,
        )

    adapter = build_adapter(cfg, use_mock=args.smoke)
    run_dir = os.path.join(cfg.out_dir, cfg.hash())
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    test = load_split(cfg.dataset, "test", cfg.eval_n, cfg.eval_offset, cfg.cache_dir)
    methods = ALL_METHODS if cfg.method == "all" else [cfg.method]

    train = None
    if "boost_adaboost" in methods:
        train = load_split(cfg.dataset, "train", cfg.fit_n, cfg.fit_offset, cfg.cache_dir)
        test_ids = {p.id for p in test}
        assert not (test_ids & {p.id for p in train}), "train/test leakage detected"

    summaries = []
    for name in methods:
        print(f"[run] {name} ...", flush=True)
        if name == "boost_adaboost":
            summaries.append(run_adaboost(adapter, train, test, cfg, run_dir))
        else:
            summaries.append(run_per_problem(name, adapter, test, cfg, run_dir))

    summary = summarize(summaries, cfg, run_dir)
    print_summary(summary)
    print(f"artifacts -> {run_dir}")


if __name__ == "__main__":
    main()
