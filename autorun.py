"""Autonomous pilot orchestrator.

Designed to be launched once and left alone. It

  1. waits until a usable GROQ_API_KEY appears in .env (so SM can paste the key
     at any time without restarting anything),
  2. runs a one-call preflight to confirm the key and model actually work before
     spending the free quota on the full run,
  3. runs the full GSM8K pilot across every method at a matched budget,
  4. writes a compact dataset x method x metric report next to the artifacts.

Re-running is safe and cheap because every model call is cached on disk, so an
interrupted run resumes from where it stopped without re-spending quota.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from boost.adapters import OpenAICompatAdapter  # noqa: E402
from boost.config import RunConfig  # noqa: E402
from boost.runner import (  # noqa: E402
    ALL_METHODS, load_env, run_adaboost, run_per_problem, summarize, print_summary,
)
from boost.data import load_split  # noqa: E402

PLACEHOLDERS = {"", "gsk_replace_me", "gsk_replace_me\n"}


def read_key(env_path=".env"):
    if not os.path.exists(env_path):
        return None
    for line in open(env_path):
        line = line.strip()
        if line.startswith("GROQ_API_KEY") and "=" in line:
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            if v and v not in PLACEHOLDERS and len(v) > 20:
                return v
    return None


def wait_for_key(env_path=".env", poll=15, max_wait=None):
    waited = 0
    while True:
        k = read_key(env_path)
        if k:
            return k
        if max_wait is not None and waited >= max_wait:
            return None
        print(f"[autorun] waiting for a usable GROQ_API_KEY in {env_path} ...", flush=True)
        time.sleep(poll)
        waited += poll


def preflight(cfg, key):
    """One cheap call. Confirms the key, the base_url, and the model name all
    work. Returns (ok, message)."""
    ad = OpenAICompatAdapter(cfg.model, cfg.base_url, key, cfg.cache_dir, rpm=cfg.rpm)
    try:
        r = ad.chat(
            [{"role": "user", "content": "Reply with the single token: OK"}],
            temperature=0.0, max_tokens=8, nonce="preflight",
        )
        return True, f"preflight ok, model replied {r.text!r} (pt={r.prompt_tokens}, ct={r.completion_tokens})"
    except Exception as e:  # noqa: BLE001
        return False, f"preflight FAILED: {type(e).__name__}: {e}"


def build_report(summary, cfg):
    """A flat dataset x method x metric table, plus the pre-registered reads."""
    lines = []
    lines.append("# BoostAgents pilot report")
    lines.append("")
    c = summary["config"]
    lines.append(f"- dataset: {cfg.dataset}")
    lines.append(f"- model: {c['model']}  (provider {c['provider']})")
    lines.append(f"- eval_n: {c['eval_n']}   budget B: {c['budget']}   seeds: {c['seeds']}")
    lines.append(f"- fit_n: {c['fit_n']}   rounds T: {c['rounds']}   hard_k: {c['hard_k']}")
    lines.append(f"- config_hash: {c['config_hash']}")
    lines.append("")
    lines.append("## dataset x method x metrics")
    lines.append("")
    header = ("| dataset | method | accuracy | 95% CI | deploy calls/q | deploy tokens/q "
              "| vs single | vs self_consistency |")
    sep = "|---|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for name, e in summary["methods"].items():
        ci = f"[{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]"
        vs1 = ""
        if "vs_single_diff" in e:
            d = e["vs_single_diff"]
            lo, hi = e["vs_single_ci95"]
            vs1 = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        vsc = ""
        if "vs_self_consistency_diff" in e:
            d = e["vs_self_consistency_diff"]
            lo, hi = e["vs_self_consistency_ci95"]
            vsc = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(
            f"| {cfg.dataset} | {name} | {e['accuracy']:.3f} | {ci} "
            f"| {e['deploy_calls_per_q']:.1f} | {e['deploy_tokens_per_q']:.0f} | {vs1} | {vsc} |"
        )
    lines.append("")

    # AdaBoost mechanism read
    ab = summary["methods"].get("boost_adaboost", {})
    fit = ab.get("fit", {})
    if fit:
        lines.append("## AdaBoost mechanism (the make-or-break read)")
        lines.append("")
        lines.append("| round | eps_t | gamma_t = 1/2 - eps_t | alpha_t | train_acc | tail_acc | stopped |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in fit.get("rounds", []):
            lines.append(
                f"| {r['round']} | {r['eps']:.3f} | {r['gamma']:+.3f} | "
                f"{r.get('alpha', 0.0):.3f} | {r.get('train_acc', float('nan')):.3f} | "
                f"{r.get('tail_acc', float('nan')):.3f} | {r.get('stopped', False)} |"
            )
        lines.append("")
        lines.append(f"- specialists kept: {fit.get('n_specialists')}")
        lines.append(f"- inter-agent error correlation: {fit.get('error_correlation'):.3f}")
        lines.append(f"- fit tokens: prompt {fit.get('fit_prompt_tokens')}, "
                     f"completion {fit.get('fit_completion_tokens')}, calls {fit.get('fit_calls')}")
        lines.append("")

    # pre-registered verdicts
    lines.append("## pre-registered reads")
    lines.append("")
    pps = summary["methods"].get("boost_pps", {})
    if "vs_self_consistency_diff" in pps:
        lo = pps["vs_self_consistency_ci95"][0]
        verdict = "WIN (sequential conditioning beats independent sampling at matched budget)" if lo > 0 \
            else ("tie/loss (CI includes 0 or negative)" if lo <= 0 else "")
        lines.append(f"1. boost_pps vs self_consistency: diff {pps['vs_self_consistency_diff']:+.3f}, "
                     f"95% CI lower {lo:+.3f} -> {verdict}")
    if fit:
        gammas = [r["gamma"] for r in fit.get("rounds", [])]
        sustained = sum(1 for g in gammas if g > 0)
        lines.append(f"2. AdaBoost edge: gamma_t positive in {sustained}/{len(gammas)} rounds "
                     f"({'sustained past round 1, boosting story holds' if sustained >= 2 else 'dies by round 2, cross-problem variant NO-GO'})")
    lines.append("3. cost honesty: read accuracy against deploy tokens/q above, not calls.")
    lines.append("")
    return "\n".join(lines)


def main():
    load_env()
    # Fast first-signal tier by default. MATH is the headline benchmark because
    # Llama-3.1-8B is near the ceiling on GSM8K, leaving no room for a method to
    # show a gain. Groq's free tier has a daily token cap, so eval_n=50 is sized
    # to give a real signal in one session. Scale up with PILOT_EVAL_N once the
    # signal is promising; the cache makes a larger run resumable across days.
    # Small-scale tier sized to Groq's free 6000 tokens-per-minute ceiling. The
    # TPM limit counts prompt + reserved max_tokens per request, and the binding
    # case is the deepest sequential request (boost_pps round t carries t-1 prior
    # solutions; adaboost likewise). With budget 3, rounds 3, context pieces
    # capped at AGG_PROPOSAL_CHARS, and max_tokens 1024, the worst request stays
    # under 6000. A first run at budget 5 / 2048 tokens hit TPM 6000 (requested
    # 7061) on boost_pps. eval_n 30 keeps the whole 5-method sweep inside the
    # free quota for one session.
    cfg = RunConfig(
        method="all", dataset=os.environ.get("PILOT_DATASET", "math"),
        eval_n=int(os.environ.get("PILOT_EVAL_N", 30)),
        budget=int(os.environ.get("PILOT_BUDGET", 3)),
        seeds=(0,),
        fit_n=int(os.environ.get("PILOT_FIT_N", 60)),
        rounds=int(os.environ.get("PILOT_ROUNDS", 3)),
        hard_k=int(os.environ.get("PILOT_HARD_K", 2)),
        max_tokens=int(os.environ.get("PILOT_MAX_TOKENS", 1024)),
    )

    # Poll for the key for up to 6 hours, then give up so the task never runs
    # forever. SM can relaunch any time; nothing is lost.
    key = wait_for_key(max_wait=6 * 3600)
    if not key:
        print("[autorun] no key after 6h, exiting. Paste a key in .env and relaunch.", flush=True)
        sys.exit(3)
    print("[autorun] key detected, running preflight ...", flush=True)
    ok, msg = preflight(cfg, key)
    print(f"[autorun] {msg}", flush=True)
    if not ok:
        print("[autorun] aborting before spending quota. Fix the key/model and relaunch.", flush=True)
        sys.exit(2)
    os.environ["GROQ_API_KEY"] = key

    run_dir = os.path.join(cfg.out_dir, cfg.hash())
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    adapter = OpenAICompatAdapter(cfg.model, cfg.base_url, key, cfg.cache_dir, rpm=cfg.rpm)
    print(f"[autorun] loading {cfg.dataset} (eval {cfg.eval_n}, fit {cfg.fit_n}) ...", flush=True)
    test = load_split(cfg.dataset, "test", cfg.eval_n, cfg.eval_offset, cfg.cache_dir)
    train = load_split(cfg.dataset, "train", cfg.fit_n, cfg.fit_offset, cfg.cache_dir)
    assert not ({p.id for p in test} & {p.id for p in train}), "train/test leakage"

    summaries = []
    for name in ALL_METHODS:
        print(f"[autorun] running {name} ...", flush=True)
        try:
            if name == "boost_adaboost":
                summaries.append(run_adaboost(adapter, train, test, cfg, run_dir))
            else:
                summaries.append(run_per_problem(name, adapter, test, cfg, run_dir))
        except RuntimeError as e:
            # Almost always a Groq daily token/rate cap after retries. Every
            # successful call is already cached, so relaunching resumes for free
            # (completed methods replay instantly from cache).
            print(f"[autorun] '{name}' hit a hard API limit: {e}", flush=True)
            print("[autorun] progress is cached. Relaunch later (e.g. tomorrow) to resume "
                  "from where it stopped. No quota is re-spent on cached calls.", flush=True)
            sys.exit(4)

    summary = summarize(summaries, cfg, run_dir)
    print_summary(summary)
    report = build_report(summary, cfg)
    report_path = os.path.join(run_dir, "report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[autorun] report -> {report_path}")
    print(f"[autorun] artifacts -> {run_dir}")
    print("\n" + report)


if __name__ == "__main__":
    main()
