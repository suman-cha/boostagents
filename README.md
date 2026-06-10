# BoostAgents

A small, reproducible harness that asks one question. Does sequential,
residual-targeted, weighted multi-agent collaboration beat parallel and
single-agent baselines at a matched budget, on the same frozen model and the
same data.

The motivating idea is to port boosting (AdaBoost) to frozen black-box LLM
agents at inference time. Instead of running agents in parallel and voting, the
agents run in sequence and each one targets the residual error of its
predecessors. Every method runs through one shared solver prompt, one shared
answer parser, and one shared scoring path, so any accuracy gap is attributable
to the method and not to scoring or prompt asymmetry.

## Methods

All methods are matched on a per-problem call budget `B`.

| method | family | idea |
|---|---|---|
| `single` | baseline | one greedy solver, the floor and the strong-single reference |
| `self_consistency` | parallel | `B` independent samples, majority vote |
| `moa` | parallel | `B-1` proposers plus one aggregator, Mixture-of-Agents style |
| `boost_pps` | sequential | per-problem boosting, agent `t` reads agents `1..t-1` and targets their residual, plurality vote |
| `boost_typed` | sequential | typed-residual routing, each agent first diagnoses the predecessor as CORRECT / LOCAL (fix the slip) / GLOBAL (discard and restart), with asymmetric temperature (hot early for diversity, cool late for stable correction) |
| `boost_judge` | sequential | answer-hidden relay, the first agents improve the reasoning with the final answer masked, a final judge reads the masked chain and states the answer, with confidence propagated forward |
| `boost_adaboost` | cross-problem | fits a sequence of specialist agents on the train split with 0/1-correctness reweighting, then deploys the frozen weighted ensemble on the test split |

## Install

```bash
pip install -r requirements.txt   # datasets + sympy, for the real benchmark
```

The offline mock pipeline needs nothing beyond the standard library.

## Run

Offline pipeline check, no key and no network needed:

```bash
python run.py --smoke
python tests/test_smoke.py
```

Real run, after putting a key in `.env` (copy `.env.example`):

```bash
# one model, all methods, on MATH-500
python run.py --method all --dataset math --eval-n 120 --budget 3 --seeds 0

# pick any OpenAI-compatible model and endpoint
python run.py --method all --dataset math --eval-n 60 \
  --model llama-3.3-70b-versatile \
  --provider groq --base-url https://api.groq.com/openai/v1
```

`autorun.py` is a hands-off orchestrator that waits for a key, runs a preflight,
runs the full sweep, and writes a report. `sweep_groq.sh` runs the same harness
across a ladder of models for a generality study. Both are resumable. Every
model call is cached on disk by request hash, so an interrupted run replays the
finished work for free and never re-spends quota.

## Providers

The client speaks the OpenAI chat-completions REST API, so any OpenAI-compatible
endpoint works by setting `--model`, `--provider`, and `--base-url`. It has been
exercised on Groq's free tier (`GROQ_API_KEY`) and is wired for OpenRouter
(`OPENROUTER_API_KEY`). The client is patient with a provider's daily token
limit, waiting it out rather than failing, so one launch drains a free-tier
daily allowance to completion across as many days as it takes.

## Outputs and reproducibility

Each run writes to `results/<config_hash>/`:

- the resolved `config.json` and its content hash, so a number always traces to
  the exact setup that produced it,
- per-problem JSONL for every method, recording every call, the parsed answer,
  token counts, and votes,
- `boost_adaboost_fit.json`, the per-round fit diagnostics (`eps_t`, the
  weak-learning edge `gamma_t = 1/2 - eps_t`, `alpha_t`, train and tail accuracy,
  inter-agent error correlation),
- `summary.json`, with accuracy, paired bootstrap confidence intervals, paired
  differences against `single` and `self_consistency`, and token accounting.

Main comparisons use a paired paper-level bootstrap with a fixed seed and
temperature 0.

## Budget and fairness

`--budget B` is the number of deploy-time model calls per test problem, and all
methods are matched on `B`. Token accounting is reported separately, because
sequential conditioning makes the boosting methods spend more tokens per call
than independent sampling does, so a fair claim is read on the
accuracy-versus-tokens frontier rather than on call count alone. AdaBoost
fit-time tokens are reported separately from deploy-time tokens.

A known confound to control for is generation truncation. A short `max_tokens`
cuts long solutions off before the final answer, and it does so unequally across
methods (a single-shot method is penalized more than a sampling method that can
recover a finished sample) and across models (a reasoning model that emits a long
hidden chain-of-thought is truncated far more than a non-reasoning one). Audit
the truncation rate per method and per model before ranking, and raise the cap
for reasoning models.

## Repository layout

```
run.py            CLI entry point
autorun.py        hands-off single-model orchestrator
sweep_groq.sh     multi-model capability-ladder sweep
src/boost/
  config.py       RunConfig dataclass and content hash
  adapters.py     OpenAI-compatible HTTP client (+ deterministic mock) with on-disk cache
  data.py         GSM8K and MATH-500 loaders, train/test disjoint
  domain.py       per-dataset prompts and answer extraction/normalization
  methods.py      the seven methods
  adaboost.py     cross-problem AdaBoost fit and deploy
  scoring.py      answer equivalence and paired bootstrap
tests/test_smoke.py   offline end-to-end test on the mock adapter
```

## License

MIT, see `LICENSE`.
