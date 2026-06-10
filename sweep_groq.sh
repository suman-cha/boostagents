#!/bin/zsh
# Multi-model capability-ladder sweep on Groq's free models (no OpenRouter key).
# Runs the full 7-method harness per model at one shared config so the cross-model
# comparison is fair. Each Groq model has its own daily token budget, and the
# patient adapter waits out each model's limit, so one launch grinds the whole
# ladder over days. Resumable: a model whose summary.json exists is skipped, and
# every model call is cached, so a relaunch never re-spends quota.
cd "$(dirname "$0")" || exit 1
PY=/opt/anaconda3/bin/python3

# capability ladder x families, all free on Groq, small -> large.
# NOTE: openai/gpt-oss-20b and gpt-oss-120b are excluded. On Groq's plain
# chat-completions endpoint they emit harmony-format tool calls and 400 with
# "Tool choice is none, but model called a tool", incompatible with this harness.
MODELS=(
  "llama-3.1-8b-instant"                       # Meta, ~8B
  "qwen/qwen3-32b"                              # Qwen, ~32B
  "meta-llama/llama-4-scout-17b-16e-instruct"  # Meta Llama-4, MoE ~17B active
  "llama-3.3-70b-versatile"                     # Meta, ~70B
)
N=30; MT=1024; B=3; FITN=60; ROUNDS=3; HARDK=2; RPM=28
BASE="https://api.groq.com/openai/v1"

# no duplicate sweep: if a run.py is already grinding, leave it alone
if pgrep -f "[p]ython3 run.py" > /dev/null; then
  echo "[sweep] a run.py is already active, leaving it to continue (no duplicate)"
  exit 0
fi

for M in "${MODELS[@]}"; do
  DIR=$($PY - "$M" <<'PY'
import sys,os; sys.path.insert(0,"src")
from boost.config import RunConfig
m=sys.argv[1]
c=RunConfig(method="all",dataset="math",eval_n=30,budget=3,seeds=(0,),model=m,
            provider="groq",base_url="https://api.groq.com/openai/v1",rpm=28,
            fit_n=60,rounds=3,hard_k=2,max_tokens=1024)
print(os.path.join("results",c.hash()))
PY
)
  if [ -f "$DIR/summary.json" ]; then
    echo "[sweep] $M already complete ($DIR), skipping"
    continue
  fi
  echo "[sweep] === running $M -> $DIR ==="
  $PY run.py --method all --dataset math --eval-n $N --budget $B --seeds 0 \
    --model "$M" --provider groq --base-url "$BASE" --rpm $RPM \
    --fit-n $FITN --rounds $ROUNDS --hard-k $HARDK --max-tokens $MT
  if [ ! -f "$DIR/summary.json" ]; then
    echo "[sweep] WARNING $M did not finish (hard error or daily wall); cache kept, moving to next model"
    continue
  fi
  echo "[sweep] $M done"
done
echo "[sweep] ALL MODELS COMPLETE"
