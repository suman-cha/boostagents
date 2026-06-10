#!/bin/zsh
# Resume the full n=120 MATH run (7 methods incl. boost_typed + boost_judge)
# after the Groq free-tier TPD quota resets. Every completed call is cached, so
# single / self_consistency / partial-moa replay for free and the run continues
# from where the quota cut it off. Safe to run repeatedly across days until the
# report is written.
cd "$(dirname "$0")" || exit 1

PY=/opt/anaconda3/bin/python3

# Pilot tier. Must match what autorun.py reads so the derived config hash lines up.
export PILOT_EVAL_N=120 PILOT_FIT_N=120 PILOT_BUDGET=3 PILOT_ROUNDS=3 \
       PILOT_HARD_K=2 PILOT_MAX_TOKENS=1024 HF_HUB_DISABLE_PROGRESS_BARS=1

# Derive the active run dir from the live config so a config change never leaves
# this script pointing at a stale hash (the 29ef6691f7e0 -> 904c602c42a3 drift bug).
RUN_DIR=$($PY - <<'PY'
import os, sys
sys.path.insert(0, "src")
from boost.config import RunConfig
cfg = RunConfig(
    method="all", dataset=os.environ.get("PILOT_DATASET", "math"),
    eval_n=int(os.environ.get("PILOT_EVAL_N", 30)),
    budget=int(os.environ.get("PILOT_BUDGET", 3)), seeds=(0,),
    fit_n=int(os.environ.get("PILOT_FIT_N", 60)),
    rounds=int(os.environ.get("PILOT_ROUNDS", 3)),
    hard_k=int(os.environ.get("PILOT_HARD_K", 2)),
    max_tokens=int(os.environ.get("PILOT_MAX_TOKENS", 1024)),
)
print(os.path.join("results", cfg.hash()))
PY
)
echo "[resume] active run dir: $RUN_DIR"

# already done? then stop.
if [ -f "$RUN_DIR/report.md" ]; then
  echo "[resume] report already exists, nothing to do"
  exit 0
fi

# already in flight? leave it to continue, do not spawn a duplicate that competes
# for the same daily-token drip and cache (the patient adapter keeps one launch
# alive for days, so the cron's job is only to relaunch a run that truly died).
# The [p] regex trick matches the real "python3 autorun.py" process but never a
# helper (this script, a watcher) whose own command line merely mentions the name.
if pgrep -f "[p]ython3 autorun.py" > /dev/null; then
  echo "[resume] an autorun is already running, leaving it to continue (no duplicate)"
  exit 0
fi

# quota probe: a large-ish call. if it 429s on TPD, the quota has NOT refilled yet.
PROBE=$(/opt/anaconda3/bin/python3 - <<'PY'
import json,urllib.request,urllib.error
key=open(".env").read().split("GROQ_API_KEY=")[1].strip().split("\n")[0]
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
body=json.dumps({"model":"llama-3.1-8b-instant","messages":[{"role":"user","content":"x"*1200}],"max_tokens":900}).encode()
req=urllib.request.Request("https://api.groq.com/openai/v1/chat/completions",data=body,
  headers={"Authorization":f"Bearer {key}","Content-Type":"application/json","User-Agent":UA})
try:
  urllib.request.urlopen(req,timeout=60); print("READY")
except urllib.error.HTTPError as e:
  b=e.read().decode(errors="replace")
  print("TPD_BLOCKED" if "tokens per day" in b or "TPD" in b else f"OTHER_{e.code}")
except Exception as e:
  print(f"ERR_{type(e).__name__}")
PY
)
echo "[resume] quota probe: $PROBE"
if [ "$PROBE" != "READY" ]; then
  echo "[resume] quota not reset yet ($PROBE); will try again on the next scheduled fire"
  exit 2
fi

echo "[resume] quota is open, launching full run"
$PY autorun.py
