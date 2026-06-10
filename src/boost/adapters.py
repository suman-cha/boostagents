"""LLM adapters.

OpenAICompatAdapter speaks the OpenAI chat-completions REST API (Groq by
default) using only the standard library. MockAdapter is a deterministic offline
stand-in so the whole pipeline runs and is testable without any API key.

Both responses go through an on-disk cache keyed by the full request, so a
temperature-0 call is reproducible and a rerun never re-spends the free quota.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

# Groq sits behind Cloudflare, which 403s the default Python-urllib User-Agent
# (Cloudflare error 1010). A normal browser UA passes the bot filter.
_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# Per-call wall-clock backstop for the daily-token (TPD) soft limit. The rolling
# 24h window normally frees a call's tokens within a couple of minutes, so this
# only fires if the account is genuinely walled off with no refill.
TPD_MAX_WAIT = 6 * 3600.0


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool = False


def _req_key(model, messages, temperature, max_tokens, nonce) -> str:
    payload = json.dumps(
        [model, messages, round(float(temperature), 3), max_tokens, nonce],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class _Cache:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def get(self, key: str):
        p = os.path.join(self.path, key + ".json")
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
        return None

    def put(self, key: str, value: dict):
        p = os.path.join(self.path, key + ".json")
        with open(p, "w") as f:
            json.dump(value, f)


class OpenAICompatAdapter:
    def __init__(self, model, base_url, api_key, cache_dir, rpm=28):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.cache = _Cache(cache_dir)
        self.min_interval = 60.0 / max(rpm, 1)
        self._last = 0.0
        # OpenRouter recommends these headers for app attribution. They are
        # harmless elsewhere and do not enter the cache key, so caches stay valid.
        self.extra_headers = {}
        if "openrouter" in self.base_url:
            self.extra_headers = {
                "HTTP-Referer": "https://github.com/boostagents/harness",
                "X-Title": "BoostAgents harness",
            }

    def _throttle(self):
        dt = time.time() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.time()

    def chat(self, messages, temperature=0.0, max_tokens=1024, nonce=0) -> LLMResponse:
        key = _req_key(self.model, messages, temperature, max_tokens, nonce)
        hit = self.cache.get(key)
        if hit:
            return LLMResponse(hit["text"], hit["pt"], hit["ct"], cached=True)

        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode()
        url = self.base_url + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": _UA,
            **self.extra_headers,
        }
        last_err = None
        net_attempt = 0      # network/transient errors, capped at 6
        tpd_waited = 0.0     # cumulative wait on the daily-token soft limit
        while True:
            self._throttle()
            req = urllib.request.Request(url, data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                text = d["choices"][0]["message"]["content"]
                usage = d.get("usage", {})
                resp = LLMResponse(
                    text,
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
                self.cache.put(key, {"text": text, "pt": resp.prompt_tokens, "ct": resp.completion_tokens})
                return resp
            except urllib.error.HTTPError as e:
                last_err = e
                # Read the body once: it is needed both to classify the 429 and to
                # surface on a final raise.
                err_body = ""
                try:
                    err_body = e.read().decode(errors="replace")
                except Exception:
                    pass
                # Daily soft limit (Groq free-tier TPD, OpenRouter free-models-per-day).
                # This is NOT a hard outage: the budget refills (Groq's 24h rolling
                # window, OpenRouter's daily reset), so we wait it out rather than
                # give up. We recognize it by the provider message OR by a long
                # Retry-After, which a per-minute 429 never carries. It does NOT
                # consume the network-error budget, so one launch drains the daily
                # allowance to completion. A wall-clock backstop ends a call that is
                # genuinely walled off (no refill).
                ra = e.headers.get("Retry-After")
                try:
                    ra_val = float(ra) if ra is not None else None
                except ValueError:
                    ra_val = None
                lb = err_body.lower()
                soft_daily = e.code == 429 and (
                    "tokens per day" in lb or "tpd" in lb
                    or "per day" in lb or "per-day" in lb or "daily" in lb
                    or (ra_val is not None and ra_val > 60)
                )
                if soft_daily:
                    wait = min(ra_val if ra_val else 60.0, 120.0)
                    time.sleep(wait)
                    tpd_waited += wait
                    if tpd_waited > TPD_MAX_WAIT:
                        raise RuntimeError(
                            f"daily limit still blocked after {tpd_waited:.0f}s: {err_body[:200]}"
                        ) from e
                    continue
                # Other retryable: per-minute 429, generic 5xx, and Cloudflare's
                # transient edge errors 520-524 (522 = origin connection timeout),
                # which are not quota exhaustion and clear on a retry.
                if e.code in (429, 500, 502, 503, 520, 521, 522, 523, 524, 529):
                    retry_after = e.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else min(2 ** net_attempt, 30)
                    net_attempt += 1
                    if net_attempt >= 6:
                        raise RuntimeError(
                            f"HTTP {e.code} after {net_attempt} retries: {err_body[:200]}"
                        ) from e
                    time.sleep(wait)
                    continue
                # Non-retryable (e.g. 400, 413 payload too large). Surface the
                # body and raise RuntimeError so the runner's per-method handler
                # catches it instead of an uncaught HTTPError killing the run.
                raise RuntimeError(f"HTTP {e.code} on LLM call: {err_body[:300]}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                net_attempt += 1
                if net_attempt >= 6:
                    raise RuntimeError(f"LLM call failed after retries: {last_err}") from e
                time.sleep(min(2 ** net_attempt, 30))
                continue


class MockAdapter:
    """Deterministic offline adapter.

    Returns a parseable chain of thought whose final number varies with the
    messages, temperature, and nonce, so vote-based methods are genuinely
    exercised. It does not see gold answers, so accuracy under the mock is
    meaningless by design. The mock proves the pipeline runs, not that a method
    is good.
    """

    def __init__(self, model="mock", **_):
        self.model = model

    def chat(self, messages, temperature=0.0, max_tokens=1024, nonce=0) -> LLMResponse:
        blob = json.dumps([m.get("content", "") for m in messages]) + f"|{temperature}|{nonce}"
        h = int(hashlib.sha256(blob.encode()).hexdigest(), 16)
        val = h % 100
        text = f"Let me reason step by step about the quantities involved. Therefore the answer is {val}."
        pt = sum(len(m.get("content", "")) // 4 for m in messages)
        ct = len(text) // 4
        return LLMResponse(text, pt, ct)
