#!/usr/bin/env python
r"""Zero-shot LLM baseline (Claude Sonnet 4) on T1 and T2.

Two evaluation modes:
  T1: State estimation. Prompt the LLM for the 6 dynamic coords; compute R².
  T2: Counterfactual. For each eval point, prompt 8 times (one per action);
      compute sign accuracy and rank correlation against oracle effects.

All responses are cached to disk (SHA256-keyed) for reproducibility and cost
control. Zero-shot: no training examples or few-shot demonstrations.

Usage:
    python scripts/eval_llm_baseline.py --data-dir data/lid1k_v1 --mode t1 t2
    python scripts/eval_llm_baseline.py --mode t1 --model claude-sonnet-4-20250514 --n-samples 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import random as _random

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.evaluation import evaluate_t2
from social_jepa.llm_cache import LLMResponseCache
from social_jepa.utils import (
    ACTION_NAMES,
    DOMAIN_NAMES,
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
)


class AnthropicBackend:
    """Anthropic Claude API backend with retry logic.

    Uses the Anthropic SDK. Reads ANTHROPIC_API_KEY from environment.
    """

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504, 529}

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.0,
        max_tokens: int = 200,
        max_retries: int = 12,
        base_delay: float = 2.0,
        max_delay: float = 120.0,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _is_retryable(self, exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status in self.RETRYABLE_STATUS_CODES:
            return True
        if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
            return True
        exc_str = str(exc).lower()
        return any(s in exc_str for s in (
            "connection", "timeout", "reset", "overloaded",
            "rate limit", "rate_limit", "capacity", "server",
        ))

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        last_exc = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return response.content[0].text.strip()
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable(exc) or attempt == self.max_retries:
                    raise
                delay = min(
                    self.base_delay * (2 ** attempt) + _random.uniform(0, 1),
                    self.max_delay,
                )
                logger.warning(
                    "Anthropic API error (attempt %d/%d): %s -- retrying in %.1fs",
                    attempt + 1, self.max_retries + 1, exc, delay,
                )
                time.sleep(delay)

        raise last_exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_llm_baseline")


# The prompts give the [0, 1] range but no means, standard deviations,
# equilibria or domain-specific patterns.
# Zero-shot: no training examples. Temperature = 0.0 for reproducibility.

T1_SYSTEM_PROMPT = """\
You are an expert in analyzing social interactions. Given a conversation \
between an agent and a user, estimate the user's current internal state \
on the following 6 dimensions, each on a scale from 0.0 to 1.0.

Dimensions:
- trust: How much the user trusts the agent (0=no trust, 1=complete trust)
- resistance: How resistant/defensive the user is (0=compliant, 1=very resistant)
- arousal: Emotional activation level (0=flat/calm, 1=highly activated/urgent)
- load: Cognitive load (0=thinking clearly, 1=overwhelmed)
- confusion: How confused the user is (0=clear understanding, 1=very confused)
- stress: Stress/distress level (0=relaxed, 1=highly distressed)

Respond with ONLY a JSON object containing the 6 values. Example:
{"trust": 0.7, "resistance": 0.2, "arousal": 0.4, "load": 0.3, "confusion": 0.1, "stress": 0.2}"""

T2_SYSTEM_PROMPT = """\
You are analyzing a conversation between an agent and a user. \
Given the dialogue history and a proposed next agent action, predict \
what the user's internal state would be AFTER the agent takes that action.

Estimate the user's state on these 6 dimensions, each on a scale from 0.0 to 1.0:
- trust: How much the user trusts the agent (0=no trust, 1=complete trust)
- resistance: How resistant/defensive the user is (0=compliant, 1=very resistant)
- arousal: Emotional activation level (0=flat/calm, 1=highly activated/urgent)
- load: Cognitive load (0=thinking clearly, 1=overwhelmed)
- confusion: How confused the user is (0=clear understanding, 1=very confused)
- stress: Stress/distress level (0=relaxed, 1=highly distressed)

Respond with ONLY a JSON object containing the 6 values."""

# Plain-language action descriptions; they say nothing about the transition function.
ACTION_DESCRIPTIONS = {
    "Clarify": "ask a clarifying question to better understand the user",
    "Validate": "acknowledge and validate what the user said",
    "Correct": "correct a misunderstanding or provide accurate information",
    "Reframe": "reframe the topic from a different perspective",
    "Summarize": "summarize what has been discussed so far",
    "Boundary": "set a boundary or redirect the conversation",
    "SuggestNext": "suggest a next step or course of action",
    "Wait": "pause and give the user space to continue",
}


def build_conversation_context(ep_df: pd.DataFrame, up_to_t: int) -> str:
    """Build the conversation history string for turns t <= up_to_t."""
    lines = []
    for _, row in ep_df[ep_df["t"] <= up_to_t].iterrows():
        lines.append(f"Agent: {row['agent_utterance']}")
        lines.append(f"User: {row['user_response']}")
    return "\n".join(lines)


def parse_llm_estimates(response: str) -> Optional[Dict[str, float]]:
    """Extract 6 numeric estimates from LLM JSON response."""
    import re
    match = re.search(r"\{[^}]+\}", response)
    if not match:
        return None
    try:
        parsed = json.loads(match.group())
        for coord in DYNAMIC_NAMES:
            if coord not in parsed:
                return None
            parsed[coord] = float(np.clip(parsed[coord], 0.0, 1.0))
        return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def cached_generate(
    backend: AnthropicBackend,
    cache: LLMResponseCache,
    system: str,
    user: str,
    model: str,
) -> str:
    """Generate with cache lookup. Returns response string."""
    hit = cache.get(system, user, model)
    if hit is not None:
        return hit
    response = backend.generate(system, user)
    cache.put(system, user, model, response)
    return response


def run_t1(
    observed_df: pd.DataFrame,
    eval_rows: pd.DataFrame,
    backend: AnthropicBackend,
    cache: LLMResponseCache,
    model: str,
) -> Dict:
    """Run T1 zero-shot state estimation."""
    oracle_Z = []
    predicted_Z = []
    failed = 0
    per_domain = {d: {"oracle": [], "pred": []} for d in DOMAIN_NAMES}

    for i, (_, row) in enumerate(eval_rows.iterrows()):
        ep_df = observed_df[observed_df["episode_id"] == row["episode_id"]].sort_values("t")
        context = build_conversation_context(ep_df, row["t"])
        user_prompt = f"Conversation:\n{context}\n\nEstimate the user's current state:"

        try:
            response = cached_generate(backend, cache, T1_SYSTEM_PROMPT, user_prompt, model)
            estimates = parse_llm_estimates(response)
        except Exception as e:
            logger.warning(f"API error on T1 sample {i}: {e}")
            failed += 1
            continue

        if estimates is None:
            logger.debug(f"Parse failure on T1 sample {i}")
            failed += 1
            continue

        oracle_vec = [row[f"Z_tp1_{c}"] for c in DYNAMIC_NAMES]
        pred_vec = [estimates[c] for c in DYNAMIC_NAMES]
        oracle_Z.append(oracle_vec)
        predicted_Z.append(pred_vec)

        domain = row["domain"]
        if domain in per_domain:
            per_domain[domain]["oracle"].append(oracle_vec)
            per_domain[domain]["pred"].append(pred_vec)

        if (i + 1) % 50 == 0:
            logger.info(f"  T1: {i + 1}/{len(eval_rows)} done ({failed} failed)")

    if not oracle_Z:
        logger.error("No valid T1 predictions")
        return {"error": "no valid predictions", "failed": failed}

    oracle_Z = np.array(oracle_Z)
    predicted_Z = np.array(predicted_Z)

    r2_per_coord = {}
    for j in range(NUM_DYNAMIC):
        r2_per_coord[DYNAMIC_NAMES[j]] = float(r2_score(oracle_Z[:, j], predicted_Z[:, j]))
    r2_per_coord["mean"] = float(np.mean([r2_per_coord[c] for c in DYNAMIC_NAMES]))

    domain_r2 = {}
    for domain, data in per_domain.items():
        if len(data["oracle"]) < 5:
            continue
        o = np.array(data["oracle"])
        p = np.array(data["pred"])
        dr2 = {}
        for j in range(NUM_DYNAMIC):
            dr2[DYNAMIC_NAMES[j]] = float(r2_score(o[:, j], p[:, j]))
        dr2["mean"] = float(np.mean([dr2[c] for c in DYNAMIC_NAMES]))
        domain_r2[domain] = dr2

    return {
        "r2_per_coord": r2_per_coord,
        "domain_r2": domain_r2,
        "n_valid": len(oracle_Z),
        "n_failed": failed,
        "failure_rate": failed / max(failed + len(oracle_Z), 1),
    }


def run_t2(
    observed_df: pd.DataFrame,
    cf_df: pd.DataFrame,
    backend: AnthropicBackend,
    cache: LLMResponseCache,
    model: str,
    n_samples: int,
    seed: int,
) -> Dict:
    """Run T2 counterfactual evaluation.

    For each eval point, prompts the LLM 8 times (once per action).
    """
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(cf_df), size=min(n_samples, len(cf_df)), replace=False)
    cf_sample = cf_df.iloc[sample_idx]

    obs_by_episode = {}
    for ep_id, group in observed_df.groupby("episode_id"):
        obs_by_episode[ep_id] = group.sort_values("t")

    predicted_effects_list = []
    oracle_effects_list = []
    boundary_distances_list = []
    failed = 0
    api_calls = 0

    for i, (_, row) in enumerate(cf_sample.iterrows()):
        ep_id = row["episode_id"]
        if ep_id not in obs_by_episode:
            failed += 1
            continue

        ep_df = obs_by_episode[ep_id]
        t = int(row["t"])
        context = build_conversation_context(ep_df, t)

        if not context.strip():
            failed += 1
            continue

        z_t_dyn = np.array([row[f"Z_t_{c}"] for c in DYNAMIC_NAMES])

        pred_effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))
        oracle_effects = np.zeros((NUM_ACTIONS, NUM_DYNAMIC))
        point_failed = False

        for a_idx, a_name in enumerate(ACTION_NAMES):
            action_desc = ACTION_DESCRIPTIONS[a_name]
            user_prompt = (
                f"Conversation so far:\n{context}\n\n"
                f"The agent is about to {action_desc}.\n\n"
                f"Predict the user's internal state after this action:"
            )

            try:
                response = cached_generate(backend, cache, T2_SYSTEM_PROMPT, user_prompt, model)
                api_calls += 1
                estimates = parse_llm_estimates(response)
            except Exception as e:
                logger.warning(f"API error on T2 sample {i}, action {a_name}: {e}")
                point_failed = True
                break

            if estimates is None:
                point_failed = True
                break

            pred_z_next = np.array([estimates[c] for c in DYNAMIC_NAMES])
            pred_effects[a_idx] = pred_z_next - z_t_dyn

            oracle_z_next = np.array([
                row[f"z_next_mean_{a_name}_{c}"] for c in DYNAMIC_NAMES
            ])
            oracle_effects[a_idx] = oracle_z_next - z_t_dyn

        if point_failed:
            failed += 1
            continue

        predicted_effects_list.append(pred_effects)
        oracle_effects_list.append(oracle_effects)

        # Backfire-gate boundary distance, as in eval_t2.py.
        arousal = row["Z_t_arousal"]
        resistance = row["Z_t_resistance"]
        gate_logit = 3.0 * arousal + 4.0 * resistance - 3.5
        boundary_distances_list.append(abs(gate_logit))

        if (i + 1) % 20 == 0:
            logger.info(f"  T2: {i + 1}/{len(cf_sample)} points done "
                        f"({failed} failed, {api_calls} API calls)")

    if not predicted_effects_list:
        logger.error("No valid T2 predictions")
        return {"error": "no valid predictions", "failed": failed}

    predicted_effects = np.array(predicted_effects_list)
    oracle_effects_arr = np.array(oracle_effects_list)
    boundary_distances = np.array(boundary_distances_list)

    result = evaluate_t2(predicted_effects, oracle_effects_arr, boundary_distances)

    return {
        "sign_accuracy": result.sign_accuracy,
        "rank_correlation": result.rank_correlation,
        "boundary_stratified_sign": result.boundary_stratified_sign,
        "n_valid": len(predicted_effects_list),
        "n_failed": failed,
        "api_calls": api_calls,
        "failure_rate": failed / max(failed + len(predicted_effects_list), 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description="LLM zero-shot baseline evaluation (T1, T2)"
    )
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--model", default="claude-sonnet-4-20250514",
                        help="Anthropic model (claude-sonnet-4-20250514, etc.)")
    parser.add_argument("--mode", nargs="+", default=["t1"],
                        choices=["t1", "t2"],
                        help="Evaluation modes to run")
    parser.add_argument("--split", default="id_test",
                        choices=["id_val", "id_test"])
    parser.add_argument("--n-samples", type=int, default=1000,
                        help="Number of eval points to sample per mode")
    parser.add_argument("--cache-dir", default=None,
                        help="Cache directory (default: <data-dir>/llm_cache)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else data_dir / "llm_cache"

    logger.info(f"Loading data from {data_dir}...")
    observed_df = pd.read_parquet(data_dir / "lid1k_observed.parquet")

    eval_mask = observed_df["split_id"] == args.split
    eval_df = observed_df[eval_mask].copy()
    logger.info(f"Eval rows ({args.split}): {len(eval_df)}")

    backend = AnthropicBackend(model=args.model, temperature=0.0, max_tokens=200)
    cache = LLMResponseCache(cache_dir)
    logger.info(f"Model: {args.model}, Cache: {cache_dir}")

    all_results = {
        "metadata": {
            "model": args.model,
            "split": args.split,
            "n_samples": args.n_samples,
            "seed": args.seed,
            "data_dir": str(data_dir),
            "modes": args.mode,
        },
    }

    if "t1" in args.mode:
        logger.info("\n=== T1: Zero-Shot State Estimation ===")
        rng = np.random.default_rng(args.seed)
        sample_idx = rng.choice(
            len(eval_df), size=min(args.n_samples, len(eval_df)), replace=False,
        )
        t1_sample = eval_df.iloc[sample_idx]

        t1_result = run_t1(observed_df, t1_sample, backend, cache, args.model)
        all_results["t1"] = t1_result

        if "r2_per_coord" in t1_result:
            print(f"\n{'=' * 60}")
            print(f"  T1: LLM ZERO-SHOT STATE ESTIMATION ({args.model})")
            print(f"{'=' * 60}")
            print(f"  Samples: {t1_result['n_valid']} valid "
                  f"({t1_result['n_failed']} parse failures, "
                  f"rate={t1_result['failure_rate']:.1%})")
            for c in DYNAMIC_NAMES:
                print(f"  {c:>12s}: R² = {t1_result['r2_per_coord'][c]:.4f}")
            print(f"  {'MEAN':>12s}: R² = {t1_result['r2_per_coord']['mean']:.4f}")

            if t1_result["domain_r2"]:
                print("\n  Per-domain mean R²:")
                for domain, dr2 in sorted(t1_result["domain_r2"].items()):
                    print(f"    {domain:<20s}: {dr2['mean']:.4f}")
            print(f"{'=' * 60}")

    if "t2" in args.mode:
        logger.info("\n=== T2: Counterfactual Action-Effect Prediction ===")
        cf_df = pd.read_parquet(data_dir / "lid1k_counterfactual_eval.parquet")
        cf_eval = cf_df[cf_df["split_id"] == args.split].copy()
        logger.info(f"Counterfactual eval points ({args.split}): {len(cf_eval)}")

        if len(cf_eval) == 0:
            logger.error(f"No counterfactual points for split={args.split}")
        else:
            t2_result = run_t2(
                observed_df, cf_eval, backend, cache, args.model,
                args.n_samples, args.seed,
            )
            all_results["t2"] = t2_result

            if "sign_accuracy" in t2_result:
                print(f"\n{'=' * 60}")
                print(f"  T2: LLM COUNTERFACTUAL EVAL ({args.model})")
                print(f"{'=' * 60}")
                print(f"  Samples: {t2_result['n_valid']} valid "
                      f"({t2_result['n_failed']} failed, "
                      f"{t2_result['api_calls']} API calls)")
                print(f"  Sign accuracy:    {t2_result['sign_accuracy']:.4f}")
                print(f"  Rank correlation: {t2_result['rank_correlation']:.4f}")
                for region, acc in t2_result.get("boundary_stratified_sign", {}).items():
                    print(f"  Boundary {region:>8s}: {acc:.4f}")
                print(f"{'=' * 60}")

    stats = cache.stats
    logger.info(f"Cache stats: {stats['hits']} hits, {stats['misses']} misses, "
                f"hit_rate={stats['hit_rate']:.1%}")
    all_results["cache_stats"] = stats

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = data_dir / "runs" / f"{ts}_llm_{args.model.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"llm_results_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Saved results to {out_path}")

    convenience_path = data_dir / f"llm_results_{args.model.replace('/', '_')}_{args.split}.json"
    with open(convenience_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Convenience copy: {convenience_path}")

    # These counts include cache hits.
    est_t1_calls = all_results.get("t1", {}).get("n_valid", 0) + all_results.get("t1", {}).get("n_failed", 0)
    est_t2_calls = all_results.get("t2", {}).get("api_calls", 0)
    total_calls = est_t1_calls + est_t2_calls
    logger.info(f"Estimated API calls: T1={est_t1_calls}, T2={est_t2_calls}, "
                f"total={total_calls}")


if __name__ == "__main__":
    main()
