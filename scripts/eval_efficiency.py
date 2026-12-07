#!/usr/bin/env python
r"""Efficiency timing benchmark for Social-JEPA vs GenWM.

Measures wall-clock latency for:
  - Social-JEPA: encoder forward, predictor K-step rollout, full pipeline.
  - GenWM (causal LM): single-step text generation, K-step autoregressive
    rollout.
  - One CEM planning step: timed for Social-JEPA; extrapolated for GenWM from
    its single-step latency.

Usage:
    # JEPA-only benchmark:
    python scripts/eval_efficiency.py --data-dir data/lid1k_v1 --device cuda \
        --checkpoint path/to/social_jepa_best_encoding_r2.pt

    # Full comparison including GenWM, as in the paper (one run per GenWM model):
    python scripts/eval_efficiency.py --data-dir data/lid1k_v1 --device cuda \
        --checkpoint path/to/social_jepa_best_encoding_r2.pt \
        --genwm-checkpoint path/to/genwm_dir \
        --genwm-model openai-community/gpt2 --run-tag gpt2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.dataset import LIDDataset, lid_collate_fn
from social_jepa.model import SocialJEPA
from social_jepa.utils import NUM_DYNAMIC, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_efficiency")


def load_jepa_model(ckpt_path: Path, device: str) -> SocialJEPA:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    proj_weight = model_state["encoder.projection.weight"]
    d_s = proj_weight.shape[0]
    model = SocialJEPA(backbone_name="roberta-base", d_s=d_s)
    model.load_state_dict(model_state, strict=False)
    model = model.to(device)
    model.eval()
    logger.info(f"Loaded JEPA (d_s={d_s}) from {ckpt_path}")
    return model


def prepare_test_inputs(
    data_dir: Path,
    tokenizer,
    K: int,
    device: str,
    n_samples: int = 100,
) -> dict:
    """Load n_samples from id_test and prepare tensors for benchmarking."""
    ds = LIDDataset.from_parquet(
        data_dir / "lid1k_observed.parquet", tokenizer, K=K,
        split_filter="id_test", include_oracle=True,
    )
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=n_samples, shuffle=False,
                        collate_fn=lid_collate_fn, num_workers=0)
    batch = next(iter(loader))
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "actions": batch["actions"].to(device),
        "time_gaps": batch["time_gaps"].to(device),
    }


def prepare_genwm_inputs(
    data_dir: Path, n_samples: int = 20,
) -> dict:
    """Prepare text inputs for GenWM benchmarking from parquet."""
    import pandas as pd
    from social_jepa.baselines import GenWMBaseline

    df = pd.read_parquet(data_dir / "lid1k_observed.parquet")
    test_df = df[df["split_id"] == "id_test"].copy()

    input_texts = []
    episode_data = []
    for ep_id, ep_df in test_df.groupby("episode_id"):
        ep_df = ep_df.sort_values("t")
        agents = ep_df["agent_utterance"].tolist()
        users = ep_df["user_response"].tolist()
        actions = ep_df["action_name"].tolist()
        dts = ep_df["delta_t"].tolist()

        # Single-step input at t=5 (enough history)
        t = min(5, len(ep_df) - 1)
        inp = GenWMBaseline.format_input(agents, users, actions[t], dts[t], up_to_t=t)
        input_texts.append(inp)
        episode_data.append({
            "agents": agents, "users": users,
            "actions": actions, "dts": dts, "start_t": t,
        })
        if len(input_texts) >= n_samples:
            break

    return {"input_texts": input_texts, "episode_data": episode_data}


def time_fn_gpu(
    fn: Callable,
    n_warmup: int,
    n_trials: int,
    device: str,
) -> Dict[str, float]:
    """Time a callable with GPU synchronization. Returns stats in milliseconds."""
    use_cuda = device.startswith("cuda")

    for _ in range(n_warmup):
        fn()
        if use_cuda:
            torch.cuda.synchronize()

    if use_cuda:
        # Use CUDA events for sub-ms precision
        timings = []
        for _ in range(n_trials):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            fn()
            end_event.record()
            torch.cuda.synchronize()
            timings.append(start_event.elapsed_time(end_event))
    else:
        timings = []
        for _ in range(n_trials):
            t0 = time.perf_counter_ns()
            fn()
            timings.append((time.perf_counter_ns() - t0) / 1e6)

    arr = np.array(timings)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n_trials": n_trials,
    }


# JEPA benchmarks

def benchmark_jepa_encoder(
    model: SocialJEPA,
    inputs: dict,
    device: str,
    batch_size: int,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time encoder forward pass for a single sample or batch."""
    ids = inputs["input_ids"][:batch_size, 0]  # (B, L), step 0
    mask = inputs["attention_mask"][:batch_size, 0]

    @torch.no_grad()
    def fn():
        model.encoder(ids, mask, corrupt=False)

    return time_fn_gpu(fn, n_warmup, n_trials, device)


def benchmark_jepa_rollout(
    model: SocialJEPA,
    inputs: dict,
    device: str,
    batch_size: int,
    K: int,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time predictor rollout only (encoder output pre-computed)."""
    ids = inputs["input_ids"][:batch_size, 0]
    mask = inputs["attention_mask"][:batch_size, 0]
    actions = inputs["actions"][:batch_size, :K]
    time_gaps = inputs["time_gaps"][:batch_size, :K]

    with torch.no_grad():
        s0 = model.encoder(ids, mask, corrupt=False)

    @torch.no_grad()
    def fn():
        model.predictor.rollout(s0, actions, time_gaps)

    return time_fn_gpu(fn, n_warmup, n_trials, device)


def benchmark_jepa_full(
    model: SocialJEPA,
    inputs: dict,
    device: str,
    batch_size: int,
    K: int,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time full pipeline: encoder + rollout."""
    ids = inputs["input_ids"][:batch_size]
    mask = inputs["attention_mask"][:batch_size]
    actions = inputs["actions"][:batch_size, :K]
    time_gaps = inputs["time_gaps"][:batch_size, :K]

    @torch.no_grad()
    def fn():
        model(ids, mask, actions, time_gaps)

    return time_fn_gpu(fn, n_warmup, n_trials, device)


def benchmark_cem_planning(
    model: SocialJEPA,
    inputs: dict,
    device: str,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time one CEM planning step (population x iterations candidate evaluations)."""
    from sklearn.linear_model import Ridge
    from social_jepa.planning import (
        CEMPlanner, T3Config, make_jepa_score_fn, REWARD_WEIGHTS,
    )

    ids = inputs["input_ids"][:32, 0]
    mask = inputs["attention_mask"][:32, 0]

    with torch.no_grad():
        emb = model.encoder(ids, mask, corrupt=False).cpu().numpy()

    # Random targets: this probe exists only to time the CEM step
    dummy_Z = np.random.randn(emb.shape[0], NUM_DYNAMIC)
    probe = Ridge().fit(emb, dummy_Z)

    t3_cfg = T3Config(horizon=5, population=256, iterations=5)
    score_fn = make_jepa_score_fn(
        model.predictor, probe, REWARD_WEIGHTS, torch.device(device),
    )
    planner = CEMPlanner(score_fn, cfg=t3_cfg, rng_seed=42)

    with torch.no_grad():
        s0 = model.encoder(ids[:1], mask[:1], corrupt=False).squeeze(0)

    time_gaps_raw = np.array([1.5] * 5)

    def fn():
        planner.plan(s0, time_gaps_raw)

    return time_fn_gpu(fn, n_warmup, n_trials, device)


# GenWM benchmarks

def benchmark_genwm_single_step(
    genwm,
    input_texts: List[str],
    device: str,
    max_new_tokens: int,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time single-step text generation (BS=1)."""
    text = input_texts[0]
    use_cuda = device.startswith("cuda")

    for _ in range(n_warmup):
        genwm.generate([text], max_new_tokens=max_new_tokens, batch_size=1)
        if use_cuda:
            torch.cuda.synchronize()

    timings = []
    for _ in range(n_trials):
        if use_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            genwm.generate([text], max_new_tokens=max_new_tokens, batch_size=1)
            end_event.record()
            torch.cuda.synchronize()
            timings.append(start_event.elapsed_time(end_event))
        else:
            t0 = time.perf_counter_ns()
            genwm.generate([text], max_new_tokens=max_new_tokens, batch_size=1)
            timings.append((time.perf_counter_ns() - t0) / 1e6)

    arr = np.array(timings)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n_trials": n_trials,
    }


def benchmark_genwm_multistep(
    genwm,
    episode_data: List[dict],
    K: int,
    device: str,
    max_new_tokens: int,
    n_warmup: int,
    n_trials: int,
) -> Dict[str, float]:
    """Time K-step autoregressive rollout (BS=1)."""
    ep = episode_data[0]
    use_cuda = device.startswith("cuda")

    def fn():
        genwm.generate_multistep(
            ep["agents"], ep["users"], ep["actions"], ep["dts"],
            start_t=ep["start_t"], K=K, max_new_tokens=max_new_tokens,
        )

    for _ in range(n_warmup):
        fn()
        if use_cuda:
            torch.cuda.synchronize()

    timings = []
    for _ in range(n_trials):
        if use_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            fn()
            end_event.record()
            torch.cuda.synchronize()
            timings.append(start_event.elapsed_time(end_event))
        else:
            t0 = time.perf_counter_ns()
            fn()
            timings.append((time.perf_counter_ns() - t0) / 1e6)

    arr = np.array(timings)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n_trials": n_trials,
    }


def measure_gpu_memory(
    fn: Callable,
    device: str,
) -> Dict[str, float]:
    """Measure peak GPU memory during fn execution."""
    if not device.startswith("cuda"):
        return {}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    return {
        "peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "reserved_mb": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Efficiency timing benchmark")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--checkpoint", required=True, help="Social-JEPA checkpoint")
    parser.add_argument("--genwm-checkpoint", default="",
                        help="GenWM checkpoint directory (optional)")
    parser.add_argument("--genwm-model", default="openai-community/gpt2",
                        help="HuggingFace model name for GenWM (default: gpt2)")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--n-samples", type=int, default=100,
                        help="Number of test samples to load")
    parser.add_argument("--n-trials", type=int, default=100,
                        help="Number of timing trials per benchmark")
    parser.add_argument("--n-warmup", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="Max tokens for GenWM generation")
    parser.add_argument("--genwm-trials", type=int, default=20,
                        help="Number of timing trials per GenWM benchmark")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    dev = args.device

    results = {
        "metadata": {
            "device": dev,
            "K": args.K,
            "n_trials_jepa": args.n_trials,
            "n_trials_genwm": args.genwm_trials,
            "n_warmup": args.n_warmup,
            "n_samples": args.n_samples,
            "max_new_tokens": args.max_new_tokens,
        },
        "jepa": {},
        "genwm": {},
        "speedup": {},
        "memory": {},
    }

    if dev.startswith("cuda") and torch.cuda.is_available():
        results["metadata"]["gpu_name"] = torch.cuda.get_device_name(0)
        results["metadata"]["gpu_memory_gb"] = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        )

    model = load_jepa_model(Path(args.checkpoint), dev)
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    logger.info("Preparing test data...")
    inputs = prepare_test_inputs(data_dir, tokenizer, args.K, dev, args.n_samples)
    n_loaded = inputs["input_ids"].shape[0]
    logger.info(f"Loaded {n_loaded} test samples")

    logger.info("\n--- JEPA Encoder (BS=1) ---")
    results["jepa"]["encoder_bs1"] = benchmark_jepa_encoder(
        model, inputs, dev, batch_size=1,
        n_warmup=args.n_warmup, n_trials=args.n_trials,
    )
    logger.info(f"  Encoder BS=1: {results['jepa']['encoder_bs1']['median_ms']:.3f} ms")

    if n_loaded >= 32:
        logger.info("\n--- JEPA Encoder (BS=32) ---")
        results["jepa"]["encoder_bs32"] = benchmark_jepa_encoder(
            model, inputs, dev, batch_size=32,
            n_warmup=args.n_warmup, n_trials=args.n_trials,
        )
        logger.info(f"  Encoder BS=32: {results['jepa']['encoder_bs32']['median_ms']:.3f} ms")

    logger.info(f"\n--- JEPA Rollout K={args.K} (BS=1) ---")
    results["jepa"]["rollout_bs1"] = benchmark_jepa_rollout(
        model, inputs, dev, batch_size=1, K=args.K,
        n_warmup=args.n_warmup, n_trials=args.n_trials,
    )
    logger.info(f"  Rollout BS=1: {results['jepa']['rollout_bs1']['median_ms']:.3f} ms")

    if n_loaded >= 32:
        logger.info(f"\n--- JEPA Rollout K={args.K} (BS=32) ---")
        results["jepa"]["rollout_bs32"] = benchmark_jepa_rollout(
            model, inputs, dev, batch_size=32, K=args.K,
            n_warmup=args.n_warmup, n_trials=args.n_trials,
        )
        logger.info(f"  Rollout BS=32: {results['jepa']['rollout_bs32']['median_ms']:.3f} ms")

    logger.info(f"\n--- JEPA Full Pipeline K={args.K} (BS=1) ---")
    results["jepa"]["full_bs1"] = benchmark_jepa_full(
        model, inputs, dev, batch_size=1, K=args.K,
        n_warmup=args.n_warmup, n_trials=args.n_trials,
    )
    logger.info(f"  Full BS=1: {results['jepa']['full_bs1']['median_ms']:.3f} ms")

    logger.info("\n--- JEPA CEM Planning (1 step) ---")
    results["jepa"]["cem_step"] = benchmark_cem_planning(
        model, inputs, dev,
        n_warmup=min(3, args.n_warmup), n_trials=min(20, args.n_trials),
    )
    results["jepa"]["cem_budget"] = 256 * 5
    logger.info(f"  CEM step: {results['jepa']['cem_step']['median_ms']:.1f} ms "
                f"(budget={results['jepa']['cem_budget']})")

    if dev.startswith("cuda"):
        @torch.no_grad()
        def jepa_mem_fn():
            model(inputs["input_ids"][:1], inputs["attention_mask"][:1],
                  inputs["actions"][:1, :args.K], inputs["time_gaps"][:1, :args.K])

        results["memory"]["jepa"] = measure_gpu_memory(jepa_mem_fn, dev)
        logger.info(f"  JEPA peak memory: {results['memory']['jepa']['peak_mb']:.0f} MB")

    if args.genwm_checkpoint:
        from social_jepa.baselines import GenWMBaseline

        genwm_name = args.genwm_model
        genwm_short = genwm_name.split("/")[-1]
        logger.info(f"\nLoading GenWM model ({genwm_short})...")
        genwm = GenWMBaseline(model_name=genwm_name)
        genwm.load_checkpoint(args.genwm_checkpoint)
        # GenWM picks its own device; move it to --device
        if genwm._device != dev:
            genwm._device = dev
            genwm._model.to(dev)
            logger.info(f"  Moved GenWM to {dev}")
        logger.info("GenWM loaded")

        logger.info("\nPreparing GenWM inputs...")
        genwm_data = prepare_genwm_inputs(data_dir, n_samples=min(20, args.n_samples))
        logger.info(f"Prepared {len(genwm_data['input_texts'])} GenWM inputs")

        logger.info("\n--- GenWM Single Step (BS=1) ---")
        results["genwm"]["single_step_bs1"] = benchmark_genwm_single_step(
            genwm, genwm_data["input_texts"], dev, args.max_new_tokens,
            n_warmup=min(3, args.n_warmup), n_trials=args.genwm_trials,
        )
        logger.info(f"  GenWM single: {results['genwm']['single_step_bs1']['median_ms']:.1f} ms")

        logger.info(f"\n--- GenWM Multistep K={args.K} (BS=1) ---")
        results["genwm"]["multistep_bs1"] = benchmark_genwm_multistep(
            genwm, genwm_data["episode_data"], args.K, dev, args.max_new_tokens,
            n_warmup=min(2, args.n_warmup), n_trials=args.genwm_trials,
        )
        logger.info(f"  GenWM K={args.K}: {results['genwm']['multistep_bs1']['median_ms']:.1f} ms")

        # Theoretical CEM cost at BS=1: each of (pop * iter) candidates needs
        # a K-step autoregressive rollout (K = --K; the CEM horizon is 5, the
        # --K default), each step costing single_step_ms.
        genwm_per_step = results["genwm"]["single_step_bs1"]["median_ms"]
        cem_candidates = 256 * 5  # population * iterations
        cem_horizon = args.K
        results["genwm"]["model_name"] = genwm_name
        results["genwm"]["theoretical_cem_ms"] = (
            genwm_per_step * cem_candidates * cem_horizon
        )
        logger.info(f"  GenWM theoretical CEM: {results['genwm']['theoretical_cem_ms']:.0f} ms "
                    f"({cem_candidates} candidates x {cem_horizon} steps x {genwm_per_step:.0f} ms)")

        if dev.startswith("cuda"):
            def genwm_mem_fn():
                genwm.generate(
                    genwm_data["input_texts"][:1],
                    max_new_tokens=args.max_new_tokens, batch_size=1,
                )
            results["memory"]["genwm"] = measure_gpu_memory(genwm_mem_fn, dev)
            logger.info(f"  GenWM peak memory: {results['memory']['genwm']['peak_mb']:.0f} MB")
    else:
        logger.info("\nSkipping GenWM benchmarks (no --genwm-checkpoint)")

    jepa_rollout = results["jepa"]["rollout_bs1"]["median_ms"]
    jepa_full = results["jepa"]["full_bs1"]["median_ms"]

    if "single_step_bs1" in results["genwm"]:
        genwm_single = results["genwm"]["single_step_bs1"]["median_ms"]
        genwm_multi = results["genwm"]["multistep_bs1"]["median_ms"]

        # K-step rollout: JEPA vs GenWM
        results["speedup"]["K_step_rollout"] = genwm_multi / max(jepa_rollout, 1e-6)
        # JEPA full pipeline (encoder + rollout) vs GenWM multistep
        results["speedup"]["full_pipeline"] = genwm_multi / max(jepa_full, 1e-6)
        # Single-step: JEPA 1 predictor step vs GenWM 1 generation step
        results["speedup"]["single_step"] = genwm_single / max(jepa_rollout / args.K, 1e-6)
        # CEM planning: timed JEPA CEM vs extrapolated GenWM CEM
        jepa_cem = results["jepa"]["cem_step"]["median_ms"]
        genwm_cem = results["genwm"]["theoretical_cem_ms"]
        results["speedup"]["cem_planning"] = genwm_cem / max(jepa_cem, 1e-6)

    jepa_encoder_params = sum(p.numel() for p in model.encoder.parameters())
    jepa_predictor_params = sum(p.numel() for p in model.predictor.parameters())
    results["jepa"]["params"] = {
        "encoder": jepa_encoder_params,
        "predictor": jepa_predictor_params,
        "total": jepa_encoder_params + jepa_predictor_params,
    }

    tag = f"_{args.run_tag}" if args.run_tag else ""
    out_path = data_dir / f"efficiency_results{tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved results to {out_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_dir = data_dir / "runs" / f"{ts}_efficiency{tag}"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_path = ts_dir / f"efficiency_results{tag}.json"
    with open(ts_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Timestamped copy: {ts_path}")

    print("\n" + "=" * 70)
    print("  EFFICIENCY BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"  Device: {dev}")
    if "gpu_name" in results["metadata"]:
        print(f"  GPU: {results['metadata']['gpu_name']}")
    print(f"  K={args.K}, n_trials_jepa={args.n_trials}, n_trials_genwm={args.genwm_trials}")
    print()

    print("  Social-JEPA (BS=1):")
    print(f"    Encoder:         {results['jepa']['encoder_bs1']['median_ms']:>8.3f} ms")
    print(f"    Rollout (K={args.K}):   {results['jepa']['rollout_bs1']['median_ms']:>8.3f} ms")
    print(f"    Full pipeline:   {results['jepa']['full_bs1']['median_ms']:>8.3f} ms")
    print(f"    CEM (1 step):    {results['jepa']['cem_step']['median_ms']:>8.1f} ms "
          f"(budget={results['jepa']['cem_budget']})")

    if "single_step_bs1" in results["genwm"]:
        genwm_label = results["genwm"].get("model_name", "gpt2").split("/")[-1]
        print()
        print(f"  GenWM {genwm_label} (BS=1):")
        print(f"    Single step:     {results['genwm']['single_step_bs1']['median_ms']:>8.1f} ms")
        print(f"    Multistep (K={args.K}): {results['genwm']['multistep_bs1']['median_ms']:>8.1f} ms")
        print(f"    CEM (theoret.):  {results['genwm']['theoretical_cem_ms']:>8.0f} ms")

        print()
        print("  Speedup ratios:")
        for key, val in results["speedup"].items():
            print(f"    {key:>30s}: {val:>10.0f}x")

    if results["memory"]:
        print()
        print("  GPU Memory:")
        for name, mem in results["memory"].items():
            print(f"    {name:>10s}: {mem['peak_mb']:.0f} MB peak")

    print()
    print(f"  JEPA params: encoder={jepa_encoder_params:,}, predictor={jepa_predictor_params:,}")
    print("=" * 70)


if __name__ == "__main__":
    main()
