#!/usr/bin/env python
"""End-to-end LID-Bench dataset generation.

Usage:
    python generate.py --mode small --output data/lid_small_mock --backend mock
    python generate.py --mode small --output data/lid_small --backend openai --workers 16 --episodes 75
    python generate.py --mode full  --output data/lid_bench_full --backend openai --workers 16

Supports checkpoint/resume: if generation is interrupted, re-run the same
command and it will skip episodes already saved in the checkpoint file.

After generation, run baselines:
    python scripts/run_baselines.py --data-dir data/lid_small --K 5

Generate inspection file:
    python scripts/make_sample_tex.py --input data/lid_small/lid1k_observed.parquet --output sample.tex
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

from social_jepa.utils import (
    Domain,
    LIDConfig,
    load_config,
    make_rng,
)
from social_jepa.dynamics import Trajectory
from social_jepa.policy import CoverageTracker, generate_episode_with_policy
from social_jepa.ood import (
    apply_shift_noise,
    apply_shift_rare,
    apply_shift_threshold,
    generate_episode_shift_delay,
    generate_episode_shift_family,
)
from social_jepa.rendering import (
    LLMBackend,
    MockLLMBackend,
    OpenAIBackend,
    PromptData,
    render_episode,
)
from social_jepa.data import (
    RenderedEpisode,
    make_split_manifest,
    save_counterfactual_eval,
    save_manifest,
    save_oracle_eval,
    save_parquet,
    sha256_file,
)
from social_jepa.quality_gates import run_all_gates

logger = logging.getLogger("social_jepa.generate")


def generate_id_episodes(
    cfg: LIDConfig,
    n_episodes: int,
    seed_offset: int = 0,
) -> List[Trajectory]:
    """Generate ID episodes with the mixture behavior policy."""
    coverage = CoverageTracker()
    trajectories = []
    eps_per_domain = n_episodes // len(Domain)

    for d in Domain:
        for i in range(eps_per_domain):
            seed = seed_offset + d * eps_per_domain + i
            traj = generate_episode_with_policy(d, seed, cfg, coverage)
            trajectories.append(traj)

    return trajectories


def generate_ood_episode(
    mechanism: str,
    domain: Domain,
    seed: int,
    cfg: LIDConfig,
) -> Trajectory:
    """Generate a single OOD episode for the given mechanism.

    Threshold, Noise and Rare episodes draw actions from the behavior
    policy π_b. Delay and Family episodes draw actions uniformly at random:
    their generators in social_jepa/ood.py do so when no action_sequence
    is passed, and none is passed here.
    """
    if mechanism == "threshold":
        ood_cfg = apply_shift_threshold(cfg, b_bf=2.0 if seed % 2 == 0 else 2.5)
        return generate_episode_with_policy(domain, seed, ood_cfg)
    elif mechanism == "delay":
        rho = 0.4 if seed % 2 == 0 else 0.6
        return generate_episode_shift_delay(domain, seed, cfg, rho_delay=rho)
    elif mechanism == "noise":
        return generate_episode_with_policy(domain, seed, cfg)
    elif mechanism == "rare":
        ood_cfg = apply_shift_rare(cfg)
        return generate_episode_with_policy(domain, seed, ood_cfg)
    elif mechanism == "family":
        return generate_episode_shift_family(domain, seed, cfg)
    else:
        raise ValueError(f"Unknown OOD mechanism: {mechanism}")


def render_and_package(
    traj: Trajectory,
    episode_id: str,
    split_id: str,
    is_train: bool,
    prompt_data: PromptData,
    backend: LLMBackend,
    cfg: LIDConfig,
    pair_id: Optional[int] = None,
    ood_mechanism: Optional[str] = None,
) -> RenderedEpisode:
    """Render a trajectory and package into a RenderedEpisode."""
    rendered = render_episode(
        Z=traj.Z,
        actions=traj.actions,
        domain=traj.episode_config.domain,
        episode_seed=traj.episode_config.seed,
        is_train=is_train,
        prompt_data=prompt_data,
        backend=backend,
        num_turns=cfg.num_turns,
    )
    user_responses = [r.user_response for r in rendered]

    if ood_mechanism == "noise":
        noise_rng = make_rng(traj.episode_config.seed + 888_888)
        user_responses = [
            apply_shift_noise(text, noise_rng) for text in user_responses
        ]

    return RenderedEpisode(
        episode_id=episode_id,
        domain=traj.episode_config.domain,
        seed=traj.episode_config.seed,
        split_id=split_id,
        trajectory=traj,
        user_responses=user_responses,
        agent_utterances=[r.agent_utterance for r in rendered],
        template_family=rendered[0].template_family,
        pair_id=pair_id,
        ood_mechanism=ood_mechanism,
    )


def _checkpoint_path(output_dir: Path) -> Path:
    return output_dir / ".checkpoint.jsonl"


def _save_checkpoint_entry(ckpt_path: Path, episode_id: str, episode: RenderedEpisode) -> None:
    """Append one rendered episode to the checkpoint file (JSON-lines)."""
    entry = {
        "episode_id": episode_id,
        "seed": episode.seed,
        "domain": episode.domain.name,
        "split_id": episode.split_id,
        "template_family": episode.template_family,
        "pair_id": episode.pair_id,
        "ood_mechanism": episode.ood_mechanism,
        "user_responses": episode.user_responses,
        "agent_utterances": episode.agent_utterances,
    }
    with open(ckpt_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _load_checkpoint(ckpt_path: Path) -> dict[str, dict]:
    """Load checkpoint file and return a dict keyed by episode_id."""
    if not ckpt_path.exists():
        return {}
    entries = {}
    with open(ckpt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entries[entry["episode_id"]] = entry
    return entries


def _restore_episode_from_checkpoint(
    entry: dict,
    traj: Trajectory,
    episode_id: str,
    split_id: str,
    ood_mechanism: Optional[str] = None,
    pair_id: Optional[int] = None,
) -> RenderedEpisode:
    """Reconstruct a RenderedEpisode from checkpoint data + trajectory."""
    return RenderedEpisode(
        episode_id=episode_id,
        domain=traj.episode_config.domain,
        seed=traj.episode_config.seed,
        split_id=split_id,
        trajectory=traj,
        user_responses=entry["user_responses"],
        agent_utterances=entry["agent_utterances"],
        template_family=entry["template_family"],
        pair_id=pair_id,
        ood_mechanism=ood_mechanism,
    )


def _render_job(args: Tuple) -> RenderedEpisode:
    """Unpack arguments and call render_and_package (for ThreadPoolExecutor)."""
    traj, episode_id, split_id, is_train, prompt_data, backend, cfg, pair_id, ood_mechanism = args
    return render_and_package(
        traj, episode_id, split_id, is_train,
        prompt_data, backend, cfg, pair_id, ood_mechanism,
    )


def render_episodes_parallel(
    jobs: List[Tuple],
    max_workers: int = 1,
    output_dir: Optional[Path] = None,
) -> List[RenderedEpisode]:
    """Render episodes with optional parallelism and checkpoint/resume.

    Each job is a tuple of arguments for render_and_package.
    When max_workers=1, rendering is sequential (no thread overhead).
    If output_dir is provided, completed episodes are checkpointed to disk
    and previously completed episodes are restored on resume.
    """
    import threading

    total = len(jobs)
    results: List[Optional[RenderedEpisode]] = [None] * total

    ckpt_path = _checkpoint_path(output_dir) if output_dir else None
    cached = _load_checkpoint(ckpt_path) if ckpt_path else {}
    ckpt_lock = threading.Lock()

    if cached:
        logger.info(f"  Checkpoint found: {len(cached)} episodes already rendered")

    pending_indices = []
    restored = 0
    for i, job in enumerate(jobs):
        traj, episode_id, split_id, is_train, prompt_data, backend, cfg, pair_id, ood_mechanism = job
        if episode_id in cached:
            results[i] = _restore_episode_from_checkpoint(
                cached[episode_id], traj, episode_id, split_id,
                ood_mechanism, pair_id,
            )
            restored += 1
        else:
            pending_indices.append(i)

    if restored:
        logger.info(f"  Restored {restored}/{total} from checkpoint, {len(pending_indices)} remaining")

    if not pending_indices:
        return results

    def _render_and_checkpoint(idx: int) -> None:
        ep = _render_job(jobs[idx])
        results[idx] = ep
        if ckpt_path:
            episode_id = jobs[idx][1]
            with ckpt_lock:
                _save_checkpoint_entry(ckpt_path, episode_id, ep)

    if max_workers <= 1:
        for count, i in enumerate(pending_indices, 1):
            _render_and_checkpoint(i)
            if count % 10 == 0 or count == len(pending_indices):
                logger.info(f"  Rendered {restored + count}/{total} episodes")
        return results

    logger.info(f"  Rendering {len(pending_indices)} episodes with {max_workers} workers...")
    done_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(_render_and_checkpoint, idx): idx
            for idx in pending_indices
        }
        for future in as_completed(future_to_idx):
            future.result()
            done_count += 1
            if done_count % 25 == 0 or done_count == len(pending_indices):
                logger.info(f"  Rendered {restored + done_count}/{total} episodes")

    return results


def _save_and_gate(
    all_episodes: List[RenderedEpisode],
    cfg: LIDConfig,
    output_dir: Path,
    mc_samples: int = 100,
) -> None:
    """Save Parquet files, manifest, checksums, and run quality gates."""
    output_dir.mkdir(parents=True, exist_ok=True)

    save_parquet(all_episodes, output_dir / "lid1k_observed.parquet")
    save_oracle_eval(all_episodes, output_dir / "lid1k_oracle_eval.parquet")

    logger.info(f"Computing counterfactual oracle (M={mc_samples})...")
    save_counterfactual_eval(
        all_episodes, cfg,
        output_dir / "lid1k_counterfactual_eval.parquet",
        M=mc_samples,
    )

    manifest = make_split_manifest(all_episodes, cfg)
    save_manifest(manifest, output_dir / "split_manifest.json")

    checksums = []
    for fname in [
        "lid1k_observed.parquet",
        "lid1k_oracle_eval.parquet",
        "lid1k_counterfactual_eval.parquet",
    ]:
        fpath = output_dir / fname
        if fpath.exists():
            checksums.append(f"{fname}  {sha256_file(fpath)}")
    (output_dir / "checksums.txt").write_text("\n".join(checksums) + "\n")

    logger.info("Running quality gates...")
    report = run_all_gates(
        all_episodes, cfg,
        n_min_coverage=1,
    )
    report.save(output_dir / "qa_report.json")
    logger.info(f"Quality gates: {'ALL PASSED' if report.all_passed else 'SOME FAILED'}")
    for g in report.gates:
        status = "PASS" if g.passed else "FAIL"
        logger.info(f"  {g.name}: {status} (measured={g.measured:.4f}, threshold={g.threshold})")


def _build_jobs(
    trajs: List[Trajectory],
    n_train: int,
    n_val: int,
    prompt_data: PromptData,
    backend: LLMBackend,
    cfg: LIDConfig,
    ood_jobs: Optional[List[Tuple]] = None,
) -> List[Tuple]:
    """Build rendering job tuples for ID + OOD episodes."""
    jobs = []
    for i, traj in enumerate(trajs):
        if i < n_train:
            split, is_train = "id_train", True
        elif i < n_train + n_val:
            split, is_train = "id_val", False
        else:
            split, is_train = "id_test", False
        jobs.append((traj, f"id_{i:04d}", split, is_train, prompt_data, backend, cfg, None, None))

    if ood_jobs:
        jobs.extend(ood_jobs)
    return jobs


def run_small(
    cfg: LIDConfig,
    gen_cfg: dict,
    output_dir: Path,
    backend: LLMBackend,
    max_workers: int = 1,
) -> None:
    """Generate a small dataset for testing the pipeline."""
    prompt_data = PromptData.load()
    small_cfg = gen_cfg["small"]
    n_id = small_cfg["id_episodes"]
    n_ood_per = small_cfg["ood_episodes_per_mechanism"]
    mechanisms = gen_cfg["ood_mechanisms"]

    total = n_id + n_ood_per * len(mechanisms)
    logger.info(f"Generating small dataset: {n_id} ID + {n_ood_per * len(mechanisms)} OOD = {total} episodes")
    t0 = time.time()

    trajs = generate_id_episodes(cfg, n_id, seed_offset=0)
    n_train = int(n_id * 0.55)
    n_val = int(n_id * 0.15)

    ood_jobs: List[Tuple] = []
    for mech in mechanisms:
        for j in range(n_ood_per):
            seed = 50000 + mechanisms.index(mech) * 1000 + j
            domain = Domain(j % len(Domain))
            traj = generate_ood_episode(mech, domain, seed, cfg)
            ood_jobs.append((
                traj, f"ood_{mech}_{j:04d}", f"ood_{mech}", False,
                prompt_data, backend, cfg, j, mech,
            ))

    jobs = _build_jobs(trajs, n_train, n_val, prompt_data, backend, cfg, ood_jobs)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_episodes = render_episodes_parallel(jobs, max_workers=max_workers, output_dir=output_dir)

    elapsed = time.time() - t0
    logger.info(f"Generation complete: {len(all_episodes)} episodes in {elapsed:.1f}s")

    _save_and_gate(all_episodes, cfg, output_dir, mc_samples=100)


def run_full(
    cfg: LIDConfig,
    gen_cfg: dict,
    output_dir: Path,
    backend: LLMBackend,
    max_workers: int = 1,
) -> None:
    """Generate the full 2,800-episode base dataset (1,000 ID + 1,800 OOD).

    LID-Bench v1.0 is built in three steps: this function, then
    scripts/generate_balanced_eval.py (domain-balanced id_val and id_test),
    then five scripts/extend_id_train.py batches (id_train). The last batch
    writes v1.0: OOD episodes from this run's checkpoint, id_val and id_test
    from the balanced-eval checkpoint, id_train from the five batches. The
    full command sequence is in the docstring of scripts/extend_id_train.py.
    """
    prompt_data = PromptData.load()
    full_cfg = gen_cfg["full"]
    mechanisms = gen_cfg["ood_mechanisms"]

    n_train = full_cfg["id_train"]
    n_val = full_cfg["id_val"]
    n_test = full_cfg["id_test"]
    n_id = n_train + n_val + n_test
    n_paired = full_cfg["ood_paired_seeds"]
    n_audit_per = full_cfg["ood_audit_per_mechanism"]

    total = n_id + n_paired * len(mechanisms) + n_audit_per * len(mechanisms)
    logger.info(f"Generating full dataset: {total} episodes")
    t0 = time.time()

    trajs = generate_id_episodes(cfg, n_id, seed_offset=0)

    ood_jobs: List[Tuple] = []

    for pair_idx in range(n_paired):
        seed = 100000 + pair_idx
        domain = Domain(pair_idx % len(Domain))
        for mech in mechanisms:
            traj = generate_ood_episode(mech, domain, seed, cfg)
            ood_jobs.append((
                traj, f"ood_paired_{mech}_{pair_idx:04d}",
                f"ood_paired_{mech}", False,
                prompt_data, backend, cfg, pair_idx, mech,
            ))

    for mech in mechanisms:
        for j in range(n_audit_per):
            seed = 200000 + mechanisms.index(mech) * 1000 + j
            domain = Domain(j % len(Domain))
            traj = generate_ood_episode(mech, domain, seed, cfg)
            ood_jobs.append((
                traj, f"ood_audit_{mech}_{j:04d}",
                f"ood_audit_{mech}", False,
                prompt_data, backend, cfg, None, mech,
            ))

    jobs = _build_jobs(trajs, n_train, n_val, prompt_data, backend, cfg, ood_jobs)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_episodes = render_episodes_parallel(jobs, max_workers=max_workers, output_dir=output_dir)

    elapsed = time.time() - t0
    logger.info(f"Generation complete: {len(all_episodes)} episodes in {elapsed:.1f}s")

    _save_and_gate(all_episodes, cfg, output_dir, mc_samples=1000)


def main():
    parser = argparse.ArgumentParser(description="LID-Bench dataset generation")
    parser.add_argument(
        "--mode", choices=["small", "full"], default="small",
    )
    parser.add_argument("--config", default="configs/defaults.yaml")
    parser.add_argument("--gen-config", default="configs/generation_config.yaml")
    parser.add_argument("--output", default="data/lid_small")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default=None, help="Override LLM model name")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel rendering threads (episodes are independent).",
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Override the ID episode count in small mode (e.g. --episodes 75).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    with open(args.gen_config) as f:
        gen_cfg = yaml.safe_load(f)

    if args.backend == "mock":
        backend: LLMBackend = MockLLMBackend()
    else:
        model = args.model or gen_cfg["rendering"]["model"]
        backend = OpenAIBackend(
            model=model,
            temperature=gen_cfg["rendering"]["temperature"],
            max_tokens=gen_cfg["rendering"]["max_tokens"],
        )

    output_dir = Path(args.output)

    if args.mode == "small":
        if args.episodes is not None:
            gen_cfg["small"]["id_episodes"] = args.episodes
        run_small(cfg, gen_cfg, output_dir, backend, max_workers=args.workers)
    else:
        run_full(cfg, gen_cfg, output_dir, backend, max_workers=args.workers)


if __name__ == "__main__":
    main()
