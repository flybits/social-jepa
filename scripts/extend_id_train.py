#!/usr/bin/env python
r"""Extend the ID training set of an existing LID-Bench dataset.

Generates additional ID training episodes with non-colliding seeds,
renders them with the same LLM backend, and rebuilds the Parquet files
and split manifest to include the new episodes.

Supports checkpoint/resume and multiple extension batches.  Each batch
uses a unique --seed-offset and --id-prefix so they don't collide.

LID-Bench v1.0 build commands (run in order):
    python generate.py --mode full --output data/lid_bench_full \
        --backend openai --workers 16
    python scripts/generate_balanced_eval.py \
        --data-dir data/lid_bench_full --backend openai --workers 16
    python scripts/extend_id_train.py \
        --data-dir data/lid_bench_full --n-extend 250 \
        --seed-offset 500000 --id-prefix id_ext \
        --backend openai --workers 16
    python scripts/extend_id_train.py \
        --data-dir data/lid_bench_full --n-extend 500 \
        --seed-offset 600000 --id-prefix id_ext2 \
        --backend openai --workers 16
    python scripts/extend_id_train.py \
        --data-dir data/lid_bench_full --n-extend 700 \
        --seed-offset 1100000 --id-prefix id_ext3 \
        --backend openai --workers 16
    python scripts/extend_id_train.py \
        --data-dir data/lid_bench_full --n-extend 500 \
        --seed-offset 2000000 --id-prefix id_ext_bal \
        --backend openai --workers 16
    python scripts/extend_id_train.py \
        --data-dir data/lid_bench_full --n-extend 550 \
        --seed-offset 3000000 --id-prefix id_ext5 \
        --use-balanced-eval --discard-originals \
        --backend openai --workers 16

Each extend_id_train.py run rebuilds the dataset from every checkpoint in
--data-dir, so the last run writes the full dataset: id_train is the five
batches (2,500 episodes, 500 per domain), id_val and id_test are the
balanced eval episodes (150 and 300), and the OOD episodes come from the
generate.py checkpoint.

A rebuild differs from the released LID-Bench v1.0 files, because the
dialogue text is sampled again from gpt-4o.

The training and evaluation scripts default to data/lid1k_v1. To use a
rebuilt copy, pass --data-dir data/lid_bench_full.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("extend_id_train")


def generate_ood_episode(
    mechanism: str, domain: Domain, seed: int, cfg: LIDConfig,
) -> Trajectory:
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
        user_responses = [apply_shift_noise(text, noise_rng) for text in user_responses]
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


def _save_ckpt_entry(path: Path, episode_id: str, ep: RenderedEpisode) -> None:
    entry = {
        "episode_id": episode_id,
        "seed": ep.seed,
        "domain": ep.domain.name,
        "split_id": ep.split_id,
        "template_family": ep.template_family,
        "pair_id": ep.pair_id,
        "ood_mechanism": ep.ood_mechanism,
        "user_responses": ep.user_responses,
        "agent_utterances": ep.agent_utterances,
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _load_ckpt(path: Path) -> dict:
    if not path.exists():
        return {}
    entries = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entries[entry["episode_id"]] = entry
    return entries


def generate_id_episodes_indexed(
    cfg: LIDConfig, n_episodes: int, seed_offset: int = 0,
) -> list[Trajectory]:
    """Draw one batch of ID trajectories. The batch shares a coverage tracker,
    which shapes the exploration policy's action probabilities, so a trajectory
    depends on the episodes drawn before it in the batch as well as on its seed."""
    coverage = CoverageTracker()
    trajectories = []
    eps_per_domain = n_episodes // len(Domain)
    for d in Domain:
        for i in range(eps_per_domain):
            seed = seed_offset + d * eps_per_domain + i
            traj = generate_episode_with_policy(d, seed, cfg, coverage)
            trajectories.append(traj)
    return trajectories


def main():
    parser = argparse.ArgumentParser(description="Extend LID-Bench ID training set")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--n-extend", type=int, default=250)
    parser.add_argument("--seed-offset", type=int, default=500_000,
                        help="Seed offset for new episodes (must not collide with previous batches)")
    parser.add_argument("--id-prefix", default="id_ext",
                        help="Episode ID prefix (e.g. id_ext, id_ext2)")
    parser.add_argument("--config", default="configs/defaults.yaml")
    parser.add_argument("--gen-config", default="configs/generation_config.yaml")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--use-balanced-eval", action="store_true",
                        help="Use .checkpoint_eval_balanced.jsonl for val/test instead "
                             "of the domain-imbalanced original eval episodes (550-999)")
    parser.add_argument("--discard-originals", action="store_true",
                        help="Discard the original 550 ID train episodes (domain-imbalanced) "
                             "and use only extension episodes for id_train. "
                             "Requires --use-balanced-eval.")
    args = parser.parse_args()

    if args.discard_originals and not args.use_balanced_eval:
        parser.error("--discard-originals requires --use-balanced-eval")

    data_dir = Path(args.data_dir)
    if not (data_dir / "lid1k_observed.parquet").exists():
        logger.error(f"No existing dataset at {data_dir}")
        sys.exit(1)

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

    prompt_data = PromptData.load()
    mechanisms = gen_cfg["ood_mechanisms"]
    full_cfg = gen_cfg["full"]
    n_extend = args.n_extend
    id_prefix = args.id_prefix
    seed_offset = args.seed_offset

    ckpt_filename = f".checkpoint_{id_prefix}.jsonl"
    ext_ckpt_path = data_dir / ckpt_filename

    logger.info(f"Extending {data_dir} with {n_extend} new ID training episodes")
    logger.info(f"  Seed offset: {seed_offset}, ID prefix: {id_prefix}")
    logger.info(f"  Checkpoint: {ckpt_filename}")

    # Trajectories are redrawn, one whole batch at a time; no LLM calls are needed
    # here, because the rendered text comes from the checkpoints loaded below.
    logger.info("Regenerating original ID trajectories...")
    n_orig_train = full_cfg["id_train"]
    n_orig_val = full_cfg["id_val"]
    n_orig_test = full_cfg["id_test"]
    n_orig_id = n_orig_train + n_orig_val + n_orig_test

    orig_trajs = generate_id_episodes_indexed(cfg, n_orig_id, seed_offset=0)
    logger.info(f"  {len(orig_trajs)} original ID trajectories regenerated")

    logger.info(f"Generating {n_extend} new ID trajectories (seed_offset={seed_offset})...")
    ext_trajs = generate_id_episodes_indexed(cfg, n_extend, seed_offset=seed_offset)
    logger.info(f"  {len(ext_trajs)} extension trajectories generated")

    orig_ckpt_path = data_dir / ".checkpoint.jsonl"
    orig_cache = _load_ckpt(orig_ckpt_path) if orig_ckpt_path.exists() else {}
    logger.info(f"  Original checkpoint: {len(orig_cache)} episodes")

    # Every .checkpoint_<prefix>.jsonl is an extension batch, except the balanced
    # eval checkpoint (read below when --use-balanced-eval is set).
    all_ext_caches = {}
    for ext_file in sorted(data_dir.glob(".checkpoint_*.jsonl")):
        if ext_file.name == ".checkpoint_eval_balanced.jsonl":
            continue
        cache = _load_ckpt(ext_file)
        all_ext_caches[ext_file.name] = cache
        logger.info(f"  Extension checkpoint {ext_file.name}: {len(cache)} episodes")

    # Non-empty when resuming a partial run of this batch.
    this_cache = _load_ckpt(ext_ckpt_path)
    logger.info(f"  This batch checkpoint ({ckpt_filename}): {len(this_cache)} episodes")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    ckpt_lock = threading.Lock()

    new_episodes: list[RenderedEpisode] = []
    pending_jobs = []

    for i, traj in enumerate(ext_trajs):
        ep_id = f"{id_prefix}_{i:04d}"
        if ep_id in this_cache:
            ep = RenderedEpisode(
                episode_id=ep_id,
                domain=traj.episode_config.domain,
                seed=traj.episode_config.seed,
                split_id="id_train",
                trajectory=traj,
                user_responses=this_cache[ep_id]["user_responses"],
                agent_utterances=this_cache[ep_id]["agent_utterances"],
                template_family=this_cache[ep_id]["template_family"],
            )
            new_episodes.append(ep)
        else:
            pending_jobs.append((i, traj, ep_id))

    logger.info(f"  {len(new_episodes)} already rendered, {len(pending_jobs)} to render")

    if pending_jobs:
        t0 = time.time()

        def _do_render(idx, traj, ep_id):
            ep = render_and_package(
                traj, ep_id, "id_train", True,
                prompt_data, backend, cfg,
            )
            with ckpt_lock:
                _save_ckpt_entry(ext_ckpt_path, ep_id, ep)
            return ep

        if args.workers <= 1:
            for count, (idx, traj, ep_id) in enumerate(pending_jobs, 1):
                ep = _do_render(idx, traj, ep_id)
                new_episodes.append(ep)
                if count % 10 == 0 or count == len(pending_jobs):
                    logger.info(f"  Rendered {count}/{len(pending_jobs)} new episodes")
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(_do_render, idx, traj, ep_id): ep_id
                    for idx, traj, ep_id in pending_jobs
                }
                done = 0
                for future in as_completed(futures):
                    new_episodes.append(future.result())
                    done += 1
                    if done % 25 == 0 or done == len(pending_jobs):
                        logger.info(f"  Rendered {done}/{len(pending_jobs)} new episodes")

        elapsed = time.time() - t0
        logger.info(f"  Batch rendering complete in {elapsed:.1f}s")

    logger.info("Reconstructing full dataset from all checkpoints...")
    all_episodes: list[RenderedEpisode] = []

    if args.use_balanced_eval:
        # Original train episodes (0 to n_orig_train-1, families 1-10) unless
        # --discard-originals; val/test come from the balanced eval checkpoint.
        eval_ckpt_path = data_dir / ".checkpoint_eval_balanced.jsonl"
        if not eval_ckpt_path.exists():
            logger.error(
                "Balanced eval checkpoint not found. "
                "Run generate_balanced_eval.py first."
            )
            sys.exit(1)
        eval_cache = _load_ckpt(eval_ckpt_path)
        logger.info(f"  Balanced eval checkpoint: {len(eval_cache)} episodes")

        if args.discard_originals:
            logger.info("  --discard-originals: skipping original 550 train episodes")
        else:
            for i, traj in enumerate(orig_trajs):
                if i >= n_orig_train:
                    break
                ep_id = f"id_{i:04d}"
                if ep_id not in orig_cache:
                    logger.error(f"  Missing {ep_id} in original checkpoint!")
                    sys.exit(1)
                entry = orig_cache[ep_id]
                all_episodes.append(RenderedEpisode(
                    episode_id=ep_id,
                    domain=traj.episode_config.domain,
                    seed=traj.episode_config.seed,
                    split_id="id_train",
                    trajectory=traj,
                    user_responses=entry["user_responses"],
                    agent_utterances=entry["agent_utterances"],
                    template_family=entry["template_family"],
                ))
            logger.info(f"  {n_orig_train} original train episodes (families 1-10)")

        eval_added = 0
        for ep_id, entry in eval_cache.items():
            domain = Domain[entry["domain"]]
            seed = entry["seed"]
            traj = generate_episode_with_policy(domain, seed, cfg)
            all_episodes.append(RenderedEpisode(
                episode_id=ep_id,
                domain=domain,
                seed=seed,
                split_id=entry["split_id"],
                trajectory=traj,
                user_responses=entry["user_responses"],
                agent_utterances=entry["agent_utterances"],
                template_family=entry["template_family"],
            ))
            eval_added += 1
        logger.info(f"  {eval_added} balanced eval episodes (families 11-16)")
    else:
        # Global index split, as in generate.py.
        for i, traj in enumerate(orig_trajs):
            ep_id = f"id_{i:04d}"
            if i < n_orig_train:
                split_id = "id_train"
            elif i < n_orig_train + n_orig_val:
                split_id = "id_val"
            else:
                split_id = "id_test"

            if ep_id not in orig_cache:
                logger.error(f"  Missing {ep_id} in original checkpoint!")
                sys.exit(1)

            entry = orig_cache[ep_id]
            all_episodes.append(RenderedEpisode(
                episode_id=ep_id,
                domain=traj.episode_config.domain,
                seed=traj.episode_config.seed,
                split_id=split_id,
                trajectory=traj,
                user_responses=entry["user_responses"],
                agent_utterances=entry["agent_utterances"],
                template_family=entry["template_family"],
            ))

    # Extension episodes from earlier batches; this batch's are added below.
    prev_ext_count = 0
    for ckpt_name, cache in all_ext_caches.items():
        if ckpt_name == ckpt_filename or not cache:
            continue  # This batch handled separately below
        # Redraw the whole batch as it was first drawn (seed = offset + index), so
        # that the trajectories match the ones the text was rendered from.
        prefix = ckpt_name[len(".checkpoint_"):-len(".jsonl")]
        batch_offset = min(entry["seed"] for entry in cache.values())
        batch_trajs = generate_id_episodes_indexed(cfg, len(cache), seed_offset=batch_offset)
        if len(batch_trajs) != len(cache):
            logger.error(f"  {ckpt_name} is not a complete batch ({len(cache)} episodes)")
            sys.exit(1)
        for i, traj in enumerate(batch_trajs):
            ep_id = f"{prefix}_{i:04d}"
            entry = cache.get(ep_id)
            if entry is None or entry["seed"] != traj.episode_config.seed:
                logger.error(f"  {ckpt_name} does not match its batch at {ep_id}")
                sys.exit(1)

            all_episodes.append(RenderedEpisode(
                episode_id=ep_id,
                domain=traj.episode_config.domain,
                seed=traj.episode_config.seed,
                split_id="id_train",
                trajectory=traj,
                user_responses=entry["user_responses"],
                agent_utterances=entry["agent_utterances"],
                template_family=entry["template_family"],
            ))
            prev_ext_count += 1

    if prev_ext_count > 0:
        logger.info(f"  Restored {prev_ext_count} episodes from previous extension batches")

    all_episodes.extend(new_episodes)
    logger.info(f"  Added {len(new_episodes)} episodes from this batch ({id_prefix})")

    # OOD seeds and episode IDs must match generate.run_full: the text comes
    # from its checkpoint.
    n_paired = full_cfg["ood_paired_seeds"]
    n_audit_per = full_cfg["ood_audit_per_mechanism"]

    for pair_idx in range(n_paired):
        seed = 100000 + pair_idx
        domain = Domain(pair_idx % len(Domain))
        for mech in mechanisms:
            ep_id = f"ood_paired_{mech}_{pair_idx:04d}"
            traj = generate_ood_episode(mech, domain, seed, cfg)
            if ep_id not in orig_cache:
                logger.error(f"  Missing {ep_id} in original checkpoint!")
                sys.exit(1)
            entry = orig_cache[ep_id]
            user_responses = entry["user_responses"]
            # The Noise split applies apply_shift_noise twice: once in generate.py,
            # once here. Two passes at the defaults (15% dropout, up to 2 fillers)
            # give the released rates: about 28% dropout, 0-4 fillers per turn.
            if mech == "noise":
                noise_rng = make_rng(seed + 888_888)
                user_responses = [apply_shift_noise(t, noise_rng) for t in user_responses]
            all_episodes.append(RenderedEpisode(
                episode_id=ep_id,
                domain=traj.episode_config.domain,
                seed=traj.episode_config.seed,
                split_id=f"ood_paired_{mech}",
                trajectory=traj,
                user_responses=user_responses,
                agent_utterances=entry["agent_utterances"],
                template_family=entry["template_family"],
                pair_id=pair_idx,
                ood_mechanism=mech,
            ))

    for mech in mechanisms:
        for j in range(n_audit_per):
            seed = 200000 + mechanisms.index(mech) * 1000 + j
            domain = Domain(j % len(Domain))
            ep_id = f"ood_audit_{mech}_{j:04d}"
            traj = generate_ood_episode(mech, domain, seed, cfg)
            if ep_id not in orig_cache:
                logger.error(f"  Missing {ep_id} in original checkpoint!")
                sys.exit(1)
            entry = orig_cache[ep_id]
            user_responses = entry["user_responses"]
            # Second of the two Noise passes, as above.
            if mech == "noise":
                noise_rng = make_rng(seed + 888_888)
                user_responses = [apply_shift_noise(t, noise_rng) for t in user_responses]
            all_episodes.append(RenderedEpisode(
                episode_id=ep_id,
                domain=traj.episode_config.domain,
                seed=traj.episode_config.seed,
                split_id=f"ood_audit_{mech}",
                trajectory=traj,
                user_responses=user_responses,
                agent_utterances=entry["agent_utterances"],
                template_family=entry["template_family"],
                ood_mechanism=mech,
            ))

    id_train_count = sum(1 for ep in all_episodes if ep.split_id == "id_train")
    id_val_count = sum(1 for ep in all_episodes if ep.split_id == "id_val")
    id_test_count = sum(1 for ep in all_episodes if ep.split_id == "id_test")
    ood_count = sum(1 for ep in all_episodes if "ood" in ep.split_id)
    logger.info(f"Total episodes: {len(all_episodes)}")
    logger.info(f"  id_train={id_train_count}, id_val={id_val_count}, "
                f"id_test={id_test_count}, OOD={ood_count}")
    logger.info(f"  Training windows (K=5): ~{id_train_count * (cfg.num_turns - 5)}")

    logger.info("Saving extended dataset...")
    save_parquet(all_episodes, data_dir / "lid1k_observed.parquet")
    save_oracle_eval(all_episodes, data_dir / "lid1k_oracle_eval.parquet")

    logger.info("Computing counterfactual oracle (M=1000)...")
    save_counterfactual_eval(
        all_episodes, cfg,
        data_dir / "lid1k_counterfactual_eval.parquet",
        M=1000,
    )

    manifest = make_split_manifest(all_episodes, cfg)
    save_manifest(manifest, data_dir / "split_manifest.json")

    checksums = []
    for fname in ["lid1k_observed.parquet", "lid1k_oracle_eval.parquet",
                  "lid1k_counterfactual_eval.parquet"]:
        fpath = data_dir / fname
        if fpath.exists():
            checksums.append(f"{fname}  {sha256_file(fpath)}")
    (data_dir / "checksums.txt").write_text("\n".join(checksums) + "\n")

    logger.info("Running quality gates on extended dataset...")
    report = run_all_gates(all_episodes, cfg, n_min_coverage=1)
    report.save(data_dir / "qa_report.json")
    logger.info(f"Quality gates: {'ALL PASSED' if report.all_passed else 'SOME FAILED'}")
    for g in report.gates:
        status = "PASS" if g.passed else "FAIL"
        logger.info(f"  {g.name}: {status} (measured={g.measured:.4f}, threshold={g.threshold})")

    logger.info(f"\nFinal: id_train={id_train_count}, id_val={id_val_count}, "
                f"id_test={id_test_count}")
    logger.info("Done!")


if __name__ == "__main__":
    main()
