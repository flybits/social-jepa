#!/usr/bin/env python3
"""Generate domain-balanced eval episodes (val + test) with eval template families.

Generates --n-val-per-domain (default 30) val and --n-test-per-domain
(default 60) test ID episodes for each domain, with seeds from 800,000,
renders them with the eval template families (11-16), and writes them to
<data-dir>/.checkpoint_eval_balanced.jsonl (resumable). Running
extend_id_train.py with --use-balanced-eval then rebuilds the dataset with
these episodes as id_val and id_test.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from social_jepa.utils import Domain, load_config
from social_jepa.policy import generate_episode_with_policy
from social_jepa.rendering import (
    LLMBackend,
    MockLLMBackend,
    OpenAIBackend,
    PromptData,
    render_episode,
)
from social_jepa.data import RenderedEpisode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("generate_balanced_eval")

EVAL_SEED_OFFSET = 800_000


def _save_ckpt_entry(path: Path, episode_id: str, ep: RenderedEpisode) -> None:
    entry = {
        "episode_id": episode_id,
        "seed": ep.seed,
        "domain": ep.domain.name,
        "split_id": ep.split_id,
        "template_family": ep.template_family,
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


def main():
    parser = argparse.ArgumentParser(
        description="Generate domain-balanced eval episodes with eval families"
    )
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--n-val-per-domain", type=int, default=30)
    parser.add_argument("--n-test-per-domain", type=int, default=60)
    parser.add_argument("--config", default="configs/defaults.yaml")
    parser.add_argument("--gen-config", default="configs/generation_config.yaml")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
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
    n_val = args.n_val_per_domain
    n_test = args.n_test_per_domain
    n_domains = len(Domain)
    total_val = n_val * n_domains
    total_test = n_test * n_domains
    total = total_val + total_test

    logger.info(f"Generating {total} balanced eval episodes "
                f"({total_val} val + {total_test} test)")
    logger.info(f"  {n_val} val + {n_test} test per domain × {n_domains} domains")

    ckpt_path = data_dir / ".checkpoint_eval_balanced.jsonl"
    existing = _load_ckpt(ckpt_path)
    logger.info(f"  Existing checkpoint: {len(existing)} episodes")

    jobs = []
    already_done = []

    for d in Domain:
        for i in range(n_val):
            seed = EVAL_SEED_OFFSET + d.value * (n_val + n_test) + i
            ep_id = f"eval_val_{d.name}_{i:04d}"
            if ep_id in existing:
                already_done.append((ep_id, "id_val", d, seed))
            else:
                traj = generate_episode_with_policy(d, seed, cfg)
                jobs.append((ep_id, "id_val", traj, seed))

        for i in range(n_test):
            seed = EVAL_SEED_OFFSET + d.value * (n_val + n_test) + n_val + i
            ep_id = f"eval_test_{d.name}_{i:04d}"
            if ep_id in existing:
                already_done.append((ep_id, "id_test", d, seed))
            else:
                traj = generate_episode_with_policy(d, seed, cfg)
                jobs.append((ep_id, "id_test", traj, seed))

    logger.info(f"  {len(already_done)} already rendered, {len(jobs)} to render")

    if not jobs:
        logger.info("All eval episodes already generated. Nothing to do.")
        return

    ckpt_lock = threading.Lock()
    rendered_count = 0

    def _do_render(ep_id, split_id, traj):
        nonlocal rendered_count
        rendered = render_episode(
            Z=traj.Z,
            actions=traj.actions,
            domain=traj.episode_config.domain,
            episode_seed=traj.episode_config.seed,
            is_train=False,
            prompt_data=prompt_data,
            backend=backend,
            num_turns=cfg.num_turns,
        )
        ep = RenderedEpisode(
            episode_id=ep_id,
            domain=traj.episode_config.domain,
            seed=traj.episode_config.seed,
            split_id=split_id,
            trajectory=traj,
            user_responses=[r.user_response for r in rendered],
            agent_utterances=[r.agent_utterance for r in rendered],
            template_family=rendered[0].template_family,
        )
        with ckpt_lock:
            _save_ckpt_entry(ckpt_path, ep_id, ep)
            rendered_count += 1
            if rendered_count % 10 == 0 or rendered_count == len(jobs):
                logger.info(f"  Rendered {rendered_count}/{len(jobs)} episodes")
        return ep

    t0 = time.time()

    if args.workers <= 1:
        for ep_id, split_id, traj, seed in jobs:
            _do_render(ep_id, split_id, traj)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_do_render, ep_id, split_id, traj): ep_id
                for ep_id, split_id, traj, seed in jobs
            }
            for future in as_completed(futures):
                future.result()

    elapsed = time.time() - t0
    logger.info(f"Rendering complete in {elapsed:.1f}s")

    final_ckpt = _load_ckpt(ckpt_path)
    val_count = sum(1 for e in final_ckpt.values()
                    if e.get("split_id") == "id_val")
    test_count = sum(1 for e in final_ckpt.values()
                     if e.get("split_id") == "id_test")
    logger.info(f"Final checkpoint: {len(final_ckpt)} episodes "
                f"({val_count} val, {test_count} test)")

    from collections import Counter
    val_domains = Counter(e["domain"] for e in final_ckpt.values()
                          if e.get("split_id") == "id_val")
    test_domains = Counter(e["domain"] for e in final_ckpt.values()
                           if e.get("split_id") == "id_test")
    logger.info(f"Val domain distribution: {dict(val_domains)}")
    logger.info(f"Test domain distribution: {dict(test_domains)}")

    # Eval episodes must use only the eval template families (11-16); 1-10 are
    # the train families.
    families = set(e["template_family"] for e in final_ckpt.values())
    train_families = families & {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    if train_families:
        logger.error(f"Train families found in eval episodes: {train_families}")
        sys.exit(1)
    logger.info(f"Template families used: {sorted(families)} (all eval families)")

    logger.info("\nDone! Now run extend_id_train.py with --use-balanced-eval "
                "to rebuild the dataset.")


if __name__ == "__main__":
    main()
