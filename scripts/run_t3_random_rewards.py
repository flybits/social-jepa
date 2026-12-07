#!/usr/bin/env python
r"""Random reward vector T3 sweep.

Runs eval_t3.py for Social-JEPA and Finetuned-Rep under N random reward weight
vectors.

Design:
    - 50 vectors on the 6-dim unit sphere (--n-vectors).
    - Vectors 0 and 1 are the cooperative/adversarial presets from
      social_jepa/planning.py, normalized to unit length; the other 48 are
      Gaussian draws, normalized.
    - Fixed numpy seed (42) for the reward vectors. eval_t3.py seeds episodes
      with hash(), so set PYTHONHASHSEED for identical results across runs.
    - All weight vectors saved to a manifest JSON for provenance.
    - A run whose result file already exists is skipped, so re-running the
      command resumes an interrupted sweep.

Usage:
    python scripts/run_t3_random_rewards.py \
        --sjepa-checkpoint path/to/social_jepa_best_encoding_r2.pt \
        --finetuned-rep-checkpoint path/to/best_encoding_r2.pt \
        --model-seed 7 --n-vectors 50

Output:
    data/lid1k_v1/t3_random_reward_manifest_seed{N}.json  (manifest)
    data/lid1k_v1/t3_results_seed{N}_{model}_rw{XX}_custom.json  (per-vector results)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from social_jepa.utils import resolve_device


# Copies of REWARD_COOPERATIVE and REWARD_ADVERSARIAL in social_jepa/planning.py
COOPERATIVE = np.array([1.0, -0.8, -0.2, -0.3, -0.5, -0.6])
ADVERSARIAL = np.array([-0.5, +1.0, +0.3, +0.0, +0.0, +0.5])


def generate_reward_vectors(n: int, rng_seed: int = 42) -> list[np.ndarray]:
    """Generate N reward vectors on the 6-dim unit sphere.

    Vectors 0, 1 are the normalized cooperative/adversarial anchors.
    Vectors 2..N-1 are random (Gaussian projected to unit sphere).
    """
    rng = np.random.RandomState(rng_seed)

    vectors = [
        COOPERATIVE / np.linalg.norm(COOPERATIVE),
        ADVERSARIAL / np.linalg.norm(ADVERSARIAL),
    ]
    for _ in range(n - 2):
        w = rng.randn(6)
        w = w / np.linalg.norm(w)
        vectors.append(w)

    return vectors


def save_manifest(
    vectors: list[np.ndarray],
    out_path: Path,
    model_seed: int,
    rng_seed: int,
) -> None:
    """Save all reward vectors to a manifest JSON for provenance."""
    manifest = {
        "n_vectors": len(vectors),
        "numpy_seed": rng_seed,
        "model_seed": model_seed,
        "vectors": {f"{i:02d}": v.tolist() for i, v in enumerate(vectors)},
        "labels": {
            "00": "cooperative_anchor",
            "01": "adversarial_anchor",
        },
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest saved: {out_path}")


def run_single_eval(
    data_dir: str,
    checkpoint: str,
    alpha: float,
    reward_weights: np.ndarray,
    run_tag: str,
    device: str,
) -> bool:
    """Run eval_t3.py for a single model/reward-vector combination.

    Returns True if successful, False if failed.
    """
    weights_str = ",".join(f"{x:.6f}" for x in reward_weights)
    cmd = [
        sys.executable, "scripts/eval_t3.py",
        "--data-dir", data_dir,
        "--device", device,
        "--checkpoint", checkpoint,
        "--alpha", str(alpha),
        f"--reward-weights={weights_str}",
        "--run-tag", run_tag,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            print(f"  FAILED: {result.stderr[-500:]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        print("  TIMEOUT after 600s")
        return False


def main():
    parser = argparse.ArgumentParser(description="Random reward vector T3 sweep")
    parser.add_argument("--sjepa-checkpoint", required=True,
                        help="Path to Social-JEPA checkpoint")
    parser.add_argument("--finetuned-rep-checkpoint", required=True,
                        help="Path to Finetuned-Rep checkpoint")
    parser.add_argument("--model-seed", type=int, required=True,
                        help="Seed of the two checkpoints; names the output files")
    parser.add_argument("--n-vectors", type=int, default=50,
                        help="Number of random reward vectors (default: 50)")
    parser.add_argument("--rng-seed", type=int, default=42,
                        help="Numpy seed for reward vector generation")
    parser.add_argument("--data-dir", default="data/lid1k_v1")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or mps. 'auto' picks cuda if available else cpu; pass mps explicitly to opt in.")
    parser.add_argument("--alpha", type=float, default=100.0)
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    data_dir = Path(args.data_dir)
    models = {
        "sjepa": args.sjepa_checkpoint,
        "finetuned_rep": args.finetuned_rep_checkpoint,
    }

    vectors = generate_reward_vectors(args.n_vectors, args.rng_seed)
    manifest_path = data_dir / f"t3_random_reward_manifest_seed{args.model_seed}.json"
    save_manifest(vectors, manifest_path, args.model_seed, args.rng_seed)

    total = args.n_vectors * len(models)
    count = 0
    failed = []
    skipped = 0
    t_start = time.time()

    for i, w in enumerate(vectors):
        for model_name, ckpt in models.items():
            count += 1
            tag = f"seed{args.model_seed}_{model_name}_rw{i:02d}"
            out_file = data_dir / f"t3_results_{tag}_custom.json"

            if out_file.exists():
                print(f"[{count}/{total}] SKIP {tag} (exists)")
                skipped += 1
                continue

            label = {0: "cooperative_anchor", 1: "adversarial_anchor"}.get(i, f"random_{i:02d}")
            print(f"[{count}/{total}] {tag} ({label})")

            ok = run_single_eval(
                args.data_dir, ckpt, args.alpha, w, tag, args.device,
            )
            if not ok:
                failed.append(tag)

            done = count - skipped
            if done > 0:
                elapsed = time.time() - t_start
                avg = elapsed / done
                remaining = avg * (total - count)
                print(f"  Elapsed: {elapsed:.0f}s, est. remaining: {remaining:.0f}s")

    print("\n" + "=" * 60)
    print(f"Sweep complete: {total - len(failed) - skipped} succeeded, "
          f"{skipped} skipped, {len(failed)} failed")
    if failed:
        print(f"Failed: {failed}")
    print(f"Results: {data_dir}/t3_results_seed{args.model_seed}_*_rw*_custom.json")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
