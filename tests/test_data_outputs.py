"""Tests for oracle eval and counterfactual eval parquet outputs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from social_jepa.utils import (
    ACTION_NAMES,
    Domain,
    DYNAMIC_NAMES,
    NUM_DYNAMIC,
    TRAIT_NAMES,
    load_config,
)
from social_jepa.dynamics import Trajectory, generate_episode
from social_jepa.data import (
    RenderedEpisode,
    compute_counterfactual_oracle,
    counterfactual_eval_rows,
    oracle_eval_rows,
    save_counterfactual_eval,
    save_oracle_eval,
)


@pytest.fixture
def cfg():
    return load_config()


def _make_rendered_episode(
    traj: Trajectory,
    episode_id: str,
    split_id: str,
    template_family: int = 1,
    ood_mechanism=None,
) -> RenderedEpisode:
    T = len(traj.actions)
    return RenderedEpisode(
        episode_id=episode_id,
        domain=traj.episode_config.domain,
        seed=traj.episode_config.seed,
        split_id=split_id,
        trajectory=traj,
        user_responses=[f"user response {t}" for t in range(T)],
        agent_utterances=[f"agent utterance {t}" for t in range(T)],
        template_family=template_family,
        ood_mechanism=ood_mechanism,
    )


def _make_episodes(cfg, n_train=3, n_eval=2):
    episodes = []
    for i in range(n_train):
        traj = generate_episode(Domain(i % 5), seed=i, cfg=cfg)
        episodes.append(_make_rendered_episode(traj, f"train_{i}", "id_train"))
    for i in range(n_eval):
        traj = generate_episode(Domain(i % 5), seed=100 + i, cfg=cfg)
        episodes.append(_make_rendered_episode(traj, f"eval_{i}", "id_test"))
    return episodes


class TestOracleEval:
    def test_rows_exclude_train(self, cfg):
        episodes = _make_episodes(cfg, n_train=3, n_eval=2)
        rows = oracle_eval_rows(episodes)
        episode_ids = {r["episode_id"] for r in rows}
        assert all("train" not in eid for eid in episode_ids)
        assert len(episode_ids) == 2

    def test_rows_contain_z_columns(self, cfg):
        episodes = _make_episodes(cfg, n_train=1, n_eval=1)
        rows = oracle_eval_rows(episodes)
        assert len(rows) > 0
        row = rows[0]
        for coord in TRAIT_NAMES + DYNAMIC_NAMES:
            assert f"Z_t_{coord}" in row
            assert f"Z_tp1_{coord}" in row

    def test_z_values_match_trajectory(self, cfg):
        """Verify serialized Z values match the original trajectory."""
        episodes = _make_episodes(cfg, n_train=0, n_eval=1)
        ep = episodes[0]
        rows = oracle_eval_rows(episodes)
        traj = ep.trajectory
        for row in rows:
            t = row["t"]
            for k, coord in enumerate(TRAIT_NAMES + DYNAMIC_NAMES):
                assert abs(row[f"Z_t_{coord}"] - float(traj.Z[t, k])) < 1e-10
                assert abs(row[f"Z_tp1_{coord}"] - float(traj.Z[t + 1, k])) < 1e-10

    def test_save_and_reload(self, cfg):
        episodes = _make_episodes(cfg, n_train=1, n_eval=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oracle.parquet"
            save_oracle_eval(episodes, path)
            assert path.exists()
            df = pd.read_parquet(path)
            assert "episode_id" in df.columns
            assert f"Z_t_{TRAIT_NAMES[0]}" in df.columns
            assert len(df) == cfg.num_turns


class TestCounterfactualEval:
    def test_counterfactual_shape(self, cfg):
        traj = generate_episode(Domain.Tutoring, seed=42, cfg=cfg)
        result = compute_counterfactual_oracle(traj, cfg, M=10, mc_seed=0)
        assert "eval_points" in result
        for pt in result["eval_points"]:
            means = pt["z_next_mean_all_actions"]
            stds = pt["z_next_std_all_actions"]
            assert len(means) == len(ACTION_NAMES)
            assert len(stds) == len(ACTION_NAMES)
            for a_means in means:
                assert len(a_means) == NUM_DYNAMIC

    def test_different_actions_differ(self, cfg):
        """Different actions should produce different expected next-states."""
        traj = generate_episode(Domain.Tutoring, seed=42, cfg=cfg)
        result = compute_counterfactual_oracle(traj, cfg, M=50, mc_seed=0)
        pt = result["eval_points"][0]
        means = np.array(pt["z_next_mean_all_actions"])
        diffs = np.max(means, axis=0) - np.min(means, axis=0)
        assert np.any(diffs > 1e-4), "Expected some variation across actions"

    def test_rows_exclude_train(self, cfg):
        episodes = _make_episodes(cfg, n_train=2, n_eval=1)
        rows = counterfactual_eval_rows(episodes, cfg, M=10)
        episode_ids = {r["episode_id"] for r in rows}
        assert all("train" not in eid for eid in episode_ids)

    def test_rows_contain_expected_columns(self, cfg):
        episodes = _make_episodes(cfg, n_train=0, n_eval=1)
        rows = counterfactual_eval_rows(episodes, cfg, M=10)
        assert len(rows) > 0
        row = rows[0]
        assert "episode_id" in row
        assert "delta_t" in row
        assert "mc_samples" in row
        assert f"z_next_mean_{ACTION_NAMES[0]}_{DYNAMIC_NAMES[0]}" in row
        assert f"z_next_std_{ACTION_NAMES[0]}_{DYNAMIC_NAMES[0]}" in row

    def test_save_and_reload(self, cfg):
        episodes = _make_episodes(cfg, n_train=0, n_eval=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counterfactual.parquet"
            save_counterfactual_eval(episodes, cfg, path, M=10)
            assert path.exists()
            df = pd.read_parquet(path)
            assert "episode_id" in df.columns
            assert len(df) > 0
