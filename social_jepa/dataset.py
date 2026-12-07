"""PyTorch dataset and data-loading utilities for Social-JEPA training.

Provides:
- ``LIDDataset``: reads rendered episodes (from Parquet or in-memory) and
  yields sliding windows of K+1 consecutive steps for the JEPA training
  loop.
- ``truncate_history``: first-k_init + last-k_recent token truncation.
- ``lid_collate_fn``: pads/stacks batches for the DataLoader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from social_jepa.utils import (
    DYNAMIC_NAMES,
    LATENT_DIM,
    TRAIT_NAMES,
    normalize_time_gap,
)

logger = logging.getLogger("social_jepa.dataset")


def truncate_history(
    token_ids: List[int],
    k_init: int = 128,
    k_recent: int = 384,
) -> List[int]:
    """Keep the first *k_init* and last *k_recent* tokens of a history.

    If the total length fits within k_init + k_recent, the full sequence
    is returned unchanged.
    """
    max_len = k_init + k_recent
    if len(token_ids) <= max_len:
        return token_ids
    return token_ids[:k_init] + token_ids[-k_recent:]


@dataclass
class EpisodeData:
    """Pre-tokenized episode ready for sliding-window extraction."""
    episode_id: str
    domain: int
    num_turns: int
    history_token_ids: List[List[int]]  # H_0, ..., H_T (T+1 entries)
    actions: np.ndarray       # (T,)
    time_gaps: np.ndarray     # (T,)
    oracle_Z: np.ndarray      # (T+1, LATENT_DIM); probe and R² evaluation only, see LIDDataset


class LIDDataset(Dataset):
    """Sliding-window dataset over LID-Bench episodes.

    Each sample is a window of ``K + 1`` consecutive steps from a single
    episode:

    - ``history_ids``: list of K+1 tokenized and truncated histories
      ``H_t, H_{t+1}, …, H_{t+K}``
    - ``actions``: int tensor of K actions ``A_t, …, A_{t+K-1}``
    - ``time_gaps``: float tensor of K normalized time gaps
    - ``domain``: long scalar tensor, the episode's ``Domain`` value
    - ``oracle_Z``: (K+1, LATENT_DIM) oracle latents, read only by probe and
      R² evaluation, including ID-val checkpoint selection; no world-model
      training step reads it

    Window starts run over t = 0, …, T-K-1, so the last step of each
    episode (H_T, Z_T and A_{T-1}) never enters a window.
    """

    def __init__(
        self,
        episodes: List[EpisodeData],
        K: int = 5,
        include_oracle: bool = True,
    ):
        self.K = K
        self.include_oracle = include_oracle

        self._episodes = episodes
        self._index: List[Tuple[int, int]] = []
        for ep_idx, ep in enumerate(episodes):
            max_start = ep.num_turns - K
            for t in range(max_start):
                self._index.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ep_idx, t = self._index[idx]
        ep = self._episodes[ep_idx]
        K = self.K

        history_ids = [ep.history_token_ids[t + k] for k in range(K + 1)]
        actions = torch.tensor(ep.actions[t : t + K], dtype=torch.long)
        tg_raw = ep.time_gaps[t : t + K]
        time_gaps = torch.tensor(
            [normalize_time_gap(dt) for dt in tg_raw], dtype=torch.float32,
        )

        sample: Dict[str, object] = {
            "history_ids": history_ids,
            "actions": actions,
            "time_gaps": time_gaps,
            "domain": torch.tensor(ep.domain, dtype=torch.long),
        }
        if self.include_oracle:
            sample["oracle_Z"] = torch.tensor(
                ep.oracle_Z[t : t + K + 1], dtype=torch.float32,
            )
        return sample

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        tokenizer,
        K: int = 5,
        k_init: int = 128,
        k_recent: int = 384,
        split_filter: Optional[str] = None,
        include_oracle: bool = True,
    ) -> "LIDDataset":
        """Build a dataset directly from a ``lid1k_observed.parquet`` file.

        Parameters
        ----------
        tokenizer : a HuggingFace-compatible tokenizer with an ``encode`` method.
        split_filter : if given, only rows whose ``split_id`` contains this
            substring are included (e.g. ``"id_train"``).
        """
        import pandas as pd

        df = pd.read_parquet(path)
        if split_filter:
            df = df[df["split_id"].str.contains(split_filter)]

        episodes = _build_episodes_from_df(df, tokenizer, k_init, k_recent)
        return cls(episodes, K=K, include_oracle=include_oracle)


def lid_collate_fn(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Pad and stack a batch of LIDDataset samples.

    Returns a dict with:
    - ``input_ids``: (B, K+1, max_seq_len) padded token ids
    - ``attention_mask``: (B, K+1, max_seq_len)
    - ``actions``: (B, K)
    - ``time_gaps``: (B, K)
    - ``oracle_Z``: (B, K+1, LATENT_DIM) if present
    - ``domain``: (B,) if present
    """
    K_plus_1 = len(batch[0]["history_ids"])
    pad_id = 1  # RoBERTa pad token id

    all_ids: List[List[List[int]]] = []
    max_len = 0
    for sample in batch:
        ids_list = sample["history_ids"]
        all_ids.append(ids_list)
        for ids in ids_list:
            max_len = max(max_len, len(ids))

    B = len(batch)
    input_ids = torch.full((B, K_plus_1, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(B, K_plus_1, max_len, dtype=torch.long)

    for b, ids_list in enumerate(all_ids):
        for k, ids in enumerate(ids_list):
            L = len(ids)
            input_ids[b, k, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[b, k, :L] = 1

    result: Dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "actions": torch.stack([s["actions"] for s in batch]),
        "time_gaps": torch.stack([s["time_gaps"] for s in batch]),
    }
    if "oracle_Z" in batch[0]:
        result["oracle_Z"] = torch.stack([s["oracle_Z"] for s in batch])
    if "domain" in batch[0]:
        result["domain"] = torch.stack([s["domain"] for s in batch])
    return result


def _build_history_text(
    agent_utterances: List[str],
    user_responses: List[str],
    up_to_t: int,
) -> str:
    """Concatenate the dialogue history H_t read by the encoder at step t.

    For each turn i < up_to_t, appends ``user_responses[i]`` and then
    ``agent_utterances[i]``, joined by single spaces with no speaker
    labels. H_0 is empty; H_t holds t user responses and t agent
    utterances and ends on ``agent_utterances[t-1]``, the text of
    A_{t-1}. The text of A_t is not in H_t. Within a turn the order is
    the reverse of generation order: ``render_episode`` writes the agent
    utterance first and the user response to it second.
    """
    parts: List[str] = []
    for i in range(up_to_t):
        parts.append(user_responses[i])
        if i < len(agent_utterances):
            parts.append(agent_utterances[i])
    return " ".join(parts)


def _tokenize_and_truncate(
    text: str,
    tokenizer,
    k_init: int,
    k_recent: int,
) -> List[int]:
    ids = tokenizer.encode(text, add_special_tokens=True)
    return truncate_history(ids, k_init, k_recent)


def _build_episodes_from_df(
    df,
    tokenizer,
    k_init: int,
    k_recent: int,
) -> List[EpisodeData]:
    """Convert a Parquet DataFrame into a list of ``EpisodeData``."""
    from social_jepa.utils import Domain

    episodes = []
    for ep_id, group in df.groupby("episode_id"):
        group = group.sort_values("t")
        T = len(group)

        user_responses = group["user_response"].tolist()
        agent_utterances = group["agent_utterance"].tolist()

        history_ids = []
        for t in range(T + 1):
            text = _build_history_text(agent_utterances, user_responses, t)
            ids = _tokenize_and_truncate(text, tokenizer, k_init, k_recent)
            history_ids.append(ids)

        Z = np.zeros((T + 1, LATENT_DIM))
        coord_names = TRAIT_NAMES + DYNAMIC_NAMES
        for k, cname in enumerate(coord_names):
            col_t = f"Z_t_{cname}"
            col_tp1 = f"Z_tp1_{cname}"
            if col_t in group.columns:
                Z[:T, k] = group[col_t].values
            if col_tp1 in group.columns:
                Z[T, k] = group[col_tp1].iloc[-1]

        domain_name = group["domain"].iloc[0]
        domain_idx = Domain[domain_name].value if domain_name in Domain.__members__ else 0

        episodes.append(EpisodeData(
            episode_id=str(ep_id),
            domain=domain_idx,
            num_turns=T,
            history_token_ids=history_ids,
            actions=group["action_id"].values.astype(np.int32),
            time_gaps=group["delta_t"].values.astype(np.float64),
            oracle_Z=Z,
        ))

    logger.info(f"Built {len(episodes)} episodes from DataFrame")
    return episodes
