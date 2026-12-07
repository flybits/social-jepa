"""Baseline implementations for LID-Bench.

Controls:
- ``OracleEncoderDynamics``: learned MLP predictor on true Z_t.
- ``MeanReversionPredictor``: exponential decay toward equilibrium.
- ``TFIDFProbeBaseline``: TF-IDF + Ridge regression.
- ``ActionOnlyBaseline``: MLP on action/time-gap sequences.
- ``FrozenRepDynamics``: SimCSE-RoBERTa-Large (frozen) + learned MLP dynamics.

Generative:
- ``GenWMBaseline``: causal LM fine-tuned to predict the next user response.

Finetuned-Rep and ReconWM are in ``model.py``.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from social_jepa.utils import (
    DYNAMIC_NAMES,
    NUM_ACTIONS,
    NUM_DYNAMIC,
    NUM_TRAITS,
    LIDConfig,
    load_config,
    normalize_time_gap,
)

logger = logging.getLogger("social_jepa.baselines")


class OracleEncoderDynamics:
    """Train an MLP predictor on oracle Z_t directly.

    A reference with zero encoding error.
    """

    def __init__(
        self,
        hidden: Tuple[int, ...] = (512, 512),
        max_iter: int = 500,
    ):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )

    def _build_features(
        self,
        Z: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        """Build input features [Z_t(dynamic); action_onehot; norm_dt]."""
        N = len(actions)
        feats = np.zeros((N, NUM_DYNAMIC + NUM_ACTIONS + 1))
        feats[:, :NUM_DYNAMIC] = Z[:, NUM_TRAITS:]
        for i in range(N):
            feats[i, NUM_DYNAMIC + int(actions[i])] = 1.0
            feats[i, -1] = normalize_time_gap(time_gaps[i])
        return feats

    def fit(
        self,
        Z_t: np.ndarray,
        Z_tp1: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> "OracleEncoderDynamics":
        X = self._build_features(Z_t, actions, time_gaps)
        Y = Z_tp1[:, NUM_TRAITS:]
        self.model.fit(X, Y)
        return self

    def predict(
        self,
        Z_t: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        X = self._build_features(Z_t, actions, time_gaps)
        return self.model.predict(X)


class MeanReversionPredictor:
    """Predict exponential decay toward domain equilibrium.

    ẑ_{t+k}^j = μ_j + (z_t^j − μ_j) · (1 − λ_j)^k
    """

    def __init__(self, cfg: Optional[LIDConfig] = None):
        self.cfg = cfg or load_config()

    def predict(
        self,
        Z_t: np.ndarray,
        domain: str,
        k: int,
    ) -> np.ndarray:
        """Predict Z_{t+k} dynamic coordinates.

        Parameters
        ----------
        Z_t : (LATENT_DIM,) or (N, LATENT_DIM) current state(s).
        domain : domain name for equilibria lookup.
        k : prediction horizon.

        Returns
        -------
        predictions : (..., NUM_DYNAMIC) predicted dynamic coords.
        """
        eq = self.cfg.domain_equilibria[domain]
        mr = self.cfg.mean_reversion_rates

        eq_arr = np.array([eq[d] for d in DYNAMIC_NAMES])
        lam_arr = np.array([mr[d] for d in DYNAMIC_NAMES])

        if Z_t.ndim == 1:
            z_dyn = Z_t[NUM_TRAITS:]
        else:
            z_dyn = Z_t[:, NUM_TRAITS:]

        decay = (1.0 - lam_arr) ** k
        return eq_arr + (z_dyn - eq_arr) * decay


class TFIDFProbeBaseline:
    """TF-IDF + Ridge regression onto the dynamic coordinates of oracle Z."""

    def __init__(self, max_features: int = 10_000, alpha: float = 1.0):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.probe = Ridge(alpha=alpha)

    def fit(self, texts: List[str], Z: np.ndarray) -> "TFIDFProbeBaseline":
        X = self.vectorizer.fit_transform(texts)
        self.probe.fit(X, Z[:, NUM_TRAITS:])
        return self

    def predict(self, texts: List[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        return self.probe.predict(X)


class ActionOnlyBaseline:
    """Predict Z from action/time-gap sequences only (no text).

    The window runs over the flat row order, not per episode: the first
    ``window - 1`` rows of an episode also see the last actions of the
    episode stored before it.
    """

    def __init__(
        self,
        hidden: Tuple[int, ...] = (64, 32),
        window: int = 5,
        max_iter: int = 500,
    ):
        self.window = window
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )

    def _build_features(
        self,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        N = len(actions)
        feat_dim = self.window * (NUM_ACTIONS + 1)
        feats = np.zeros((N, feat_dim))
        for t in range(N):
            for w in range(self.window):
                idx = t - w
                offset = w * (NUM_ACTIONS + 1)
                if idx >= 0:
                    feats[t, offset + int(actions[idx])] = 1.0
                    feats[t, offset + NUM_ACTIONS] = normalize_time_gap(time_gaps[idx])
        return feats

    def fit(
        self,
        actions: np.ndarray,
        time_gaps: np.ndarray,
        Z: np.ndarray,
    ) -> "ActionOnlyBaseline":
        X = self._build_features(actions, time_gaps)
        self.model.fit(X, Z[:, NUM_TRAITS:])
        return self

    def predict(
        self,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        X = self._build_features(actions, time_gaps)
        return self.model.predict(X)


class FrozenRepDynamics:
    """SimCSE-RoBERTa-Large (frozen) encoder + learned MLP dynamics.

    Texts are encoded with ``SentenceTransformer``. The model repo ships no
    sentence-transformers config, so SentenceTransformer adds its default
    mean-pooling head (attention-masked mean of the last-layer token
    states).
    """

    def __init__(
        self,
        hidden: Tuple[int, ...] = (512, 512),
        max_iter: int = 500,
        simcse_model: str = "princeton-nlp/sup-simcse-roberta-large",
    ):
        self.simcse_model_name = simcse_model
        self._encoder = None
        self.dynamics = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.simcse_model_name)
        return self._encoder

    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Encode texts with frozen SimCSE-RoBERTa-Large (mean pooling, 1024-dim)."""
        encoder = self._get_encoder()
        return encoder.encode(texts, show_progress_bar=False, batch_size=batch_size)

    def fit_dynamics(
        self,
        embeddings_t: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
        embeddings_tp1: np.ndarray,
    ) -> "FrozenRepDynamics":
        """Train the dynamics MLP: (z̃_t, A_t, Δt) → z̃_{t+1}."""
        X = self._build_dynamics_features(embeddings_t, actions, time_gaps)
        self.dynamics.fit(X, embeddings_tp1)
        return self

    def predict_dynamics(
        self,
        embeddings_t: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        X = self._build_dynamics_features(embeddings_t, actions, time_gaps)
        return self.dynamics.predict(X)

    def _build_dynamics_features(
        self,
        embeddings: np.ndarray,
        actions: np.ndarray,
        time_gaps: np.ndarray,
    ) -> np.ndarray:
        N = len(actions)
        d_emb = embeddings.shape[1]
        feats = np.zeros((N, d_emb + NUM_ACTIONS + 1))
        feats[:, :d_emb] = embeddings
        for i in range(N):
            feats[i, d_emb + int(actions[i])] = 1.0
            feats[i, -1] = normalize_time_gap(time_gaps[i])
        return feats


class GenWMBaseline:
    """Causal LM fine-tuned to predict the next user response given
    dialogue history.

    Teacher-forced cross-entropy on P(Y_{t+1} | H_t, A_t, Δt_t). At eval
    time, the scripts encode generated text with
    ``FrozenRepDynamics.encode`` and decode it to oracle Z with a Ridge
    probe.

    Parameters
    ----------
    model_name : HuggingFace model id.
    max_target_tokens : most tokens a target response may have, EOS
        included. A training sequence is the history window
        (``k_init + k_recent`` tokens) followed by the target, so its
        length is ``max_length = k_init + k_recent + max_target_tokens``.
    paper_max_length : if set, every training sequence is cut to this
        many tokens instead, as in the paper's runs (512). The target is
        then cut whenever the history window leaves no room for it. See
        KNOWN_ISSUES.md.
    lr : learning rate.
    epochs : fine-tuning epochs.
    batch_size : training batch size.
    """

    SEP = " [SEP] "
    PREFIX_FMT = "[ACTION: {action}] [DT: {dt:.2f}] "

    def __init__(
        self,
        model_name: str = "openai-community/gpt2",
        max_target_tokens: int = 256,
        paper_max_length: Optional[int] = None,
        lr: float = 5e-5,
        epochs: int = 3,
        batch_size: int = 8,
        k_init: int = 128,
        k_recent: int = 384,
        gradient_accumulation_steps: int = 4,
    ):
        self.model_name = model_name
        self.max_target_tokens = max_target_tokens
        self.paper_max_length = paper_max_length
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.k_init = k_init
        self.k_recent = k_recent
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self._model = None
        self._tokenizer = None

    @property
    def max_length(self) -> int:
        """Training sequence length: the history window plus the target."""
        if self.paper_max_length is not None:
            return self.paper_max_length
        return self.k_init + self.k_recent + self.max_target_tokens

    def _load_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = 'left'

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.float32,
        )
        # OPT models may have embedding/vocab size mismatch; align them
        self._model.resize_token_embeddings(len(self._tokenizer))

        if torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        logger.info(f"  GenWM device: {self._device}")
        self._model.to(self._device)

    def _truncate_input_tokens(self, token_ids: List[int]) -> List[int]:
        """Keep first ``k_init`` and last ``k_recent`` tokens.

        Mirrors ``dataset.truncate_history`` so the two models see the
        same history window.
        """
        budget = self.k_init + self.k_recent
        if len(token_ids) <= budget:
            return token_ids
        return token_ids[:self.k_init] + token_ids[-self.k_recent:]

    def _build_training_example(
        self, inp_enc: List[int], tgt_enc: List[int], pad_id: int,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Return (ids, attention mask, labels), each ``max_length`` long.

        The input is cut to the history window and the target follows
        it; the loss labels cover the target only. A target over
        ``max_target_tokens`` raises, so no target is ever cut. With
        ``paper_max_length`` set, the sequence is cut to that length
        instead, target included.
        """
        if self.paper_max_length is None and len(tgt_enc) > self.max_target_tokens:
            raise ValueError(
                f"Target has {len(tgt_enc)} tokens (EOS included), over "
                f"max_target_tokens={self.max_target_tokens}. Raise max_target_tokens."
            )
        inp_enc = self._truncate_input_tokens(inp_enc)
        ids = (inp_enc + tgt_enc)[:self.max_length]
        labels = ([-100] * len(inp_enc) + tgt_enc)[:self.max_length]
        pad_len = self.max_length - len(ids)
        mask = [1] * len(ids) + [0] * pad_len
        return ids + [pad_id] * pad_len, mask, labels + [-100] * pad_len

    @staticmethod
    def format_input(
        agent_utterances: List[str],
        user_responses: List[str],
        action_name: str,
        delta_t: float,
        up_to_t: int,
    ) -> str:
        """Build the input prefix: [ACTION:..] [DT:..] history [SEP].

        The history joins user_responses[i], then agent_utterances[i], for
        each i < up_to_t: the same text as ``dataset._build_history_text``.
        """
        history_parts: List[str] = []
        for i in range(up_to_t):
            history_parts.append(user_responses[i])
            if i < len(agent_utterances):
                history_parts.append(agent_utterances[i])
        history = " ".join(history_parts)

        prefix = GenWMBaseline.PREFIX_FMT.format(action=action_name, dt=delta_t)
        return prefix + history + GenWMBaseline.SEP

    @staticmethod
    def prepare_pairs_from_df(df) -> Tuple[List[str], List[str]]:
        """Convert a DataFrame into (input_prefix, target_response) pairs.

        Each row at time t produces:
          input  = "[ACTION: action] [DT: dt] H_t [SEP]"
          target = user_response at t  (the model predicts Y_{t+1})

        Pairs come out in (episode_id, t) order whatever the input row order.
        """
        inputs, targets = [], []
        for ep_id, ep_df in df.groupby("episode_id"):
            ep_df = ep_df.sort_values("t")
            agents = ep_df["agent_utterance"].tolist()
            users = ep_df["user_response"].tolist()
            actions = ep_df["action_name"].tolist()
            dts = ep_df["delta_t"].tolist()

            for t in range(len(ep_df)):
                inp = GenWMBaseline.format_input(
                    agents, users, actions[t], dts[t], up_to_t=t,
                )
                inputs.append(inp)
                targets.append(users[t])
        return inputs, targets

    def fit(
        self,
        train_inputs: List[str],
        train_targets: List[str],
        val_inputs: Optional[List[str]] = None,
        val_targets: Optional[List[str]] = None,
    ) -> Dict[str, List[float]]:
        """Fine-tune the causal LM (``model_name``) with teacher forcing.

        Concatenates input + target as a single sequence; loss is masked
        to only the target tokens.
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        self._load_model()
        tok = self._tokenizer
        model = self._model
        model.train()

        max_positions = model.config.max_position_embeddings
        if self.max_length > max_positions:
            raise ValueError(
                f"max_length={self.max_length} exceeds the {max_positions} positions "
                f"of {self.model_name}."
            )

        def _tokenize_pairs(inputs, targets):
            all_ids, all_masks, all_labels = [], [], []
            for inp, tgt in zip(inputs, targets):
                inp_enc = tok.encode(inp, add_special_tokens=False)
                tgt_enc = tok.encode(tgt, add_special_tokens=False) + [tok.eos_token_id]
                ids, mask, labels = self._build_training_example(
                    inp_enc, tgt_enc, tok.pad_token_id,
                )
                all_ids.append(ids)
                all_masks.append(mask)
                all_labels.append(labels)

            return (
                torch.tensor(all_ids, dtype=torch.long),
                torch.tensor(all_masks, dtype=torch.long),
                torch.tensor(all_labels, dtype=torch.long),
            )

        ids, masks, labels = _tokenize_pairs(train_inputs, train_targets)
        train_ds = TensorDataset(ids, masks, labels)
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
        )

        val_loader = None
        if val_inputs is not None and val_targets is not None:
            v_ids, v_masks, v_labels = _tokenize_pairs(val_inputs, val_targets)
            val_ds = TensorDataset(v_ids, v_masks, v_labels)
            val_loader = DataLoader(
                val_ds, batch_size=self.batch_size, shuffle=False,
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)

        accum = self.gradient_accumulation_steps
        total_opt_steps = (len(train_loader) * self.epochs + accum - 1) // accum
        warmup_steps = max(100, int(0.06 * total_opt_steps))

        def _lr_lambda(step):
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            return 1.0

        from torch.optim.lr_scheduler import LambdaLR
        scheduler = LambdaLR(optimizer, _lr_lambda)
        logger.info(
            f"  LR schedule: {warmup_steps} warmup / {total_opt_steps} total opt steps"
        )

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_state: Optional[Dict] = None

        for epoch in range(self.epochs):
            model.train()
            total_loss, n_batches = 0.0, 0
            optimizer.zero_grad()
            for batch_ids, batch_mask, batch_labels in train_loader:
                batch_ids = batch_ids.to(self._device)
                batch_mask = batch_mask.to(self._device)
                batch_labels = batch_labels.to(self._device)

                outputs = model(
                    input_ids=batch_ids,
                    attention_mask=batch_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss
                # A batch whose labels are all -100 has no target tokens and gives a NaN loss.
                if torch.isnan(loss) or torch.isinf(loss):
                    n_batches += 1
                    continue
                scaled_loss = loss / accum
                scaled_loss.backward()
                n_batches += 1

                if n_batches % accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.item()

            if n_batches % accum != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss = total_loss / max(n_batches, 1)
            history["train_loss"].append(epoch_loss)

            val_loss = None
            is_best = False
            if val_loader is not None:
                model.eval()
                val_total, val_n = 0.0, 0
                with torch.no_grad():
                    for vb_ids, vb_mask, vb_labels in val_loader:
                        vb_ids = vb_ids.to(self._device)
                        vb_mask = vb_mask.to(self._device)
                        vb_labels = vb_labels.to(self._device)
                        out = model(
                            input_ids=vb_ids,
                            attention_mask=vb_mask,
                            labels=vb_labels,
                        )
                        if not (torch.isnan(out.loss) or torch.isinf(out.loss)):
                            val_total += out.loss.item()
                            val_n += 1
                val_loss = val_total / max(val_n, 1)
                history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    is_best = True

            log_msg = (
                f"  GenWM epoch {epoch + 1}/{self.epochs} "
                f"train_loss={epoch_loss:.4f}"
            )
            if val_loss is not None:
                log_msg += f" val_loss={val_loss:.4f}"
                if is_best:
                    log_msg += " *best*"
            log_msg += f" lr={scheduler.get_last_lr()[0]:.2e}"
            logger.info(log_msg)

        if best_state is not None:
            model.load_state_dict(best_state)
            logger.info(f"  Restored best model (val_loss={best_val_loss:.4f})")

        model.eval()
        return history

    def save_checkpoint(self, path: str) -> None:
        """Save fine-tuned model and tokenizer to disk."""
        import torch
        from pathlib import Path
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._model.state_dict(), save_dir / "model.pt")
        self._tokenizer.save_pretrained(str(save_dir))
        logger.info(f"  GenWM checkpoint saved to {save_dir}")

    def load_checkpoint(self, path: str) -> None:
        """Load fine-tuned model weights from disk."""
        import torch
        from pathlib import Path
        self._load_model()  # Initialize architecture + tokenizer
        ckpt_path = Path(path) / "model.pt"
        state_dict = torch.load(ckpt_path, map_location=self._device, weights_only=True)
        self._model.load_state_dict(state_dict)
        self._model.eval()
        logger.info(f"  GenWM checkpoint loaded from {ckpt_path}")

    def generate(
        self,
        input_texts: List[str],
        max_new_tokens: int = 128,
        batch_size: int = 16,
        seed: int = 42,
    ) -> List[str]:
        """Decode Y_{t+1} for each input prefix."""
        import torch
        from transformers import set_seed
        set_seed(seed)

        self._load_model()
        tok = self._tokenizer
        model = self._model
        model.eval()

        generated = []
        context_budget = self.k_init + self.k_recent
        with torch.no_grad():
            for i in range(0, len(input_texts), batch_size):
                batch_texts = input_texts[i:i + batch_size]
                # Apply first+last truncation matching training
                batch_ids = []
                for text in batch_texts:
                    ids = tok.encode(text, add_special_tokens=False)
                    ids = self._truncate_input_tokens(ids)
                    batch_ids.append(ids)
                # Pad to max length in batch (left-padding for causal LM)
                max_len = min(max(len(ids) for ids in batch_ids), context_budget)
                padded_ids, attn_masks = [], []
                for ids in batch_ids:
                    pad_len = max_len - len(ids)
                    padded_ids.append([tok.pad_token_id] * pad_len + ids)
                    attn_masks.append([0] * pad_len + [1] * len(ids))
                enc = {
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long).to(self._device),
                    "attention_mask": torch.tensor(attn_masks, dtype=torch.long).to(self._device),
                }

                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.7,
                    repetition_penalty=1.2,
                    pad_token_id=tok.pad_token_id,
                )

                for j, seq in enumerate(out_ids):
                    prompt_len = enc["input_ids"].shape[1]
                    new_tokens = seq[prompt_len:]
                    text = tok.decode(new_tokens, skip_special_tokens=True)
                    text = text.strip()
                    generated.append(text)

        return generated

    def generate_multistep(
        self,
        agent_utterances: List[str],
        user_responses: List[str],
        actions: List[str],
        delta_ts: List[float],
        start_t: int,
        K: int,
        max_new_tokens: int = 128,
    ) -> List[str]:
        """Autoregressive multi-step rollout for one episode window.

        Starting from time step start_t, generates K future user responses
        by feeding each generated response back into the history.

        Returns a list of K generated responses [Y_hat_{t+1}, ..., Y_hat_{t+K}].
        """
        generated = []
        agents_so_far = list(agent_utterances)
        users_so_far = list(user_responses)

        for k in range(K):
            t = start_t + k
            if t >= len(actions):
                generated.append("")
                continue

            inp = self.format_input(
                agents_so_far, users_so_far,
                actions[t], delta_ts[t], up_to_t=t,
            )
            out = self.generate([inp], max_new_tokens=max_new_tokens)
            y_hat = out[0] if out else ""
            generated.append(y_hat)

            if t < len(users_so_far):
                users_so_far[t] = y_hat
            else:
                users_so_far.append(y_hat)

        return generated

    # Internal-representation probing

    def extract_hidden_states(
        self,
        input_texts: List[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Extract one last-layer hidden state per input, before generation.

        Reads the LM's internal state, bypassing the text-generation and
        re-encoding bottlenecks. Inputs are left-padded to the batch max
        length M, and a row with L real tokens is read at index
        ``attention_mask.sum() - 1`` = L - 1. That is the final input token
        only when L == M, which always holds at ``batch_size=1`` (the
        multistep path). For M/2 < L < M it is a real but non-final token;
        for L <= M/2 it is a padding position. The readout is kept as is
        because the reported internal-probe numbers use it.

        Returns
        -------
        hidden : (N, hidden_dim) numpy array
        """
        import torch

        self._load_model()
        tok = self._tokenizer
        model = self._model
        model.eval()

        all_hidden = []
        context_budget = self.k_init + self.k_recent
        with torch.no_grad():
            for i in range(0, len(input_texts), batch_size):
                batch_texts = input_texts[i:i + batch_size]
                # Same tokenization + truncation as generate()
                batch_ids = []
                for text in batch_texts:
                    ids = tok.encode(text, add_special_tokens=False)
                    ids = self._truncate_input_tokens(ids)
                    batch_ids.append(ids)
                # Left-pad to max length in batch (matching generate())
                max_len = min(max(len(ids) for ids in batch_ids), context_budget)
                padded_ids, attn_masks = [], []
                for ids in batch_ids:
                    pad_len = max_len - len(ids)
                    padded_ids.append([tok.pad_token_id] * pad_len + ids)
                    attn_masks.append([0] * pad_len + [1] * len(ids))

                input_ids = torch.tensor(padded_ids, dtype=torch.long).to(self._device)
                attention_mask = torch.tensor(attn_masks, dtype=torch.long).to(self._device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                # Last layer hidden states: (B, seq_len, hidden_dim)
                last_hidden = outputs.hidden_states[-1]

                for j in range(len(batch_texts)):
                    # attention_mask.sum()-1: final token only for the longest rows; see docstring
                    last_idx = int(attention_mask[j].sum().item()) - 1
                    all_hidden.append(last_hidden[j, last_idx, :].cpu().numpy())

        return np.array(all_hidden)

    def extract_hidden_states_multistep(
        self,
        agent_utterances: List[str],
        user_responses: List[str],
        actions: List[str],
        delta_ts: List[float],
        start_t: int,
        K: int,
        max_new_tokens: int = 128,
    ) -> Tuple[List[np.ndarray], List[str]]:
        """Autoregressive multi-step rollout with hidden-state extraction.

        At each step: extract the hidden state at the final input token
        (the LM's state before generation; batch_size=1, so the readout
        is always the final input token), then generate text for the next
        step's context.

        Returns
        -------
        hidden_states : list of K numpy arrays, each (hidden_dim,)
        generated_texts : list of K strings (same as generate_multistep)
        """
        hidden_states = []
        generated_texts = []
        agents_so_far = list(agent_utterances)
        users_so_far = list(user_responses)

        for k in range(K):
            t = start_t + k
            if t >= len(actions):
                # Pad with zeros if we run past the episode
                h_dim = self._model.config.hidden_size
                hidden_states.append(np.zeros(h_dim))
                generated_texts.append("")
                continue

            inp = self.format_input(
                agents_so_far, users_so_far,
                actions[t], delta_ts[t], up_to_t=t,
            )

            h = self.extract_hidden_states([inp], batch_size=1)
            hidden_states.append(h[0])

            out = self.generate([inp], max_new_tokens=max_new_tokens)
            y_hat = out[0] if out else ""
            generated_texts.append(y_hat)

            if t < len(users_so_far):
                users_so_far[t] = y_hat
            else:
                users_so_far.append(y_hat)

        return hidden_states, generated_texts
