"""Rendering pipeline: latent state -> text via behavioral descriptors + LLM.

Two stages:
  Stage 1: Z_t -> categorical behavioral descriptors (pure computation).
  Stage 2: Prompt assembly + LLM-conditioned generation.
"""

from __future__ import annotations

import abc
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from social_jepa.utils import (
    Action,
    Domain,
    DYNAMIC_NAMES,
    make_rng,
)

logger = logging.getLogger("social_jepa.rendering")

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"  # dingbats
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols extended-A
    "\U00002600-\U000026FF"  # misc symbols
    "\U0000200D"             # zero-width joiner
    "\U00002B50"             # star
    "]+",
    flags=re.UNICODE,
)


def _strip_emojis(text: str) -> str:
    """Remove emoji characters that violate the pure-text assumption."""
    return _EMOJI_RE.sub("", text).strip()


def _strip_exclamations(text: str) -> str:
    """Replace exclamation marks with periods in user responses.

    Removes a visible synthetic-text marker. Applied to user text only.
    """
    return text.replace("!", ".")


# Neutral labels shown to the LLM instead of psychological coordinate names.
# Prevents GPT-4o's pretraining from priming stereotypical emotional vocabulary.
PROMPT_LABELS = {
    "trust": "engagement depth",
    "resistance": "stance continuation",
    "arousal": "response immediacy",
    "load": "point coverage",
    "confusion": "conversation tracking",
    "stress": "topic focus",
}


def _load_yaml(name: str) -> dict:
    path = PROMPTS_DIR / name
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class PromptData:
    """All prompt templates loaded once and reused across episodes."""
    behavioral: dict = field(default_factory=dict)
    template_families: dict = field(default_factory=dict)
    domain_scenarios: dict = field(default_factory=dict)
    agent_utterance: dict = field(default_factory=dict)
    confound_config: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "PromptData":
        return cls(
            behavioral=_load_yaml("behavioral_instructions.yaml"),
            template_families=_load_yaml("template_families.yaml"),
            domain_scenarios=_load_yaml("domain_scenarios.yaml"),
            agent_utterance=_load_yaml("agent_utterance.yaml"),
            confound_config=_load_yaml("confound_config.yaml"),
        )


def _level(value: float, thresholds: dict) -> str:
    """Map a [0,1] coordinate value to a categorical label (low/medium/high)."""
    if value < thresholds["low_upper"]:
        return "low"
    if value > thresholds["high_lower"]:
        return "high"
    return "medium"


def extract_descriptors(
    dynamic: np.ndarray,
    prompt_data: PromptData,
) -> Dict[str, str]:
    """Map 6-dim dynamic state to qualitative behavioral descriptors.

    Each coordinate's level (low/medium/high) selects one descriptor from
    ``prompts/behavioral_instructions.yaml``. Returns a dict like
    ``{"trust": "Takes what was said at face value. ...", ...}``.
    """
    thresholds = prompt_data.behavioral["thresholds"]
    descriptors = prompt_data.behavioral["descriptors"]

    result = {}
    for i, coord in enumerate(DYNAMIC_NAMES):
        level = _level(dynamic[i], thresholds)
        result[coord] = descriptors[coord][level]
    return result


def assign_template_family(
    episode_seed: int,
    is_train: bool,
    prompt_data: PromptData,
) -> int:
    """Deterministically assign a template family to an episode.

    Train episodes use families 1-10, eval episodes use families 11-16.
    """
    if is_train:
        families = prompt_data.template_families["train_families"]
    else:
        families = prompt_data.template_families["eval_families"]
    idx = episode_seed % len(families)
    return families[idx]


def get_family_preamble(family_id: int, prompt_data: PromptData) -> str:
    return prompt_data.template_families["families"][family_id]["preamble"].strip()


def select_scenario(
    domain: Domain,
    episode_seed: int,
    prompt_data: PromptData,
) -> str:
    """Deterministically select a domain scenario for an episode."""
    scenarios = prompt_data.domain_scenarios[domain.name]
    idx = episode_seed % len(scenarios)
    return scenarios[idx]


@dataclass
class ConfoundSettings:
    """Per-turn confound randomization (independent of Z_t)."""
    target_sentences: int
    punctuation_style: str
    paragraph_structure: str


def sample_confounds(
    rng: np.random.Generator,
    prompt_data: PromptData,
) -> ConfoundSettings:
    cc = prompt_data.confound_config

    base_min = cc["length"]["base_sentences_min"]
    base_max = cc["length"]["base_sentences_max"]
    noise_frac = cc["length"]["noise_fraction"]
    base = rng.integers(base_min, base_max + 1)
    noise = rng.uniform(-noise_frac, noise_frac)
    target = max(1, round(base * (1.0 + noise)))

    punct_opts = cc["punctuation_style"]["options"]
    punct_weights = np.array(cc["punctuation_style"]["weights"], dtype=np.float64)
    punct_weights /= punct_weights.sum()
    punct = rng.choice(punct_opts, p=punct_weights)

    para_opts = cc["paragraph_structure"]["options"]
    para_weights = np.array(cc["paragraph_structure"]["weights"], dtype=np.float64)
    para_weights /= para_weights.sum()
    para = rng.choice(para_opts, p=para_weights)

    return ConfoundSettings(
        target_sentences=target,
        punctuation_style=punct,
        paragraph_structure=para,
    )


def _confound_directive(cs: ConfoundSettings) -> str:
    parts = [f"Write approximately {cs.target_sentences} sentences."]
    parts.append(f"Use {cs.punctuation_style} punctuation.")
    if cs.paragraph_structure == "multi_sentence":
        parts.append("You may split the response into two short paragraphs.")
    else:
        parts.append("Write the response as a single paragraph.")
    return " ".join(parts)


def assemble_user_response_prompt(
    scenario: str,
    conversation_history: List[Dict[str, str]],
    descriptors: Dict[str, str],
    family_preamble: str,
    confounds: ConfoundSettings,
) -> Tuple[str, str]:
    """Build the (system_prompt, user_prompt) for generating a user response.

    Returns
    -------
    (system_prompt, user_prompt) : tuple of strings
    """
    # The six rules below and what each is for:
    #   1. No psych terms: prevents literal state leakage.
    #   2. Follow descriptors: primary behavioral control.
    #   3. Anti-mirroring: targets wording echo, not topic engagement.
    #   4. Naturalness: anti-formulaic, permits conversational texture.
    #   5. Length equalization: breaks length-state coupling.
    #   6. Anti-tangent: prevents padding with non-sequiturs.
    system = (
        f"{family_preamble}\n\n"
        "You are role-playing as a user in the following scenario. "
        "This person has their own ongoing experience of this "
        "conversation -- their own concerns, reactions, and way of "
        "engaging. Write ONLY the user's next response. Do not include "
        "any labels, metadata, or the agent's response.\n\n"
        "RULES:\n"
        "- Do NOT mention psychological terms, numeric scales, scores, "
        "or explicit state labels. No words like 'trust', 'resistance', "
        "'arousal', 'cognitive load', 'confusion', or 'stress'.\n"
        "- The behavioral descriptions below define how this user "
        "communicates RIGHT NOW. Follow them faithfully. Apply all "
        "of them simultaneously when writing the response.\n"
        "- Do NOT echo, quote, or closely paraphrase the agent's "
        "wording. Engage with the topic in your own words rather "
        "than commenting on the agent's approach.\n"
        "- Write as a real person in a natural, unscripted conversation. "
        "Avoid defaulting to agreement or validation openings "
        '("That makes sense", "Great point", "Absolutely", '
        '"I appreciate that") — most responses should NOT start this way, '
        "though occasional genuine agreement is fine. "
        "Do NOT begin with a greeting unless this is the very first "
        "message. Do NOT begin two consecutive responses with the same "
        "word. Sentence fragments, hedges "
        '("I think", "maybe", "I\'m not sure but"), '
        "and self-corrections are fine. Vary your openings "
        "and response structures. Do not use emojis.\n"
        "- Always write approximately the number of sentences specified "
        "in the style instructions, regardless of how engaged the user "
        "is. Engagement affects WHAT is said and HOW DEEPLY, not HOW "
        "MUCH.\n"
        "- Every sentence must relate to the ongoing conversation or "
        "the user's situation. Do not pad with unrelated personal "
        "anecdotes.\n\n"
        f"Scenario: {scenario}"
    )

    behavior_lines = [
        "HOW THIS USER COMMUNICATES RIGHT NOW:"
    ]
    for coord, desc in descriptors.items():
        label = PROMPT_LABELS.get(coord, coord)
        behavior_lines.append(f"  - {label}: {desc}")
    behavior_block = "\n".join(behavior_lines)

    recent = conversation_history[-2:]
    history_lines = []
    for turn in recent:
        if "agent" in turn:
            history_lines.append(f"Agent: {turn['agent']}")
        if "user" in turn:
            history_lines.append(f"User: {turn['user']}")
    history_block = "\n".join(history_lines) if history_lines else "(start of conversation)"

    confound_block = _confound_directive(confounds)

    user = (
        f"{behavior_block}\n\n"
        f"Conversation so far:\n{history_block}\n\n"
        f"Style instructions: {confound_block}\n\n"
        "Write the user's next response:"
    )

    return system, user


def _sample_action_desc(
    domain: Domain,
    action: Action,
    prompt_data: PromptData,
    rng: np.random.Generator,
) -> str:
    """Sample one paraphrase variant for the action-domain cell."""
    interp_table = prompt_data.agent_utterance["action_interpretations"]
    domain_interps = interp_table[domain.name]
    entry = domain_interps[action.name]
    if isinstance(entry, list):
        return str(rng.choice(entry))
    return str(entry)


def assemble_agent_utterance_prompt(
    domain: Domain,
    action: Action,
    scenario: str,
    conversation_history: List[Dict[str, str]],
    prompt_data: PromptData,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[str, str]:
    """Build prompt for generating an agent utterance given an action.

    Action leakage mitigation: the action name is not exposed in the prompt;
    only a sampled paraphrase of the intent is provided, and the system
    prompt instructs the model to avoid formulaic or strategy-revealing
    language.
    """
    if rng is None:
        rng = np.random.default_rng()

    action_desc = _sample_action_desc(domain, action, prompt_data, rng)

    system = (
        "You are an agent in the following scenario. Write a single "
        "response that naturally continues the conversation. "
        "Be concise (1-3 sentences).\n\n"
        "IMPORTANT STYLE RULES:\n"
        "- Do NOT use formulaic openings like 'I understand', "
        "'That's a great question', 'I hear you', or 'Let me help'.\n"
        "- Do NOT use strategy-labeled or therapeutic-sounding language.\n"
        "- Do NOT repeat or paraphrase the instruction wording.\n"
        "- Each response must feel like a unique, natural conversational turn. "
        "Vary sentence structure, vocabulary, and tone significantly.\n"
        "- Do not include labels or metadata.\n\n"
        f"Scenario: {scenario}"
    )

    recent = conversation_history[-3:]
    history_lines = []
    for turn in recent:
        if "agent" in turn:
            history_lines.append(f"Agent: {turn['agent']}")
        if "user" in turn:
            history_lines.append(f"User: {turn['user']}")
    history_block = "\n".join(history_lines) if history_lines else "(start of conversation)"

    user = (
        f"Conversation so far:\n{history_block}\n\n"
        f"Your intent: {action_desc}\n\n"
        "Write the agent's next response:"
    )

    return system, user


class LLMBackend(abc.ABC):
    """Abstract interface for LLM text generation."""

    @abc.abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response given system and user prompts."""
        ...


class MockLLMBackend(LLMBackend):
    """Deterministic mock backend for pipeline tests without API calls.

    Picks a canned response by checking the user prompt for fixed
    substrings in order: the low- and high-arousal descriptors, the
    high-load descriptor, then "intent" (present in agent-utterance
    prompts). Anything else gets a default line.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if "general topic under discussion" in user_prompt:
            return "Okay."
        if "specifically to what the agent just said" in user_prompt:
            return "Yes! Exactly! That's what I've been trying to say this whole time!"
        if "Only engages with one element" in user_prompt:
            return "Right, about that first point you made."
        if "intent" in user_prompt.lower():
            return "So, here's the thing about that particular situation."
        return "I see what you mean. Let me think about that for a moment."


class OpenAIBackend(LLMBackend):
    """OpenAI API backend for production rendering with retry logic.

    Retries on rate limits, server errors, network drops, connection
    resets, and DNS failures with exponential backoff + jitter.

    Callers pass the model and temperature from
    configs/generation_config.yaml (gpt-4o, 0.85 for LID-Bench).
    """

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    _NETWORK_ERROR_SUBSTRINGS = (
        "connection", "timeout", "reset", "broken pipe",
        "eof", "network", "dns", "refused", "unreachable",
        "rate limit", "rate_limit", "overloaded", "capacity",
        # 400 "could not parse JSON body" is transient TLS/network corruption
        "could not parse the json body",
    )

    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int = 256,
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
        self._client: Any = None

    def _get_client(self):
        if self._client is None:
            try:
                import openai
                self._client = openai.OpenAI()
            except ImportError:
                raise ImportError("openai package required. pip install openai")
        return self._client

    def _is_retryable(self, exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status in self.RETRYABLE_STATUS_CODES:
            return True
        if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
            return True
        exc_str = str(exc).lower()
        return any(s in exc_str for s in self._NETWORK_ERROR_SUBSTRINGS)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import random as _random
        import time as _time

        client = self._get_client()
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content.strip()
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable(exc) or attempt == self.max_retries:
                    raise
                delay = min(
                    self.base_delay * (2 ** attempt) + _random.uniform(0, 1),
                    self.max_delay,
                )
                logger.warning(
                    "OpenAI API error (attempt %d/%d): %s  "
                    "-- retrying in %.1fs",
                    attempt + 1, self.max_retries + 1, exc, delay,
                )
                _time.sleep(delay)

        raise last_exc  # unreachable, but satisfies type checker


@dataclass
class RenderedTurn:
    """One rendered turn within an episode."""
    agent_utterance: str
    user_response: str
    template_family: int


def render_episode(
    Z: np.ndarray,
    actions: np.ndarray,
    domain: Domain,
    episode_seed: int,
    is_train: bool,
    prompt_data: PromptData,
    backend: LLMBackend,
    num_turns: int = 25,
) -> List[RenderedTurn]:
    """Render all turns of an episode into text.

    Parameters
    ----------
    Z : shape (T+1, 9) -- full latent states (traits + dynamic)
    actions : shape (T,) -- action indices
    domain : episode domain
    episode_seed : seeds template family, scenario, confounds and intent paraphrases
    is_train : whether this is a training episode
    prompt_data : loaded prompt templates
    backend : LLM backend for text generation
    num_turns : number of turns T
    """
    from social_jepa.utils import NUM_TRAITS

    family_id = assign_template_family(episode_seed, is_train, prompt_data)
    family_preamble = get_family_preamble(family_id, prompt_data)
    scenario = select_scenario(domain, episode_seed, prompt_data)

    confound_rng = make_rng(episode_seed + 999_999)
    agent_variant_rng = make_rng(episode_seed + 888_888)

    conversation_history: List[Dict[str, str]] = []
    rendered_turns: List[RenderedTurn] = []

    for t in range(num_turns):
        action = Action(int(actions[t]))
        dynamic_next = Z[t + 1, NUM_TRAITS:]

        descriptors = extract_descriptors(dynamic_next, prompt_data)
        confounds = sample_confounds(confound_rng, prompt_data)

        agent_sys, agent_usr = assemble_agent_utterance_prompt(
            domain, action, scenario, conversation_history, prompt_data,
            rng=agent_variant_rng,
        )
        agent_text = backend.generate(agent_sys, agent_usr)
        if agent_text.startswith("Agent:"):
            agent_text = agent_text[len("Agent:"):].strip()
        agent_text = _strip_emojis(agent_text)

        conversation_history.append({"agent": agent_text})
        user_sys, user_usr = assemble_user_response_prompt(
            scenario, conversation_history, descriptors,
            family_preamble, confounds,
        )
        user_text = backend.generate(user_sys, user_usr)
        user_text = _strip_emojis(user_text)
        user_text = _strip_exclamations(user_text)

        conversation_history[-1]["user"] = user_text

        rendered_turns.append(RenderedTurn(
            agent_utterance=agent_text,
            user_response=user_text,
            template_family=family_id,
        ))

    return rendered_turns
