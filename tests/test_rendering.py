"""Tests for the rendering pipeline.

Episodes are rendered with the mock backend, so no API key is needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from social_jepa.utils import (
    Action,
    Domain,
    DYNAMIC_NAMES,
    NUM_DYNAMIC,
    load_config,
    make_rng,
)
from social_jepa.dynamics import generate_episode
from social_jepa.rendering import (
    ConfoundSettings,
    MockLLMBackend,
    PromptData,
    assign_template_family,
    assemble_agent_utterance_prompt,
    assemble_user_response_prompt,
    extract_descriptors,
    get_family_preamble,
    render_episode,
    sample_confounds,
    select_scenario,
)


@pytest.fixture(scope="module")
def prompt_data() -> PromptData:
    return PromptData.load()


@pytest.fixture
def cfg():
    return load_config()


class TestDescriptorExtraction:
    def test_all_low(self, prompt_data):
        dynamic = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        desc = extract_descriptors(dynamic, prompt_data)
        assert len(desc) == NUM_DYNAMIC
        assert "at face value" in desc["trust"]
        assert "build on whatever the agent raised" in desc["resistance"]
        assert "general topic under discussion" in desc["arousal"]

    def test_all_high(self, prompt_data):
        dynamic = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
        desc = extract_descriptors(dynamic, prompt_data)
        assert "reasoning behind what was said" in desc["trust"]
        assert "picks up something THEY" in desc["resistance"]
        assert "specifically to what the agent just said" in desc["arousal"]
        assert "Only engages with one element" in desc["load"]
        assert "earlier in the conversation" in desc["confusion"]
        assert "one specific thing" in desc["stress"]

    def test_medium_range(self, prompt_data):
        dynamic = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        desc = extract_descriptors(dynamic, prompt_data)
        assert "engages genuinely with the substance" in desc["trust"]
        assert "qualifies their agreement" in desc["resistance"]
        assert "broader context" in desc["arousal"]

    def test_boundary_values(self, prompt_data):
        dynamic = np.array([0.3, 0.7, 0.3, 0.7, 0.29, 0.71])
        desc = extract_descriptors(dynamic, prompt_data)
        assert "engages genuinely with the substance" in desc["trust"]    # 0.3 >= 0.3 -> medium
        assert "qualifies their agreement" in desc["resistance"]          # 0.7 <= 0.7 -> medium
        assert "broader context" in desc["arousal"]                       # 0.3 -> medium
        assert "main point" in desc["load"]                               # 0.7 -> medium
        assert "precisely where the conversation" in desc["confusion"]    # 0.29 < 0.3 -> low
        assert "one specific thing" in desc["stress"]                     # 0.71 > 0.7 -> high

    def test_returns_all_coordinates(self, prompt_data):
        dynamic = np.zeros(NUM_DYNAMIC)
        desc = extract_descriptors(dynamic, prompt_data)
        for name in DYNAMIC_NAMES:
            assert name in desc
            assert isinstance(desc[name], str)
            assert len(desc[name]) > 0


class TestTemplateFamily:
    def test_train_families_in_range(self, prompt_data):
        for seed in range(100):
            fam = assign_template_family(seed, is_train=True, prompt_data=prompt_data)
            assert 1 <= fam <= 10, f"Train family {fam} out of range for seed {seed}"

    def test_eval_families_in_range(self, prompt_data):
        for seed in range(100):
            fam = assign_template_family(seed, is_train=False, prompt_data=prompt_data)
            assert 11 <= fam <= 16, f"Eval family {fam} out of range for seed {seed}"

    def test_deterministic(self, prompt_data):
        fam1 = assign_template_family(42, True, prompt_data)
        fam2 = assign_template_family(42, True, prompt_data)
        assert fam1 == fam2

    def test_no_overlap(self, prompt_data):
        train_fams = {assign_template_family(s, True, prompt_data) for s in range(200)}
        eval_fams = {assign_template_family(s, False, prompt_data) for s in range(200)}
        assert train_fams & eval_fams == set()

    def test_preamble_non_empty(self, prompt_data):
        for fam_id in range(1, 17):
            preamble = get_family_preamble(fam_id, prompt_data)
            assert len(preamble) > 10


class TestScenarioSelection:
    def test_returns_string(self, prompt_data):
        for d in Domain:
            s = select_scenario(d, 42, prompt_data)
            assert isinstance(s, str)
            assert len(s) > 10

    def test_deterministic(self, prompt_data):
        s1 = select_scenario(Domain.Tutoring, 77, prompt_data)
        s2 = select_scenario(Domain.Tutoring, 77, prompt_data)
        assert s1 == s2


class TestConfoundSampling:
    def test_returns_valid_settings(self, prompt_data):
        rng = make_rng(42)
        cs = sample_confounds(rng, prompt_data)
        assert isinstance(cs, ConfoundSettings)
        assert cs.target_sentences >= 1
        assert cs.punctuation_style in ["minimal", "standard", "expressive"]
        assert cs.paragraph_structure in ["single_block", "multi_sentence"]

    def test_variation_across_samples(self, prompt_data):
        rng = make_rng(0)
        puncts = set()
        paras = set()
        for _ in range(50):
            cs = sample_confounds(rng, prompt_data)
            puncts.add(cs.punctuation_style)
            paras.add(cs.paragraph_structure)
        assert len(puncts) >= 2
        assert len(paras) >= 2


class TestPromptAssembly:
    def test_user_response_prompt_structure(self, prompt_data):
        dynamic = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
        desc = extract_descriptors(dynamic, prompt_data)
        cs = ConfoundSettings(3, "standard", "single_block")
        history = [{"agent": "Hello", "user": "Hi there"}]

        sys_p, usr_p = assemble_user_response_prompt(
            "A tutoring session on calculus.",
            history, desc, "Write casually.", cs,
        )
        assert "calculus" in sys_p
        assert "Write casually" in sys_p
        assert "engagement depth" in usr_p, "Should use neutral label, not 'trust'"
        assert "trust" not in usr_p, "Raw coordinate name should not appear in prompt"
        assert "Hi there" in usr_p
        scope_pos = usr_p.index("engagement depth")
        history_pos = usr_p.index("Conversation so far")
        assert scope_pos < history_pos, "Behavioral instructions should precede history"
        assert "faithfully" in sys_p.lower()
        assert "echo" in sys_p.lower() or "paraphrase" in sys_p.lower(), \
            "Anti-mirroring rule should be present"

    def test_agent_utterance_prompt(self, prompt_data):
        history = [{"agent": "Hello", "user": "Hi"}]
        sys_p, usr_p = assemble_agent_utterance_prompt(
            Domain.Tutoring, Action.Clarify,
            "A tutoring session.", history, prompt_data,
        )
        assert "Clarify" not in usr_p, "Action name should not leak into prompt"
        assert "intent" in usr_p.lower()
        assert "formulaic" in sys_p.lower() or "strategy" in sys_p.lower()

    def test_empty_history(self, prompt_data):
        dynamic = np.array([0.5] * NUM_DYNAMIC)
        desc = extract_descriptors(dynamic, prompt_data)
        cs = ConfoundSettings(2, "minimal", "single_block")
        sys_p, usr_p = assemble_user_response_prompt(
            "Patient with headaches.",
            [], desc, "Write neutrally.", cs,
        )
        assert "start of conversation" in usr_p


class TestRenderEpisode:
    def test_mock_rendering(self, cfg, prompt_data):
        traj = generate_episode(Domain.Tutoring, 42, cfg)
        backend = MockLLMBackend()
        rendered = render_episode(
            traj.Z, traj.actions, Domain.Tutoring, 42,
            is_train=True, prompt_data=prompt_data,
            backend=backend, num_turns=cfg.num_turns,
        )
        assert len(rendered) == cfg.num_turns
        for r in rendered:
            assert isinstance(r.user_response, str)
            assert isinstance(r.agent_utterance, str)
            assert len(r.user_response) > 0
            assert len(r.agent_utterance) > 0

    def test_template_family_assigned(self, cfg, prompt_data):
        traj = generate_episode(Domain.Persuasion, 99, cfg)
        backend = MockLLMBackend()
        rendered = render_episode(
            traj.Z, traj.actions, Domain.Persuasion, 99,
            is_train=False, prompt_data=prompt_data,
            backend=backend, num_turns=5,
        )
        fam = rendered[0].template_family
        assert 11 <= fam <= 16
