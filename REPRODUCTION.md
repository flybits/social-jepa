# Reproducing the paper

This file maps each table and figure of the paper to the command that produces its numbers and
the output field that holds them. Set up the environment and data first ([README.md](README.md)).

Unless a table says otherwise, paper numbers are the mean ± population std (ddof = 0) over the
five canonical seeds (42, 7, 322, 456, 789). Unless a row says otherwise, each command runs one
seed; average the named field across seeds.

## Conventions

Run every command from the repository root, after setting:

```bash
P="--data-dir data/lid1k_v1"
```

| Symbol | Meaning |
|---|---|
| `$P` | The data directory flag |
| `<run>` | A Social-JEPA run directory, containing `checkpoints/ds64_frozenenc/` |
| `<ab>` | A Finetuned-Rep or ReconWM run directory, containing `checkpoints/finetuned_rep_frozen/` or `checkpoints/recon_wm_frozen/` |
| `<gw>` | A GenWM checkpoint directory (`model.pt` and the tokenizer) |
| `SJ.pt` | `<run>/checkpoints/ds64_frozenenc/social_jepa_best_encoding_r2.pt` |
| `FR.pt`, `RW.pt` | `<ab>/checkpoints/finetuned_rep_frozen/best_encoding_r2.pt`, `<ab>/checkpoints/recon_wm_frozen/best_encoding_r2.pt` |
| `<m>` | `openai-community/gpt2`, `facebook/opt-125m` or `facebook/opt-350m` |
| `<model>` | A model's name in output paths: the last part of `<m>` for GenWM (`gpt2`, `opt-125m`, `opt-350m`), and the `--model` value with `/` replaced by `_` for the LLM baseline |
| `{a, b}` | Run the command once per value |

`<N>` is a seed, `<cfg>` a config name and `<tag>` a run tag of your choice; `<timestamp>` is
written by the script.

- **Splits.** `eval_multistep.py`, `run_baselines.py`, `eval_t2.py` and `eval_t2_baselines.py`
  default to `id_val`. The paper reports ID-test, so pass the split flags shown below.
- **Probe α.** Probes on the representation-predictive methods use α = 100, and probes on GenWM
  use α = 10,000 (Appendix H, Table 22), with three exceptions:
  - GPT-2's internal probe is read at α = 1,000 (Table 8 and the ID-test row of Table 24).
  - The shift columns of Table 24 use, for each seed, the α with the best internal-probe
    encoding R² on ID-test.
  - GenWM's shift rows in Table 23, FrozenRep+Dyn and the KODIS probes are fit with `RidgeCV`
    (5-fold cross-validation on the training data). For GenWM GPT-2 it selects α = 1,000 on all
    five seeds.
- **T3 seeds** are derived from Python string hashes. The paper's T3 runs did not pin them: the
  random and oracle agents, which do not depend on the model, score differently across runs of the
  same seed. T3 numbers therefore reproduce statistically, not to the digit. Set
  `PYTHONHASHSEED=0` to make your own runs repeatable.

## The two main commands

**MS(cfg)**, the representation-predictive evaluation (T1, OOD, per-coordinate, per-domain, α sweep,
cosine similarity):

```bash
python scripts/eval_multistep.py $P --run-dir <run> --configs <cfg> \
    --per-alpha-checkpoints --eval-split id_test --ood-splits
```

`--per-alpha-checkpoints` evaluates each probe α with its own checkpoint
(`best_r2_alpha_<α>` or `best_k1_alpha_<α>`), as in the paper. Without it, every α uses
`best_encoding_r2`. A bare `--ood-splits` evaluates all five paired OOD splits. The output is
`data/lid1k_v1/runs/<timestamp>_eval_<cfg>_ood/multistep_eval.json`.
`<cfg>` is `ds64_frozenenc` (Social-JEPA), `finetuned_rep_frozen` or `recon_wm_frozen`; pass
`--run-dir <ab>` for the last two.

**GW(m)**, GenWM training and evaluation:

```bash
python scripts/run_baselines.py $P --include-genwm --genwm-model <m> --genwm-epochs 3 \
    --genwm-max-length 512 --genwm-internal-probe --eval-split id_test --seed <N> \
    [--genwm-checkpoint <gw>]
```

The paper fine-tuned GenWM with a 512-token sequence limit
([KNOWN_ISSUES.md](KNOWN_ISSUES.md)). The default is 768. `--genwm-checkpoint` evaluates an existing checkpoint
instead of training. Training writes the
checkpoint to `data/lid1k_v1/runs/genwm_ckpt_<model>_seed<N>/`; pass that directory as `<gw>`.
The output is
`data/lid1k_v1/runs/<timestamp>_<model>_ep3_seed<N>/baseline_results.json`, with the text-decoded
results under `genwm_detailed`, the internal probe under `genwm_internal` and the OOD results
under `ood`.

## Tables

| Table | Command | Where the numbers are |
|---|---|---|
| 1 Desiderata | none (literature comparison) | |
| 2 T1 multi-step prediction | Social-JEPA, Finetuned-Rep, ReconWM: MS(cfg) | `id.<cfg>.encoding_r2.alpha_100.0`, `id.<cfg>.multistep_r2.alpha_100.0` |
| | GenWM: GW(m) | `genwm_detailed.encoding_r2`, `genwm_detailed.multistep_r2`, at `alpha_10000.0` |
| | OracleEnc+Dyn, MeanReversion, ActionOnly, TF-IDF+Ridge, FrozenRep+Dyn (single run): `python scripts/eval_baselines_ood.py $P --include-frozen` | `baselines_ood_results.json`, `id_test`: `"OracleEnc+Dyn (k=N)"` and `"MeanReversion (k=N)"` for k = 1–5; `ActionOnly`, `TF-IDF+Ridge`, `FrozenRep+Dyn` |
| | Zero-shot LLM (needs `ANTHROPIC_API_KEY`): `python scripts/eval_llm_baseline.py $P --mode t1 t2 --split id_test --n-samples 1000 --seed 42` | `llm_results_<model>_id_test.json`, `t1.r2_per_coord.mean` |
| 3 T3 planning | `PYTHONHASHSEED=0 python scripts/eval_t3.py $P --checkpoint {SJ.pt, FR.pt, RW.pt} --alpha 100 --reward {cooperative, adversarial} --run-tag <tag>` | `t3_results_<tag>_<reward>.json`, `metrics.social_jepa_cem.normalized_improvement`; the behavior-policy row is `metrics.behavior_policy.normalized_improvement` from the SJ.pt runs. The GenWM row follows from Table 4's CEM cost |
| 4 Efficiency | `python scripts/eval_efficiency.py $P --checkpoint SJ.pt --genwm-checkpoint <gw> --genwm-model <m> --run-tag {gpt2, opt125m, opt350m}` | `efficiency_results_<tag>.json`. The GenWM CEM step (`genwm.theoretical_cem_ms`) is extrapolated, not timed |
| 5 Action-effect coefficients | specification | `configs/defaults.yaml`, `action_coefficients` |
| 6 Domain equilibria | specification | `configs/defaults.yaml`, `domain_equilibria` |
| 7 Quality gates | G1–G6: `run_all_gates` in `social_jepa/quality_gates.py`, run at the end of the build (`extend_id_train.py`) | `qa_report.json` (ships with LID-Bench) |
| | Signal probe (0.239, ID-val): `python scripts/supervised_control.py $P`; fine-tuned encoder (0.242): add `--finetune` | `supervised_control_results.json`: `methods["FrozenRoBERTa+Ridge"].best_mean_r2`, `methods.Supervised_finetuned.best_mean_r2` |
| | TF-IDF probe (0.112, ID-val): `check_signal_gate` in `social_jepa/quality_gates.py`, fit on ID-train user responses and scored on ID-val against Z_{t+1}. No script calls it | the returned `measured` |
| 8 Bottleneck decomposition | Social-JEPA row: as Table 2. GenWM: GW(m) | text-decoded: `genwm_detailed.multistep_r2.alpha_10000.0`; internal: `genwm_internal.multistep_r2` at `alpha_1000.0` (GPT-2) or `alpha_10000.0` (OPT). "Signal lost" is computed from these |
| 9 T2 counterfactual | Social-JEPA, Finetuned-Rep, ReconWM: `python scripts/eval_t2.py $P --seed <N> --config <cfg> --checkpoint {SJ.pt, FR.pt, RW.pt} --split id_test`. For Finetuned-Rep and ReconWM seeds 7 and 456, the checkpoint was `best_k1_alpha_10000.0.pt` | `t2_results_seed<N>[_<cfg>].json`, `results.alpha_100.0` |
| | GenWM: `python scripts/eval_t2_genwm.py $P --genwm-checkpoint <gw> --genwm-model <m> --seed <N>` | `genwm_t2_<model>_seed<N>_id_test.json`, `results_by_alpha["10000.0"]` |
| | OracleEnc+Dyn, ActionOnly, MeanReversion: `python scripts/eval_t2_baselines.py $P --split id_test` | `t2_baseline_results_id_test.json` |
| | Zero-shot LLM: the Table 2 run | `t2` |
| 10 T2 α sensitivity | as Table 9 | every `results.alpha_*` |
| 11 Per-coordinate | as Table 2 | the per-coordinate entries of the Table 2 fields |
| 12 Per-domain | as Table 2 | `id.<cfg>.per_domain`; GenWM `genwm_detailed.per_domain` |
| 13 Probe α sweep | as Table 2 | every `alpha_*` key; each Social-JEPA α is its own checkpoint |
| 14 Cosine similarity | as Table 2 | `id.<cfg>.embedding_space`; GenWM `genwm_detailed.embedding_space` |
| 15 Effective rank | `python scripts/eval_collapse.py $P --jepa-checkpoint SJ.pt --finetuned-rep-checkpoint FR.pt --reconwm-checkpoint RW.pt` (one checkpoint per method: Social-JEPA seed 322, Finetuned-Rep and ReconWM seed 42) | `collapse_diagnostics.json`. The random encoder's projection is initialized without a seed, so its row varies slightly between runs |
| 16 250 random rewards | `PYTHONHASHSEED=0 python scripts/run_t3_random_rewards.py $P --sjepa-checkpoint SJ.pt --finetuned-rep-checkpoint FR.pt --model-seed <N>`: 50 reward vectors per model seed, × 5 seeds | `t3_random_reward_manifest_seed<N>.json`, `t3_results_seed<N>_{sjepa,finetuned_rep}_rw<XX>_custom.json` |
| 17 d_s ablation (3 seeds) | Train: `python scripts/train_experiment.py $P --configs ds32_frozenenc ds128_frozenenc ds256_frozenenc --seed {42, 789, 7} --epochs 50 --K 5 --eval-every 2 --r2-patience 10`. Evaluate: MS(dsXX_frozenenc), one config per call, without `--ood-splits` | as Table 2 |
| 18 K ablation | Train: `python scripts/train_experiment.py $P --configs ds64_frozenenc --K {1, 3, 7} --seed <N> --epochs 50 --eval-every 2 --r2-patience 10`. Evaluate: MS(ds64_frozenenc) on each run, without `--ood-splits`. The K = 5 row is Table 2's Social-JEPA | as Table 2 |
| 19 Social-JEPA hyperparameters | specification | `scripts/train_experiment.py` (`ds64_frozenenc`), `social_jepa/trainer.py` (`TrainConfig`), `social_jepa/dataset.py` (history truncation) |
| 20 GenWM hyperparameters | specification | `scripts/run_baselines.py`, `GenWMBaseline` in `social_jepa/baselines.py` |
| 21 Baseline hyperparameters | specification | `scripts/train_ablation_baselines.py`, `social_jepa/model.py`, `social_jepa/baselines.py` |
| 22 Evaluation and planning | specification | `RIDGE_ALPHAS` in `scripts/eval_multistep.py`; `T3Config` in `social_jepa/planning.py` |
| 23 OOD, deployable methods | Social-JEPA, Finetuned-Rep: MS(cfg). GenWM: GW(m) | Shift rows: `ood.<cfg>.ood_paired_<shift>.multistep_r2.alpha_100.0`; GenWM `ood` (the `RidgeCV` probe). ID-test row: as Table 2 |
| 24 OOD, internal probes | GW(m) | Shift columns: `genwm_internal.ood` (`<split>_k1`, `<split>_k5`). ID-test row: `genwm_internal.multistep_r2` at α = 1,000 (GPT-2) or 10,000 (OPT) |
| 25 OOD per coordinate | MS(ds64_frozenenc) | the per-coordinate entries of the `ood` fields; the ID-test row from `id.ds64_frozenenc` |
| 26 OOD structural controls | `python scripts/eval_baselines_ood.py $P --include-frozen` | `baselines_ood_results.json` |
| 27 KODIS trait recovery | Once: `python scripts/prepare_kodis.py` (see `KODIS_NOTICE.md`). Then per seed: `python scripts/eval_kodis.py --kodis-data data/KODIS/kodis_negotiations.parquet --checkpoint SJ.pt --output kodis_results_seed<N>.json` | `trait_recovery.{social_jepa, roberta_backbone, simcse}.<trait>.delta_r2` |
| 28 KODIS turn depth (3 seeds) | as Table 27, plus `--turn-depth --skip-simcse` and `--output kodis_turndepth_seed<N>.json`, seeds 7, 322, 456 | `turn_depth.strata.{early, late}.social_jepa.<trait>.delta_r2` |
| 29 KODIS bottleneck | `python scripts/eval_genwm_kodis_bottleneck.py --kodis-data data/KODIS/kodis_negotiations.parquet --genwm-checkpoint <gw> --genwm-model <m> --output <file>.json`. Checkpoint seeds: GPT-2 42, 7, 322, 789; OPT-125M 42, 456, 7, 789; OPT-350M 322, 456, 7, 789 | `bottleneck_gap_per_trait.<trait>.gap` |

## Figures

`scripts/generate_paper_figures.py` draws Figures 3–8 into `figures/`. Their values are
hardcoded, transcribed from the outputs above. Figures 1 and 2 are drawings.

| Figure | Function | Data |
|---|---|---|
| 3 Multi-step forecast and bottleneck | `fig_multistep_decay` | Tables 2 and 8 |
| 4 OOD robustness | `fig_ood_heatmap` | Table 23 |
| 5 Probe α sweep | `fig_alpha_tradeoff` | Table 13 |
| 6 Effective rank | `fig_collapse_rank` | Table 15 |
| 7 Planning horizon and cost | `fig_planning_efficiency` | (a) seed 42, cooperative reward: `PYTHONHASHSEED=0 python scripts/eval_t3.py $P --checkpoint {SJ.pt, FR.pt} --alpha 100 --reward cooperative --horizon {5, 10, 15, 20} --run-tag <tag>`, field `metrics.social_jepa_cem.normalized_improvement`. (b) Table 4 |
| 8 KODIS trait recovery | `fig_kodis_selectivity` | Table 27 |

## Numbers no released script computes

- Table 7: the signal probe on ID-test (0.235), the single-response RoBERTa probe (0.121) and the
  G5 indirect floor (0.234).
- Table 8: the "signal lost" column.
- Table 9: the marginal-sign baseline.
- Table 16: the summary statistics over the 250 reward vectors.
- Table 29: the averages across traits and families.
- Figure 3: the 3.9× ratio in (a) and the signal-lost labels in (b).
- Every cross-seed mean ± std.

## Training from scratch

| Method | Command (one seed) |
|---|---|
| Social-JEPA | `python scripts/train_experiment.py $P --configs ds64_frozenenc --epochs 50 --K 5 --eval-every 2 --r2-patience 10 --seed <N>` |
| Finetuned-Rep | `python scripts/train_ablation_baselines.py $P --configs finetuned_rep_frozen --seed <N>` |
| ReconWM | `python scripts/train_ablation_baselines.py $P --configs recon_wm_frozen --batch-size 8 --seed <N>` |
| GenWM | GW(m) without `--genwm-checkpoint` |

The hyperparameters are in Appendix L.

Scripts with a `--device` flag accept `auto`, `cpu`, `cuda` or `mps`. `auto` selects CUDA when it is
available and CPU otherwise. It never selects MPS; pass `--device mps` to use Apple Silicon.

## Compute

All experiments ran on NVIDIA RTX 4090 GPUs.

| Method | Training GPU-hours per seed |
|---|---|
| Social-JEPA (50 epochs, K = 5, d_s = 64) | 12.4 |
| Finetuned-Rep | 2.6 |
| ReconWM | 5.1 |
| GenWM GPT-2 (3 epochs) | ~2 |
| GenWM OPT-125M (3 epochs) | ~2 |
| GenWM OPT-350M (3 epochs) | ~5 |

Evaluating one Social-JEPA, Finetuned-Rep or ReconWM checkpoint takes minutes. GenWM evaluation is
slower, because each rollout step generates text: the full GenWM command for GPT-2 took about
26 hours on one RTX 4090.
