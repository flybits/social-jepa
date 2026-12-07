# Known issues

This file lists the known issues in v1.0 of the LID-Bench dataset (`flybits/LID-Bench`) and in the
paper's GenWM runs. The label mismatch and the GenWM truncation were found after the paper was
finalized, so the paper does not describe them.

## Mismatched labels in part of ID-train

In 478 of the 2,500 `id_train` episodes (19%), the stored actions and oracle states differ on some
turns from the ones the dialogue text was rendered from. The text is correct. The stored action
and state columns are wrong in about 13% of `id_train` rows.

- **Cause.** When extending ID-train, the generation run rebuilt the earlier batches'
  trajectories without the coverage tracker that was active when their text was rendered
  (`scripts/extend_id_train.py`), so some rebuilt trajectories diverge from the rendered ones.
- **Which episodes.** Every affected episode has an `episode_id` starting with `id_ext_`,
  `id_ext2_`, `id_ext3_` or `id_ext_bal_`. The 550 `id_ext5_` episodes, `id_val`, `id_test` and
  every OOD split are unaffected.
- **Effect on the paper.** Every method trains on the same `id_train` rows and is evaluated on
  unaffected splits. The paper's results use the files as released.

## GenWM fine-tuning truncation

The paper's GenWM runs fine-tuned on sequences of at most 512 tokens, so the target response was
truncated when the dialogue history reached that limit. This release raises the limit to 768
tokens. The history takes at most 512 of them, and the remaining 256 are more than any response in
the training data needs. The option `--genwm-max-length 512` of `scripts/run_baselines.py` restores
the 512-token limit, and the GenWM fine-tuning command in `REPRODUCTION.md` uses it. Social-JEPA
and the other baselines do not use this code.

In the paper's shift tables, the GenWM cells at k = 5 score the rollout against the state one turn
past the horizon, as the paper's OOD appendix states. `run_baselines.py` reports that score and,
next to it, the aligned score (`(k=5, aligned)` and `_k5_aligned` in the output).

## Rendering artifacts

- **Doubled periods in Noise text.** Inserting a filler sentence leaves `..` behind in about 58% of
  Noise user turns and almost never elsewhere.
- **Malformed agent turns.** 78 agent utterances begin with `User:` and are written in the user's
  voice. 33 agent utterances, all for the Wait action, are empty. Together they are under 0.1% of
  turns.
- **Invented contact details.** The renderer wrote placeholder contact details into some turns:
  123 email addresses (105 at `example.com`) and 10 toll-free phone numbers such as
  1-800-555-1234. None was collected from people.
