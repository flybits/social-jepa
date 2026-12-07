# KODIS data

The KODIS dialogue corpus (Hale et al., 2025) is not included in this repository. Its End-User
License Agreement prohibits redistribution by third parties (clause 2).

The repository includes the code that uses it: `scripts/prepare_kodis.py`, `social_jepa/kodis.py`,
`scripts/eval_kodis.py` and `scripts/eval_genwm_kodis_bottleneck.py`. Appendix Q of the paper
(KODIS Transfer Details) describes the experiments.

## Running the KODIS experiments

1. Request KODIS from its authors through the access form linked in the KODIS paper
   (https://aclanthology.org/2025.naacl-long.637/). It requires a signed EULA and is limited to
   non-commercial research.
2. Save `KODIS-EN.xlsx` as CSV at `data/KODIS/KODIS-EN.xlsx - Sheet1.csv` (the name a Google
   Sheets CSV download gives), or pass another path with `--input`.
3. Run `python scripts/prepare_kodis.py`. It writes `data/KODIS/kodis_negotiations.parquet`.
4. Pass that file to the evaluation scripts with `--kodis-data`.

Hale, J. A., Rakshit, S., Chawla, K., Brett, J. M., & Gratch, J. (2025). *KODIS: A Multicultural
Dispute Resolution Dialogue Corpus.* Proc. NAACL HLT 2025, pp. 12771–12785.
https://doi.org/10.18653/v1/2025.naacl-long.637
