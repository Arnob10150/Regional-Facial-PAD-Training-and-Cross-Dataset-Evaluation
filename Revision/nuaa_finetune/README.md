# End-to-end RegionalPAD on NUAA (Tables 3 and 4)

Run from this folder. Set `ARRAY_CACHE` to change the cache location; the default is the system temp folder.

1. `python ../fetch_nuaa.py`: downloads the NUAA archive. The images are not redistributed.
2. `python cv_variants.py plain cv_plain.json`, then `python analyze_cv.py cv_plain.json`: three-fold cross-validation inside training IDs 1-9. It fixed the score (the unweighted mean of the seven regional heads) and the threshold rules.
3. `python final_seed.py plain <seed>` for seeds 2026-2030, with `VAL_IDS=4,5` or `VAL_IDS=6,7` (seeds 2026-2028) for the other partitions.
4. `python final_eval2.py`: builds `final_comparison_v3.csv`, the numbers in Tables 3 and 4.

`scores/` holds the saved validation and test scores of every run, so step 4 reproduces the tables without retraining.
`transductive.py` holds the threshold rules. Every rule is applied to the baselines too.
