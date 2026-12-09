# Leakage report

**PASS: no leakage found**

| check | result |
|---|---|
| ID overlap: jd_ids | 0 |
| ID overlap: resume_ids | 0 |
| ID overlap: pair_ids | 0 |
| ID overlap: train_pairs_using_held_out_jd | 0 |
| ID overlap: train_pairs_using_held_out_resume | 0 |
| Split integrity: jd_in_two_splits | 0 |
| Split integrity: resume_in_two_splits | 0 |
| Split integrity: resume_target_jd_in_other_split | 0 |
| Split integrity: pair_mixes_sides | 0 |
| Lexical Jaccard >= 0.8 (n=111) | 0 flagged, max 0.452 |
| Median nearest-train Jaccard, jds: held-out vs train-to-train control | 0.0311 vs 0.0441 |
| Median nearest-train Jaccard, resumes: held-out vs train-to-train control | 0.2201 vs 0.254 |
| Embedding cosine >= 0.95 (n=111) | 0 flagged, max 0.888 |
