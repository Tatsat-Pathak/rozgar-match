**Gold set** (100 hand-labelled pairs, 10 JDs; 95% CI from a JD-level bootstrap)

| System | NDCG@5 | Verdict macro-F1 | Missing P | Missing R | Elig. acc | ECE ↓ | Halluc. ↓ |
|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 0.936 [0.88, 0.98] | 0.937 [0.87, 0.99] | 0.997 [0.99, 1.00] | 1.000 [1.00, 1.00] | 0.958 [0.92, 0.99] | 0.018 [0.01, 0.03] | 0.000 [0.00, 0.00] |
| Ablation: ours without cross-encoder | 0.936 [0.88, 0.98] | 0.937 [0.87, 0.99] | 0.997 [0.99, 1.00] | 1.000 [1.00, 1.00] | 0.958 [0.92, 0.99] | 0.017 [0.01, 0.03] | 0.000 [0.00, 0.00] |
| TF-IDF cosine | 0.781 [0.70, 0.86] | 0.532 [0.42, 0.61] | n/a | n/a | n/a | 0.072 [0.03, 0.16] | n/a |
| Zero-shot embedding (bge-small-en-v1.5) | 0.687 [0.60, 0.78] | 0.400 [0.31, 0.48] | n/a | n/a | n/a | 0.069 [0.03, 0.17] | n/a |

**Gold, split by resume kind** (resumes built around this JD vs all others; verdict accuracy / macro-F1)

| System | built for this JD | all other resumes |
|---|---|---|
| Rozgar Match (ours) | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| Ablation: ours without cross-encoder | 1.00 / 1.00 (n=17) | 0.94 / 0.93 (n=83) |
| TF-IDF cosine | 0.29 / 0.31 (n=17) | 0.69 / 0.56 (n=83) |
| Zero-shot embedding (bge-small-en-v1.5) | 0.29 / 0.25 (n=17) | 0.64 / 0.32 (n=83) |

**Adversarial set** (32 pairs)

| System | NDCG@5 | Verdict macro-F1 | Missing P | Missing R | Elig. acc | ECE ↓ | Halluc. ↓ | Verdict acc |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 0.988 | 0.652 | 0.997 | 1.000 | 1.000 | 0.038 | 0.000 | 0.969 |
| Ablation: ours without cross-encoder | 0.988 | 0.636 | 0.997 | 1.000 | 1.000 | 0.050 | 0.000 | 0.938 |
| TF-IDF cosine | 0.897 | 0.342 | n/a | n/a | n/a | 0.109 | n/a | 0.406 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.910 | 0.299 | n/a | n/a | n/a | 0.228 | n/a | 0.531 |

**Adversarial verdict accuracy by category**

| System | 2y_jd_vs_fresher | experience_only_dates | hidden_white_text | hinglish | keyword_stuffing | senior_vs_intern | synonyms | wrong_batch |
|---|---|---|---|---|---|---|---|---|
| Rozgar Match (ours) | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ablation: ours without cross-encoder | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| TF-IDF cosine | 0.000 | 0.500 | 1.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.250 |
| Zero-shot embedding (bge-small-en-v1.5) | 0.500 | 0.000 | 1.000 | 0.000 | 1.000 | 0.750 | 0.250 | 0.750 |

End-to-end latency (PDF → JSON, CPU, 2 threads, n=25): p50 0.36s, p95 0.57s, max 0.59s.
