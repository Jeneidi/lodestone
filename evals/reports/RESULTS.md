# How well did Lodestone retrieve the source paragraph?

On 1,000 SQuAD validation questions, fixed-chunk hybrid search found the source in the top five 971 times. That was 23 more hits than BM25 and 44 more than dense retrieval. Reranking hybrid results raised the count to 990. Median latency rose from 8.94 ms to 123.05 ms, **13.76×** using unrounded times.

## Six pipelines

Brackets show 95% bootstrap confidence intervals grouped by article. Latencies are per question.

| Pipeline | Recall@5 | nDCG@5 | MRR | Median latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| `hybrid_rrf_fixed_rerank` | 99.0% [98.3%, 99.6%] | 0.965 [0.956, 0.974] | 0.957 [0.946, 0.967] | 123.05 ms | 292.83 ms |
| `hybrid_rrf_fixed` | 97.1% [95.8%, 98.2%] | 0.901 [0.882, 0.919] | 0.880 [0.858, 0.900] | 8.94 ms | 18.32 ms |
| `hybrid_rrf_sentwin` | 96.4% [95.1%, 97.5%] | 0.894 [0.876, 0.911] | 0.873 [0.853, 0.894] | 9.04 ms | 16.19 ms |
| `bm25_fixed` | 94.8% [92.7%, 96.5%] | 0.885 [0.861, 0.906] | 0.867 [0.842, 0.889] | 0.10 ms | 0.63 ms |
| `dense_fixed` | 92.7% [90.9%, 94.3%] | 0.840 [0.817, 0.863] | 0.815 [0.789, 0.840] | 8.63 ms | 20.93 ms |
| `bm25_rm3_fixed` | 89.8% [87.5%, 92.0%] | 0.740 [0.714, 0.766] | 0.694 [0.666, 0.721] | 0.58 ms | 1.08 ms |

BM25 matches words. Dense search compares embeddings. Hybrid combines the two rankings with reciprocal rank fusion (RRF). Fixed chunks hold up to 200 words with 40 words of overlap. Sentence windows (`sentwin`) span up to three sentences and advance by two. RM3 adds terms from an initial search. Here it lowered BM25 Recall@5 from 94.8% to 89.8%.

## Paired differences

Each row subtracts the named pipeline from `hybrid_rrf_fixed` on the same questions. Positive differences favor fixed hybrid. Recall differences are in percentage points. Intervals group by article. The last column reports the separate two-sided permutation tests from the file, grouped by paragraph (10,000 permutations).

| Compared with | Recall@5 difference (points) | nDCG@5 difference | nDCG@5 p (paragraph) |
| --- | --- | --- | --- |
| `hybrid_rrf_fixed_rerank` | -1.90 [-3.09, -0.80] | -0.0639 [-0.0804, -0.0496] | 0.0001 |
| `hybrid_rrf_sentwin` | +0.70 [-0.40, +1.80] | +0.0074 [-0.0051, +0.0203] | 0.1810 |
| `bm25_fixed` | +2.30 [+0.80, +4.00] | +0.0159 [+0.0022, +0.0307] | 0.0162 |
| `dense_fixed` | +4.40 [+2.79, +6.09] | +0.0613 [+0.0468, +0.0761] | 0.0001 |
| `bm25_rm3_fixed` | +7.30 [+5.19, +9.47] | +0.1611 [+0.1397, +0.1822] | 0.0001 |

Both intervals exclude zero for hybrid against BM25 and against dense search. The two hybrid chunking methods are **not distinguishable** on either measure. The negative differences in the reranking row favor reranking.

For a direct comparison, BM25 minus dense was **+0.0454 [+0.0212, +0.0694]** on nDCG@5. The Recall@5 difference was **+2.10 [-0.30, +4.30]** percentage points. Only the ranking difference was distinguishable.

## How to read the numbers

- **Sample.** Seed 42 selected one question from each of 1,000 distinct paragraphs. Each of the 48 articles contributed 20 or 21 questions. Each question has one labeled source. Other valid paragraphs get no credit.
- **Scoring.** Keep the first occurrence of each paragraph in the returned chunks. Recall@5 gives one point if the source ranks first through fifth. nDCG@5 gives it `1 / log2(rank + 1)` and gives zero for a miss. MRR averages reciprocal ranks over the returned list, with zero for a miss. With one source, MAP equals MRR.
- **Intervals.** Use the article column of [results.json](results.json) to group the saved ranks. Draw 48 whole articles with replacement 2,000 times (seed 42). Average over questions in each draw and take the 2.5th and 97.5th percentiles. For a comparison, first subtract the two scores for each question. The file's `article_ci` fields use this method. Its `ci_lo` and `ci_hi` fields resample paragraphs. Each interval covers one comparison without adjustment for multiple tests.
- **Scope.** Ordinary search returned up to ten chunks. Reranking scored up to 30 candidates and kept five. The gain includes the larger candidate pool. The models were all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2. One timed run on a busy Mac used MPS. The intervals describe sampling uncertainty. They say nothing about run-to-run timing variation or answer quality.

[Compare all 12 ablation configurations](ABLATION.md)
