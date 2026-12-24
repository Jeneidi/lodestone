# What changed when we varied retrieval, chunking and reranking?

Reranking improved Recall@5 and nDCG@5 for **all six** retriever and chunker pairs. The highest nDCG@5 came from reranked hybrid search with sentence windows (0.9675). Fixed chunks scored 0.9653. **The difference is not distinguishable**. The paired 95% interval for the gain includes zero.

## All 12 configurations

This separate run used the same 1,000 SQuAD validation questions, one per distinct paragraph across 48 articles. The [CSV](ablation.csv) supplies the means and medians. Its bounds and the [bar chart](ablation_ndcg.png) group by paragraph. The tables here use 95% intervals grouped by **article**, calculated from `ablation_ranks` in [results.json](results.json).

| Configuration | Recall@5 | nDCG@5 | MRR | Median latency |
| --- | --- | --- | --- | --- |
| `hybrid_rrf_sentwin+rerank` | 98.90% [98.20%, 99.50%] | 0.9675 [0.9586, 0.9755] | 0.9601 [0.9501, 0.9693] | 85.76 ms |
| `hybrid_rrf_fixed+rerank` | 99.00% [98.31%, 99.60%] | 0.9653 [0.9560, 0.9737] | 0.9567 [0.9459, 0.9668] | 119.07 ms |
| `dense_sentwin+rerank` | 97.60% [96.68%, 98.50%] | 0.9553 [0.9457, 0.9656] | 0.9482 [0.9371, 0.9596] | 79.12 ms |
| `dense_fixed+rerank` | 97.80% [96.71%, 98.70%] | 0.9546 [0.9429, 0.9651] | 0.9466 [0.9335, 0.9581] | 132.98 ms |
| `bm25_fixed+rerank` | 97.70% [96.31%, 98.89%] | 0.9545 [0.9388, 0.9678] | 0.9467 [0.9299, 0.9612] | 98.91 ms |
| `bm25_sentwin+rerank` | 96.80% [95.19%, 98.11%] | 0.9514 [0.9355, 0.9647] | 0.9456 [0.9298, 0.9595] | 59.01 ms |
| `hybrid_rrf_fixed` | 97.10% [95.80%, 98.21%] | 0.9013 [0.8816, 0.9189] | 0.8803 [0.8579, 0.9004] | 9.29 ms |
| `hybrid_rrf_sentwin` | 96.40% [95.12%, 97.51%] | 0.8940 [0.8759, 0.9113] | 0.8733 [0.8529, 0.8935] | 13.40 ms |
| `bm25_fixed` | 94.80% [92.71%, 96.50%] | 0.8854 [0.8615, 0.9055] | 0.8668 [0.8421, 0.8890] | 0.09 ms |
| `bm25_sentwin` | 93.30% [91.01%, 95.11%] | 0.8740 [0.8486, 0.8965] | 0.8561 [0.8291, 0.8803] | 0.20 ms |
| `dense_sentwin` | 93.50% [91.80%, 95.19%] | 0.8567 [0.8324, 0.8798] | 0.8329 [0.8051, 0.8593] | 11.80 ms |
| `dense_fixed` | 92.70% [90.91%, 94.32%] | 0.8400 [0.8167, 0.8631] | 0.8149 [0.7892, 0.8403] | 10.26 ms |

Fixed chunks contain up to 200 words with 40 words of overlap. Sentence windows (`sentwin`) cover up to three sentences and advance by two. With reranking, sentence windows had lower median latency for all three retrievers. Hybrid took 85.76 ms with sentence windows and 119.07 ms with fixed chunks. These are [single-run timings](latency_quality.png) on a busy Mac, separate from the [six-pipeline run](RESULTS.md).

## Which differences can we distinguish?

Pair the scores for each question, then resample whole articles 2,000 times with seed 42. A 95% interval that includes zero leaves the direction uncertain. It does not establish equivalence. These are individual comparisons without a multiple-testing correction. Recall differences are in percentage points.

### Sentence windows minus fixed chunks

| Retriever | Recall@5 difference (points) | nDCG@5 difference |
| --- | --- | --- |
| Hybrid | -0.70 [-1.80, +0.40] | -0.0074 [-0.0203, +0.0051] |
| BM25 | -1.50 [-2.51, -0.60] | -0.0114 [-0.0225, -0.0019] |
| Dense | +0.80 [-0.40, +2.00] | +0.0167 [+0.0039, +0.0302] |
| Hybrid + reranking | -0.10 [-0.70, +0.40] | +0.0022 [-0.0034, +0.0082] |
| BM25 + reranking | -0.90 [-1.70, -0.20] | -0.0031 [-0.0096, +0.0032] |
| Dense + reranking | -0.20 [-1.00, +0.60] | +0.0007 [-0.0082, +0.0093] |

Without reranking, fixed chunks scored higher on nDCG@5 for BM25 and lower for dense. Hybrid showed no clear difference. With reranking, **none of the three nDCG@5 differences is distinguishable**. Only BM25 showed a clear Recall@5 difference between chunkers, favoring fixed chunks both times.

### Changing the retriever

| Setting | Difference | Recall@5 difference (points) | nDCG@5 difference |
| --- | --- | --- | --- |
| fixed | Hybrid minus BM25 | +2.30 [+0.80, +4.00] | +0.0159 [+0.0022, +0.0307] |
| fixed | Hybrid minus dense | +4.40 [+2.79, +6.09] | +0.0613 [+0.0468, +0.0761] |
| fixed | BM25 minus dense | +2.10 [-0.30, +4.30] | +0.0454 [+0.0212, +0.0694] |
| sentwin | Hybrid minus BM25 | +3.10 [+1.50, +5.01] | +0.0200 [+0.0028, +0.0399] |
| sentwin | Hybrid minus dense | +2.90 [+1.30, +4.50] | +0.0372 [+0.0237, +0.0509] |
| sentwin | BM25 minus dense | -0.20 [-3.09, +2.40] | +0.0173 [-0.0098, +0.0430] |
| fixed+rerank | Hybrid minus BM25 | +1.30 [+0.50, +2.30] | +0.0108 [+0.0033, +0.0201] |
| fixed+rerank | Hybrid minus dense | +1.20 [+0.50, +2.11] | +0.0106 [+0.0037, +0.0196] |
| fixed+rerank | BM25 minus dense | -0.10 [-1.00, +0.80] | -0.0002 [-0.0089, +0.0084] |
| sentwin+rerank | Hybrid minus BM25 | +2.10 [+1.10, +3.29] | +0.0161 [+0.0081, +0.0258] |
| sentwin+rerank | Hybrid minus dense | +1.30 [+0.50, +2.20] | +0.0122 [+0.0049, +0.0205] |
| sentwin+rerank | BM25 minus dense | -0.80 [-2.20, +0.50] | -0.0039 [-0.0157, +0.0073] |

Hybrid beat each individual retriever on both measures in every matched setting. **BM25 and dense were indistinguishable on Recall@5 in all four settings.** Only fixed chunks without reranking separated them on nDCG@5, in favor of BM25.

### Adding reranking

| Configuration before reranking | Recall@5 difference (points) | nDCG@5 difference |
| --- | --- | --- |
| `bm25_fixed` | +2.90 [+1.79, +4.32] | +0.0691 [+0.0543, +0.0847] |
| `dense_fixed` | +5.10 [+3.70, +6.61] | +0.1146 [+0.0962, +0.1335] |
| `hybrid_rrf_fixed` | +1.90 [+0.80, +3.09] | +0.0639 [+0.0496, +0.0804] |
| `bm25_sentwin` | +3.50 [+2.29, +5.08] | +0.0774 [+0.0619, +0.0948] |
| `dense_sentwin` | +4.10 [+2.69, +5.60] | +0.0986 [+0.0809, +0.1172] |
| `hybrid_rrf_sentwin` | +2.50 [+1.60, +3.41] | +0.0735 [+0.0592, +0.0880] |

Each row subtracts the original pipeline from its reranked version. Ordinary retrieval returned up to ten chunks. Reranking scored up to 30 and kept five. The comparison includes both changes. It measures source retrieval only.
