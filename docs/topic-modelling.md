# Topic modelling pipeline (`stek_output/texts/`)

The research pipeline that found k=8 as the best-coherence LDA topic count
on the first corpus. The topics the server uses today come from
`stek_recompute_topics.py` (k=5, current chunks). Two versions:

| Feature | v1 `stek_pipeline.py` | v2 `stek_pipeline_v2.py` |
|---|---|---|
| Footer removal | Whole-line regex only | + `inline_patterns` via `re.sub` anywhere in text |
| Lemma fixes | None | `lemma_corrections` dict in config |
| LDA stability | Not implemented | Multi-seed Jaccard stability check |

Use v2 for new runs; v1 is kept for reproducibility of earlier results.

```bash
pip install pymupdf gensim scikit-learn spacy pyyaml pandas
python -m spacy download de_core_news_lg
cd stek_output/texts
python stek_pipeline_v2.py --config config.yaml
```

**Pipeline stages:** `clean_raw()` (strip footers/headers, fix hyphenation)
→ `chunk_document()` (~150-token pseudo-documents) → `preprocess_chunks()`
(spaCy lemmatize, POS-filter to NOUN/PROPN/ADJ, stopwords, bigrams) →
Gensim `Dictionary` → `run_lda()` / `run_lsa()` swept over
`k = [5, 6, 8, 10, 12, 15, 18, 20]` → c_v coherence, topic diversity,
Jaccard overlap → best-k topic tables + `comparison_report.txt`.

**Interpreting results:** c_v above 0.5 is coherent (0.4–0.55 typical for
small German corpora); topic diversity above 0.7 is good; Jaccard overlap
below 0.1 means topics are well-separated. LDA (best c_v = 0.4585 at k=8)
outperformed LSA on interpretability for this corpus; LSA had higher raw
coherence (0.635 at k=5) but topics are harder to label — see
`stek_output/texts/stek_results/comparison_report.txt` for the full
quantitative comparison.
