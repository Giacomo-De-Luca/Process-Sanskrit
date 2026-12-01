# Benchmark configurations

This directory holds committed, reviewable configurations for performance and
correctness measurements. Generated reports belong under `build/benchmarks/`
and are intentionally not committed.

`splitter-benchmark.json` defines the splitter-only Python baseline and
Python/Rust comparison: both compound corpora, the requested complex focus
case, length buckets, repetitions, backend selection, and report destination.
The committed configuration already uses `["python", "rust"]` as `backends`
and keeps `python` as `reference_backend`. It observes every corpus case twice
for determinism and requires a release-built native module. A worker selects
its backend before importing the splitter; there is no runtime fallback between
measurements.

The runner and complete output schema are documented in
[`documentation/rust-splitter-benchmark.md`](../documentation/rust-splitter-benchmark.md).

`compound-members.json` configures the compound-member evaluation:

- the DCS directory, through `$PROCESS_SANSKRIT_DCS_CONLLU_DIR`;
- the sample sizes and the filter profiles;
- the variants of member reading it compares.

`compound-members-cases.json` holds its hand-checked cases. The runner is
`scripts/evaluate_compound_members.py`; its classes and outputs are described in
[`scripts/compound_members/README.md`](../scripts/compound_members/README.md),
and the results in
[`documentation/compound-members-evaluation.md`](../documentation/compound-members-evaluation.md).

`lemma-search-cases.json` holds the 214 words of the lemma-search findings of
2026-11-28, in 13 groups: the lemmas a search needs for each word, what 1.8.0
returns (`before`), and whether that reaches them. A group names the handoff
that owns it, and five groups give the count the Huet import should reach
(`floor_after_huet`). The expectations were written by hand from search tests,
not from a gold standard. The two plans that read it are
[`documentation/huet-merge-handoff.md`](../documentation/huet-merge-handoff.md)
and
[`documentation/lemma-repairs-handoff.md`](../documentation/lemma-repairs-handoff.md);
the rule that decides `reached` is in the file's `description`.

`analysis-snapshot.json` configures `scripts/analysis_snapshot.py`: the inputs
(Yoga Sūtra lines and words, the verbs of the lemma-mode handoff, the held-out
gold tokens read from the `split-ranker` branch, the benchmark compounds, the
case file), the modes, the runs (`baseline`, `lookup`, `lemma`, the two
measurements `every-mode` and `scanner-on`, the `repairs-*` runs of
`documentation/lemma-repairs-handoff.md`, the last `repairs-fix` of the fix
round of 2026-12-01, each with its database) and the diffs. Snapshots and reports go to `build/heritage/snapshots/`; see
[`documentation/heritage-morphology.md`](../documentation/heritage-morphology.md),
"Measurements".
