# Maintenance tools

Scripts that build or regenerate files the library ships or reads.  Run them
from the repository root through `uv run python`.

| File | What it does |
|---|---|
| `build_word_list.py` | Rebuilds the derived `word_list` index of a lexicon database (`WordListBuilder`, `utils/wordListBuilder.py`); see `documentation/word-list-index.md`. |
| `build_splitter_data.py` | Builds the native splitter's lexical assets; see `documentation/rust-splitter.md`. |
| `generate_rust_third_party_notices.py` | Regenerates `THIRD_PARTY_NOTICES.md` from the Rust dependency tree; never edit that file by hand. |
| `build_heritage_morphology.py` | Imports Gérard Huet's morphology XML into the `heritage_*` tables of a copy of the lexicon (`HeritageMorphologyBuilder`, `utils/heritageBuilder.py`); see `documentation/heritage-morphology.md`. |
| `heritage_morphology.json` | Its settings: the source file and pinned SHA-256, the database to copy and the one to publish, the two reviewed files below, the report directory. |
| `heritage_lemma_overrides.tsv` | Reviewed renames of Huet stems to the name the current tables or Monier-Williams use: two nominal stems (`pratyac` -> `pratyañc`, `anaḍvah` -> `anaḍuh`) and, since 2026-12-01, 24 roots renamed to the current verb tables' name (`dhyā` -> `dhyai`, `hū` -> `hve`), so a root has one name for search; a `root` row covers the finite forms, absolutives, infinitives and the participles linked to the root. `ṛc` -> `arc` is not applied (both tables give `ṛc`). Columns `huet_stem`, `homonym` (`*` for every homonym), `kind` (`nominal`, `participle`, `root`, `indeclinable`), `lemma`, `note`. Nothing is renamed without a row here; the candidates are written to `lemma-candidates.tsv` in the report directory. |
| `heritage_link_exclusions.tsv` | Participle stems (by lemma) that must not be given a root. Columns `lemma`, `note`; empty at first. |

The Heritage import reads `process_sanskrit/resources/HuetInflectionTables/SL_morph.xml.gz`
(gitignored; its provenance is in that folder's README), copies the configured
database to a staged sibling of the target, builds the tables there and
publishes it with one atomic rename.  The reports it writes are:

- `import-report.json`: counts, timings, sizes, peak memory;
- `lemma-candidates.tsv`: Huet stems under a name the current tables lack, with
  the current lemma their forms share, for review into the override file;
- `participle-links.json`: links by rule, and unlinked participle stems by kind;
- `hit-lexemes.tsv`, `hit-indeclinables.tsv`: the two classes lemma mode reads
  beside an existing reading.
