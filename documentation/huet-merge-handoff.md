# Huet morphology: import and merge (handoff 1 of 2)

Written 2026-11-30 for the agent who takes this over. It is self-contained: you
do not need the conversation that produced it. The second handoff,
[lemma-repairs-handoff.md](lemma-repairs-handoff.md), starts when this one has
landed.

## Status: done, with the review fixes (2026-11-30)

Everything in the plan is implemented, tested and documented, with the
departures listed below. The review fixes are in (the coordinator's items A,
B1 to B7, C and D), and the final round of measurements and tests was run on
2026-11-30 on the current code. The independent review is arranged separately,
not here. The tables, the rules and the measurements are written up in
[heritage-morphology.md](heritage-morphology.md); what is still wrong is in
section 8 of [known-errors.md](known-errors.md). What follows this Status and
the line after it is the plan as it was written.

**Where things are.**
- The built database is `build/heritage/SQliteDB.sqlite`: a copy of the
  packaged one plus the tables, built at 09:48 by the current builder. The
  packaged file is untouched (SHA-256 `7e7479…b0a4`, checked before and after
  the tests).
- Import reports are in `build/heritage/reports/`: `import-report.json`,
  `lemma-candidates.tsv`, `participle-links.json`, `hit-lexemes.tsv`,
  `hit-indeclinables.tsv`.
- Snapshots and diffs of the final round are in `build/heritage/snapshots/`:
  - `baseline`: 1.8.0 on the packaged database;
  - `tree-without-heritage`: the working tree on the packaged database;
  - `lemma`: the working tree on the built database;
  - `diff-tree`, `diff-tree-lemma`, `diff-lemma`, each as `.json` and `.md`.

  `lookup`, `every-mode` and `scanner-on`, and their diffs, were taken on
  earlier states of the code.
- Rebuild with `uv run python tools/build_heritage_morphology.py`; take a
  snapshot with `uv run python scripts/analysis_snapshot.py <run or diff>`. To
  use the tables, point `PROCESS_SANSKRIT_DB_PATH` at the built file.

**Measured.**

- **Import.** 92 s with a peak of 123 MB resident (264 s on a loaded machine).
  The database grows from 596,959,232 to 704,208,896 bytes (+107.2 MB; the
  plan expected 80 to 90).
  - 1,644,978 form rows, 114,919 paradigms, 46,482 stems.
  - 9,034 of 14,735 participle stems linked (the plan measured 9,943); 5 of
    them excluded by the reviewed list and 4 withheld.
  - 548 nasal renames (199 in `saṃ-`, 349 elsewhere), 2 overrides applied, 661
    override candidates.
- **Hit classes.** Lexeme: 127 lexemes, 1,338 forms, the owner's class (the
  plan: 143 / 1,371). Indeclinable: 39 forms (38). `api` is left out
  explicitly.
- **Snapshot, 2,966 inputs in four modes.**
  - The working tree without the tables equals 1.8.0 in every mode, on every
    input. The `ch` change of another session touches none of them: the three
    inputs in `ch` are genuine `ch` words.
  - From the tree without the tables to the tree with them, 98 `roots`, 98
    `parts`, 119 detailed and 605 lemma-mode results changed (718 before the
    lexeme class was narrowed). **The "changed without Huet" half is empty in
    every mode.**
  - Held-out segmentation against gold (1,497 tokens): lemmas, precision 0.716
    → 0.740, recall 0.734 → 0.744, exact tokens 865 → 897; detailed 0.721 →
    0.727, 0.721 → 0.724, 846 → 852.
- **Huet ahead of a retry: 15 inputs, each explained.** Each is a junk `-n` →
  `-m` retry, a prefix strip, or the `-ā` → `-āḥ` retry, beaten by Huet's
  whole-word reading. None loses a lemma the current tables gave for the word.
  The list is in heritage-morphology.md, "Measurements".
- **The class nasal outside `saṃ-` changes 6 inputs**, all in lemma mode. This
  was measured against a counterfactual of the `saṃ-`-only rule on the same
  build.
  - Two (`kāñcana` gains `kiṃcana`) come through a hit reading that only the
    rename creates.
  - Four come from the guard holding Huet back where no retry follows
    (`dvandvānabhighātaḥ` twice, `kiṃcidvivṛddhasya`, `ahaṅkārādeva`). This is a
    defect, recorded below.
  - On the build, no reported lemma is left in a class-nasal spelling the rule
    would rename. What remains is the rule's two exceptions: 613 lemmas the
    current tables spell with the class nasal, and 28 headwords in both
    spellings.
  - The review's count (95 lemmas, 2,067 forms outside `saṃ-` before the fix)
    was not reproduced. The same check on Huet's own stems gives 188 names
    outside a word-initial `saṃ-`: 8,851 form rows, 5,736 distinct forms,
    compound-initial rows left out. That count includes internal `-saṃ-` and
    both kinds of stem; the review's method is not known.
- **Case file**, `reached` per group, 1.8.0 → now:
  - augment 11 → 22 (floor 21), present-participle 6 → 23 (23), non-finite
    0 → 13 (13), irregular 4 → 29 (29), tas 18 → 28 (28);
  - tas-lexical 10 → 23, an-masculine 0 → 2;
  - the other six groups unchanged (13).

  No case is lost. **Every floor is reached.**
- **Lost verb roots.** 23 inputs in `roots` mode: all junk or corrections, except
  `samānayat` (`nī` → `saman`, trap 4). 68 inputs in lemma mode, 25 of them
  junk only. The real losses are `samānayat`, `balavannādaṃ`, `…ājuṣaḥ` and,
  mildly, `ṛṣabhākhyam` (`khyā` → the noun `ākhyā`).
- **Timing.** The Yoga Sūtra lines in all four modes, best of three: 5.43 s on
  1.8.0, 5.66 s with the tables (+4%), 5.41 s on the packaged database with
  the new code. This was taken before the review fixes and not retaken. The
  final round ran on a loaded machine (the `lemma` run took 121 s against 38 s
  before).

**Departures from the plan, and why.**

1. **`ṛc` → `arc` is not applied.** The verb table files `arcati` under the
   stem `arc` but reports the root `ṛc` (`refs` `38696,ṛc`), so the rename
   would split one root between two names. `pratyac` → `pratyañc` and
   `anaḍvah` → `anaḍuh` are applied. `arcayet` now gives `ṛc`.
2. **The retry guards (trap 1).** The class was not empty: `japas` reached
   `japaś` → `japak` → `japat`, a Huet participle, before `japaḥ`. So, as the
   plan's fallback says, every retry is tried against the current tables
   first and only then with Huet.
   - A stripped remainder counts as a word as asked. The first pass strips no
     prefix off the `sam-` spelling, or `saṃgacchan` stops at the junk retry
     `gaccham`.
   - Huet is also not read for a word whose pausa, other `sam-` spelling or
     anusvāra spelling the current tables have. The anusvāra part over-reaches;
     see *Still wrong*.
   - A retry of the second pass skips its own first pass (`_retries_missed`).
     Without that, the Yoga Sūtra roots run took 10 times as long.
3. **Nominal and participle readings are lemma mode's only** (the plan's
   default fallback). In every mode they cost words the older modes had right,
   and no guard removes the loss:
   - 17 inputs lost the root a split had found to its participle stem
     (`gacchantī` `gam` → `gacchat`, `cintayan` `cint` → `cintayat`);
   - `aśuddhi` → `śuddhi` dropped the negation.

   Measured as `every-mode`: 245 `roots` changes, against 98 now.
4. **The scanner's cut choice reads no Huet (trap 2).** With it, held-out
   segmentation was equal (detailed 0.741 / 0.729 against 0.740 / 0.729),
   `kleśavad` became `kleś` + `avat`, and the run was slower.
   - It is done by an explicit argument, `root_compounds(heritage_cuts=False)`,
     passed down to `dict_word_iterative` and `evaluate_compound_split`: the
     change the plan allows in `compoundAnalysis.py`.
   - One memo serves both settings. A caller that keeps Huet out does not pay
     its query either: the memo holds "not read yet".
5. **`api` is left out of the hit classes explicitly.** The definition reaches
   it (the forms table files it under `apya` and `ap`); the assertion stays as
   a check after the exclusion, and the exclusion is reported.
6. **The nasal rule covers every class nasal before a stop of its class**, not
   only `saṃ-` (review fix B3). The current tables decide first: the root
   `sañj` stays `sañj`. Otherwise the stem takes the anusvāra spelling with the
   fewest changes that is a current lemma. Failing that, it takes a
   Monier-Williams or Apte headword, while Huet's own spelling is none.
7. **A linked root brings its `SUPPLETIVE_ROOTS` partner** (`paśyan` →
   `paśyat`, `paś`, `dṛś`). This is the existing table applied to the new
   roots; the link requires the same conjugation.
8. **The trace is a context variable that only observes**
   (`HeritageLookup.tracing`), never read for an answer. `roots_of` and
   `suffix_members` record to it, so the second diff's "without Huet" half is
   empty too.
9. **`update_database()`.**
   - *Configured path.* It raises only for Heritage tables older than the
     library reads, with the remedy. A database without any is accepted with a
     notice; raising for those would have broken eight pinned
     `ExternalDatabaseUpdateTests`, whose toy databases have no tables.
   - *Packaged install* (review fix B2). It is replaced only when its tables
     are not current and the release carries them
     (`RELEASE_HERITAGE_IMPORTER_VERSION`, `None` beside `RELEASE_TAG`
     `v1.0.2` then; `2` beside `v1.0.3` since 2026-12-01), and only by a
     download that carries them. While the release
     carries none, it prints a notice, downloads nothing, and still runs the
     word-list repair.
10. **The brief's `anugataḥ` example is a word of the current tables**, so no
    prefix is stripped; the test uses `anuvartamānaḥ`.
11. **Counts that differ from the plan's**, reported, not tuned:
    - 1,024,519 distinct forms in the file; in the tables, 1,016,468 without
      the compound-initial ones and 1,023,903 with them (the plan: 1,017,012);
    - 462 hiatus forms of 15 stems (the plan: 9 stems);
    - 9,034 links (9,943);
    - the lexeme class (item 14).
12. **Added to the plan.** A held-out segmentation score in the snapshot diff,
    to judge trap 2 and trap 3. 86 type codes in `type_map.tsv`, one per code
    the built tables need. The count "Huet ahead of a retry" in the diff
    (review fix B5).
13. **The absolutive in `-am` is never returned.** `atrāyaṃ` (Yoga Sūtra 3.51)
    was `atra` + `ayam` on 1.8.0 and became `a` + `trā`: the stripper took the
    negation `a`, and Huet's absolutive `trāyam` answered the remainder.
    - Of the two guards counted, it is the narrower: 56 forms, 49 of them also
      accusatives of the current tables.
    - The other guard, "no Huet verb reading after a stripped `a`", would bar
      real negated absolutives (`akṛtvā`).
    - Each touched only `atrāyaṃ`, which now equals 1.8.0 in every mode.
14. **The lexeme class is the owner's** (decided 2026-11-30, review item A).
    The definition: a nominal Huet stem that is a Monier-Williams or Apte
    headword; that no current paradigm reports as its lemma; that is the stem
    of no `lgtab1` row, compared with the component hyphen removed; read only
    for its forms that are nominal hits.
    - The plan's definition gave 324 lexemes / 5,756 forms, 223 / 4,605 of them
      variant stems (`bhāvanam` gained `bhāvanā`, `japaḥ` gained `japā`). Four
      pinned tests failed; all pass now.
    - 211,210 of the 289,361 `lgtab1` stems carry the hyphen (`vi-tṛṣṇā`).
      Without folding it, the class kept `vitṛṣṇā`.
15. **Participle roots by name** (review fix B4).
    - Lemma mode reads `roots_of` only for a lemma that a nominal or participle
      entry gave (`LemmaPart.nominal`): `yatate` stays `yat`.
    - Withholding covers every Huet lexical indeclinable whose lemma is a
      headword, not only the hit class: `ita`, `rājita`, `tata`, `yata`.
    - The exclusion list, empty in the plan, holds `yat`, `uta`, `camat`,
      `caṭat`, `janat`. `bhavat`, `sat`, `dravat` and four `-tavat` stems are
      kept on purpose; heritage-morphology.md gives the reasons.
16. **The shared schema has its own module** (review fix B1). It is
    `utils/heritageTables.py`: the DDL, the importer version, the one check of
    an installed database's state, and `HeritageParadigm`. So
    `import process_sanskrit` does not load the builder, whose `resource`
    import is Unix only.

**Pinned tests.** Each pinned test the tables change is kept as a
`WITHOUT_TABLES` test (its 1.8.0 value, run on a database without the tables)
beside a `NEEDS_TABLES` test of the new value, with a new example for the
original test where the plan asked for one:

| Test | Became |
|---|---|
| `test_word_cascade` `test_dictionary_resolves_what_the_forms_table_lacks` | example `tanni`; `gatvā`: DICTIONARY without, MORPHOLOGY `gatvā`, `gam` with |
| `test_word_cascade` `test_unresolved_word_is_handed_on` | example `cittavṛttinirodhaḥ`; `śrutvā`: unresolved without, `śru` with |
| `test_word_cascade` `test_inflector_withholds_without_counting_a_skip` | token `khādayet` (piece `khād`, `ayet` withheld); `arcayet`: SCANNER `arc` without, LOOKUP `ṛc` with |
| `test_word_cascade` FLAT, TOKENS, `test_older_modes_render…` | `khādayet` → `khād`; `arcayet` `arc` / `ṛc`; `gatvā` detailed `gatvā` / `gatvā`, `gam` |
| `test_lemma_mode` `test_dictionary_only_word` | `tanni`; `gatvā` → `gatvā` / `gam`, `gatvā` |
| `test_lemma_mode` `test_unknown_verb_keeps_the_stem_the_scanner_found` | `vīṇayet` (scanner piece `vī`); `śrutvā`, `bhāvayet` → `śrut`, `bhāvaya` / `śru`, `bhū` |
| `test_lemma_mode` `samarcayet`, `upasamarcayet` | lone preverb: `samdhūpayet`, `upasamdhūpayet`; `samarcayet` → `sam` + `arc`, `samarc` / `sam` + `ṛc`, `samṛc` |
| `test_lemma_mode` `anubuddha` | `buddha`, `anubuddha` / `buddha`, `budh`, `anubuddha`, `anubudh` |
| `test_lemma_builder` `FakeLexicon` | `roots_of`, `suffix_members`; new `ParticipleRootTests`, `SuffixMemberTests` |
| `test_update_database` | new tests: replacement, refused download, the Heritage check, configured stale / current tables, stale / current / missing packaged; `PackagedUpdateTests.run_update_of` and the five after it (B2) |
| `test_one_letter_roots` (two preconditions) | unchanged: they still hold, since the scanner's cut choice reads no Huet |
| `test_lemma_mode` `test_attested_prefixed_noun_is_rejoined_under_its_outer_prefix` (re-pinned as a gain) | example `abhisaṃbodhiḥ` → `abhi` + `sambodhiḥ` (`sambodhi`, `abhisambodhi`), the re-join path on either database; `pratisaṃvedanā` → form `samvedanā` without / `saṃvedanā`, the text's spelling, with; the lemmas are the same |
| `test_compound_members` `test_no_citation_form_for_a_word_of_its_own_or_one_lemma_mode_does_not_give` (re-pinned as a gain) | example `aṣṭāpada` → `aṣṭā` + `pada` (`aṣṭā` is "in compound for `aṣṭan`", which lemma mode does not give for the split piece); `ātmaja` → `ātma` + `ja` without / `ātman` + `ja` with |

The four tests that failed with the plan's lexeme class pass with the owner's
and keep their assertions: `test_lemma_mode`
`test_a_word_with_a_rare_compound_homograph_has_no_members` (`bhāvanam`),
`test_double_j` `LemmaModeTests` (two, `japaḥ`), and `test_compound_members`
`test_an_inflected_compound_keeps_the_dictionary_cut` (`vitṛṣṇasya`).

**Still wrong, for the owner** (details and possible fixes: known-errors.md,
section 8):
- **The retry guard's anusvāra spellings over-reach.** Only the cascade
  retries `ṅ` → `ṃ`, and only on a whole word. For the other class nasals and
  for split tokens, the guard withholds Huet's reading although nothing reads
  the spelling it defers to. 4 snapshot inputs are affected. Fixing it is a
  choice between two designs, so it is left to the owner.
- **The lexeme class keeps four lexemes (66 forms) that only the nasal rename
  admits.** `kāñcana` gains `kiṃcana`; the other three are variant stems.
- **Older items.**
  - `samānayat` → `saman` (R1).
  - The `ṛc`/`arc` name.
  - 70 root-name candidate rows.
  - Coincidental readings: `vṛtti` gains `vṛttin`; `ājivas`; `balava`;
    `ṛṣabhākhyam`.
  - `upasargā` and `vitarkā` are tagged feminine (in no output so far).
  - The licence wording, marked as a draft in heritage-morphology.md and
    README.md.
  - The release asset, `RELEASE_TAG` and `RELEASE_HERITAGE_IMPORTER_VERSION`
    (set to `v1.0.3` and `2` on 2026-12-01; the asset is the owner's to
    upload, lemma-repairs-handoff.md, "Fix round").

**Tests run** (final round, 2026-11-30). Each module ran on its own, one at a
time, with a fresh analysis cache under `build/heritage/`, on both databases:
the built one through `PROCESS_SANSKRIT_DB_PATH`, and the packaged one with
the variable unset. No file of the library changed during either round. **All
36 modules pass on both databases:**

| Module | Tests | Built | Packaged |
|---|---:|---|---|
| `test_heritage_source` | 27 | OK | OK |
| `test_heritage_builder` | 40 | OK | OK |
| `test_heritage_lookup` | 43 | OK | OK, 27 skipped |
| `test_heritage_lemma_mode` | 18 | OK | OK, 18 skipped |
| `test_lemma_builder` | 102 | OK | OK |
| `test_word_cascade` | 33 | OK, 5 skipped | OK, 5 skipped |
| `test_lemma_mode` | 89 | OK, 6 skipped | OK, 6 skipped |
| `test_double_j` | 19 | OK | OK |
| `test_compound_members` | 58 | OK, 1 skipped | OK, 1 skipped |
| `test_update_database` | 40 | OK | OK |
| `test_analysis_cache` | 34 | OK | OK |
| `test_reference_comparison` | 12 | OK | OK |
| `test_one_letter_roots` | 19 | OK, 2 expected failures | OK, 2 expected failures |
| `test_taddhita_derivation` | 17 | OK | OK |
| `test_compound_preference` | 12 | OK | OK |
| `test_compound_inflection` | 6 | OK | OK |
| `test_optimizations` | 6 | OK | OK |
| `test_shared_verb_forms` | 22 | OK | OK |
| `test_verb_persons` | 2 | OK | OK |
| `test_prefix_merge` | 24 | OK | OK |
| `test_prefix_segmentation` | 29 | OK, 3 expected failures | OK, 3 expected failures |
| `test_word_list_integrity` | 20 | OK | OK |
| `test_final_av` | 9 | OK | OK |
| `test_engine_cache` | 16 | OK | OK |
| `test_presplit_options` | 30 | OK | OK |
| `test_long_input` | 16 | OK | OK |
| `test_avagraha` | 27 | OK | OK |
| `test_input_scheme` | 20 | OK | OK |
| `test_parts_components` | 10 | OK | OK |
| `test_null_dictionary_components` | 4 | OK | OK |
| `test_analysis_result_contracts` | 13 | OK | OK |
| `test_database_path_configuration` | 6 | OK | OK |
| `test_database_lifecycle` | 5 | OK | OK |
| `test_preverb_sandhi` | 16 | OK | OK |
| `test_compound_verbs` | 7 | OK | OK |
| `test_huet_assessment` | 5 | OK | OK |

The skips on the packaged database say why: "the configured database has no
current Heritage tables; build them with tools/build_heritage_morphology.py
and point PROCESS_SANSKRIT_DB_PATH at the result".

**Not run:**
- the full suite;
- `tests/compound_members`, the evaluation package. Its `test_readings.py`
  compares lemma mode's members with it, and members change with the tables;
- the splitter modules: `test_splitter_parity`, `test_splitter_backends`,
  `test_splitter_benchmark`, `test_publish_workflow`,
  `test_rust_third_party_notices`;
- the WSMP and DCS evaluations;
- the other session's `test_initial_ch` and `test_package_warnings`.

**Files.**
- *Added:*
  - `process_sanskrit/utils/heritageSource.py`,
    `process_sanskrit/utils/heritageBuilder.py`,
    `process_sanskrit/utils/heritageTables.py`,
    `process_sanskrit/functions/heritageLookup.py`;
  - `tools/build_heritage_morphology.py`, `tools/heritage_morphology.json`,
    `tools/heritage_lemma_overrides.tsv`, `tools/heritage_link_exclusions.tsv`,
    `tools/README.md`;
  - `scripts/analysis_snapshot.py`, `benchmarks/analysis-snapshot.json`;
  - `tests/heritage_fixtures.py`, `tests/test_heritage_source.py`,
    `tests/test_heritage_builder.py`, `tests/test_heritage_lookup.py`,
    `tests/test_heritage_lemma_mode.py`;
  - `documentation/heritage-morphology.md`.
- *Changed, code:*
  - `functions/rootAnyWord.py`, `functions/lemmaAnalysis.py`;
  - `functions/compoundAnalysis.py` (the scanner argument only);
  - `functions/dictionaryLookup.py` (`attested_headword` uses
    `other_sam_spelling`; same behaviour);
  - `utils/lexicalResources.py` (`other_sam_spelling`; the same file carries
    another session's `read_initial_sandhi`);
  - `utils/paradigm.py`, `utils/analysisTrace.py`;
  - `utils/analysisCache.py` (`hybrid-morphology-v15`);
  - `utils/engineCache.py` and `utils/dictionary_references.py` (comments);
  - `utils/compoundMembers.py` (a docstring);
  - `setup/updateDB.py`, `resources/type_map.tsv`.
- *Changed, tests:* `test_word_cascade.py`, `test_lemma_mode.py`,
  `test_lemma_builder.py`, `test_update_database.py`,
  `test_compound_members.py`.
- *Changed, documents:* `lemma-mode.md` (rule 11), `known-errors.md`
  (sections 7, 8), `database-setup.md`, `publishing.md`, `local-cache.md`,
  `final-av.md`, `huet-merge-assessment.md`, `README.md` (credit, draft),
  `CLAUDE.md`, and the READMEs of `tests/`, `scripts/`, `benchmarks/`,
  `functions/`, `utils/`.

**Changes of other sessions in the same tree**, not part of this work:
- `process_sanskrit/__init__.py`: no warning filter;
- `functions/wordCascade.py` and `utils/lexicalResources.py`:
  `read_initial_sandhi`;
- `functions/sandhiSplitter.py` and `splitter/api.py`:
  `Parser._split_or_none`;
- `documentation/initial-ch.md`, `documentation/warnings.md`,
  `tests/test_initial_ch.py`, `tests/test_package_warnings.py`, and section 9
  of `known-errors.md`.

They change no snapshot input: the tree without the tables equals 1.8.0.

**Noticed, not fixed.**
- `utils/heritageBuilder.py` imports `paradigm_headword` from
  `functions/SQLiteFind.py`, a utils-to-functions dependency that the headword
  rule's location forces.
- A memo hit returns tags as lists where a fresh lookup gives tuples
  (`_freeze`/`_thaw`), which is why the retry guard may not write the memo.
  The same asymmetry is noted in `WordCascade.read_double_j`.
- In older code, the only anusvāra retry is the cascade's `ṅ` → `ṃ`
  (`WordCascade.resolve`; its comment says the `ñ` variant was removed). That
  is why the guard's anusvāra spellings over-reach.

## Remaining work

Completed on 2026-11-30: the review fixes A to D and the final round are
folded into the Status above.

## The task in one paragraph

A search index built on lemma mode reported eight classes of errors
([lemma-search-findings-2026-11-28.md](lemma-search-findings-2026-11-28.md)).
All eight reproduce on 1.8.0. The largest are gaps in the forms tables:
participles (`gacchan` gives `gaccha`), irregular stems (`panthāḥ` gives
`panthā` + `a`), adverbs in `-tas`, absolutives and infinitives. Gérard Huet's
official morphology XML has these forms. Your job is to import it into the
database as new tables, read it when the current tables miss a form, and give
lemma mode the root of a participle. You do not touch the other findings; they
are handoff 2.

**Done means:** the tests below pass, the groups of
[`benchmarks/lemma-search-cases.json`](../benchmarks/lemma-search-cases.json)
that carry a `floor_after_huet` reach it, every changed word of the snapshot is
explained, and the documentation is written.

## State of the tree, and the rules

- Branch `main`, version 1.8.0, hybrid cache at `hybrid-morphology-v13`. There
  is uncommitted work. **Do not commit, stash, reset or switch branches.**
- Rules are in `CLAUDE.md`. The ones that bite here:
  - tests before code;
  - `uv run python`, never bare `python`;
  - classes and `utils/`, not standalone functions; no duplicated code. If you
    find a dysfunctional pattern in existing code, report it; do not fix it on
    the way;
  - configuration files, not command-line flags;
  - a README in every folder with several scripts or data files (`tools/` has
    three scripts and none);
  - document the change in `documentation/`, and keep only a pointer in
    `CLAUDE.md`.
- **Memory.** This machine is short of memory and disk (about 23 GiB free).
  Run one job at a time. Do not run the full suite, `tests/compound_members`,
  the WSMP or DCS evaluations, or anything with worker processes. If you think
  one is needed, say so in your report. Targeted test modules and the snapshot
  tool below are fine.
- **The packaged database is the baseline; do not write to it.** Build into a
  copy under `build/heritage/` (`build/` is gitignored) and read it through
  `PROCESS_SANSKRIT_DB_PATH`. Point `PROCESS_SANSKRIT_CACHE_PATH` at a file
  under `build/` too, or pass `cached=False`: results computed while you
  develop must not land in the owner's cache.
- No `code-quality-reviewer` agent is defined here. Finish with an independent
  review by a general-purpose agent; give it the diff, not your conclusions.
- The version bump, the database asset, `RELEASE_TAG` and the release are the
  owner's. Do not change `RELEASE_TAG`.

## Decisions the owner took (2026-11-30)

| Question | Decision |
|---|---|
| When Huet is read | Only when the current tables (`lgtab*`, `vlgtab*`) miss the form |
| Which modes | Every mode, at least for verb forms |
| Huet beside an existing reading | Lemma mode only, and only for two classes (below) |
| Infinitives and absolutives that are already a rare noun | No third class: `kartum` stays `kartu`, `kṛtvā` stays `kṛtvan` |
| Participles | Every participle that can be linked gets its root as one more lemma: `gataḥ` gives `gata`, `gam` |
| Shipping | The Huet tables go inside the published database |

Defaults set where the design review found a gap. The owner has seen them and
did not object; if the measurement says one is wrong, report it.

| Gap | Default |
|---|---|
| "At least for verbs" | Verb forms (finite, infinitive, absolutive) are read in every mode. Nominal and participle readings also go into the older modes, unless the diff shows losses the guards cannot remove; then they are read in lemma mode only, and you say so |
| A bare stem is a vocative in Huet (`niṣyanda`, `śuddhi`) | A reading that is only a vocative is never returned |
| `śocate`, `nandate`, `stanate` exist in Huet only as the dative of a participle | The dative in `-ate` of a present participle is never returned |
| The root link is by lemma, so `tataḥ` (lemma `tata`) would gain `tan` | No root for a participle stem whose nominative is a form of the indeclinable class (`tata`, `yata`, `ita`) |
| Huet files some common nouns only as participles (`citta`, `buddha`, `bhavat`) | They gain their root (`cit`, `budh`, `bhū`). The link table reads an exclusion list, empty at first |
| Huet names some words differently (`ṛc` for `arc`, `pratyac` for `pratyañc`) | The importer writes a report and reads a reviewed override file. Nothing is renamed by an unreviewed vote |
| 462 Huet forms contain `_` (hiatus; a pattern character here) | Skipped, and counted in the import report |
| Cache version | `hybrid-morphology-v15`. v14 was used by the split-ranker trial merge ([known-errors.md](known-errors.md), section 6) |

## The source

`process_sanskrit/resources/HuetInflectionTables/SL_morph.xml.gz` (gitignored;
provenance in that folder's README). SLP1, one `<f form="...">` line per form.
SHA-256 `a6249412343fa81b15a798d83cef41d2bde76c6e31e5248d78d507bc1a189ea4`,
Sanskrit Heritage Dictionary 3.84 of 2026-09-30, LGPLLR, © Gérard Huet.
Background: [huet-merge-assessment.md](huet-merge-assessment.md). The TSV and
SQLite exports in the same folder lost readings; do not import from them.

Measured on the file:

- 1,289,204 `<f>` lines for 1,017,012 distinct forms. A form recurs across
  lines, with exact duplicates (`gantum` twice). Homonyms (`kf#1`, `kf#2`)
  collapse to one lemma.
- Readings by kind: `na` nominal (participles included), `pa` participle with
  kind and voice, `v` finite verb under the root, `vu` infinitive (3,148) and
  absolutive (2,924) under the root, `uf` indeclinable (631 `ind`, 13,356
  `tasil`), `iic` and `iiv` compound-initial.
- 559,900 forms are not in the current tables. 116,898 forms that resolve
  today would gain a different Huet lemma, mostly noise. This is why Huet is
  read on a miss only.
- Forms carry no preverb. A final `s` or `r` is written as such.
- **Do not validate against the DTD.** The published one is older than the
  data: `fut2` occurs 14,049 times and is not declared; `aor` and `inj` carry
  `gn` as an attribute; 11 `<uf></uf>` are empty (`kAram` under `kf#1`);
  gender `dei` occurs 163 times; `pef`, `ab`, `iip`, `avya`, `per` never
  occur. Pin the element inventory you observe and fail on anything new.
- 462 forms of 9 stems contain `_`; 25 forms contain `Z`.
- `tasil` rows: the stem is the base, and is not always the form minus `tas`
  (`tatas` under `tad`; `Darmatas` has two rows, `Darma` and `Darman`). 545
  forms in `-tas` also carry a spurious masculine nominative of a stem `X-tA`
  (`svaBAvatas` under `svaBAvatA`). Drop those rows.
- Root names differ from the current table in places: Huet files `arcati`
  under `fc#1`; the current table has `arc`.
- Present in Huet: `SrutvA`, `gatvA`, `BAvayet`, `arcayet`, `yuvAnam`, `yUnas`,
  `nizyanda` (vocative and compound-initial only). Absent: `mahAtmA`, `Agatya`,
  `ceti`, `nAsti`, `tanni`.

## What to build

The design below was reviewed against the code. Follow it unless a measurement
shows it wrong; then report what you did instead and why.

### A. Storage

New tables in the same database. `lgtab*`, `vlgtab*`, `functions/SQLiteFind.py`
and their tests are not touched.

```sql
CREATE TABLE heritage_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE heritage_stems (
  stem_id INTEGER PRIMARY KEY,
  stem TEXT NOT NULL,            -- Huet's stem, IAST, no #n
  homonym INTEGER NOT NULL,      -- Huet's #n, 0 if none
  kind TEXT NOT NULL,            -- nominal | participle | root | indeclinable
  lemma TEXT NOT NULL,           -- what lookups report: the stem, or a reviewed override
  root_lemma TEXT,               -- participle: the linked root; NULL = unlinked or withheld
  link_rule TEXT,
  UNIQUE (stem, homonym, kind));
CREATE TABLE heritage_forms (
  form TEXT NOT NULL,            -- IAST, pausa spelling (final s/r -> ḥ)
  stem_id INTEGER NOT NULL,
  paradigm TEXT NOT NULL,        -- n.m | p.prim.ppr.para.1.m | v.ca.prs.op.para | u.abs | i.tasil | c.iic
  cells TEXT NOT NULL,           -- '0,3': indexes into the paradigm; '' if invariable
  rank INTEGER NOT NULL,
  PRIMARY KEY (form, stem_id, paradigm)) WITHOUT ROWID;
CREATE TABLE heritage_paradigms (
  stem_id INTEGER NOT NULL, paradigm TEXT NOT NULL,
  data TEXT NOT NULL,            -- 24 or 9 cells joined ':', alternatives '/', '' = no form
  PRIMARY KEY (stem_id, paradigm)) WITHOUT ROWID;
CREATE TABLE heritage_hit_readings (
  form TEXT NOT NULL, stem_id INTEGER NOT NULL,
  class TEXT NOT NULL,           -- lexeme | indeclinable
  PRIMARY KEY (form, stem_id)) WITHOUT ROWID;
```

- The primary key on `form` is the lookup index. A test of the query plan must
  accept `USING PRIMARY KEY` and must find no `SCAN`.
- Cell indexes follow `NOMINAL_CASES` and `VERBAL_PERSONS` (`utils/paradigm.py`),
  so tags use today's vocabulary. The importer asserts that every form sits in
  each cell it names.
- **No table may carry the three columns `keys_iast`, `cleaned_body` and
  `components` together**: `discover_dictionaries` would take it for a
  dictionary.
- `heritage_metadata` holds the source URL, dictionary version, SHA-256,
  licence, import date and an importer version. The importer version is what
  "current" means for an installed database (section F).
- Expect 80 to 90 MB more. Measure it.

### B. Importer

- `process_sanskrit/utils/heritageSource.py`: `HeritageSource` (streams the
  gzip one line at a time, checks the SHA-256, pins the element inventory) and
  `HeritageReading`.
- `process_sanskrit/utils/heritageBuilder.py`: `HeritageMorphologyBuilder`
  (`build`, `is_current`), `ParticipleLinker`, `LemmaReconciler`,
  `HitReadings`. Aggregate in SQL on the staged copy, not in Python memory.
- `tools/build_heritage_morphology.py`, run from a JSON configuration file
  (source path, expected checksum, database path, override and exclusion
  files, report directory). Add `tools/README.md`.
- Build on a staged copy and publish with `utils/atomicFiles.py`, as
  `WordListBuilder` (`utils/wordListBuilder.py`) and `ensure_word_list_index`
  (`setup/updateDB.py`) do. The tables are rebuilt, never patched. A failed
  build leaves the database file untouched.

**The participle link** (`ParticipleLinker`). Huet does not name the root of a
participle stem. It can be derived for 9,943 of the 14,735 stem kinds by
finding a form of the same root that Huet files under the root:

| Participle | Rule | Coverage |
|---|---|---|
| present and future active (`ppr`, `pfut`, parasmaipada), stem in `-at` | stem + `i`, or stem minus `t` + `nti`, is a finite form | 98% of `ppr` |
| present and future middle (`-amāna`, `-āna`) | stem minus the suffix + `ate` or `e` | |
| present passive (`pprp`, `-yamāna`) | stem minus `amāna` + `ate` | 100% |
| past passive (`ppp`), stem in `-ta`, `-ṭa`, `-dha`, `-ḍha` | stem minus `a` + `vā` is an absolutive | 63% |
| past active (`ppa`, `-tavat`) | stem minus `avat` + `vā` | |
| gerundive in `-tavya` | stem minus `avya` + `um` is an infinitive | 99% |

Gerundives in `-ya` and `-anīya`, perfect participles, participles in `-na`
and denominative past participles have no rule. They stay at their stem; do
not invent one. Store the rule that linked each stem (`link_rule`), and write a
report of unlinked stems by kind.

**Lemma names** (`LemmaReconciler`). A Huet stem or root must be reported under
the name the current tables and Monier-Williams use, or the forms of one word
stop meeting. Two cases:

- The nasal. Huet writes the class nasal (`saṅkara`, `sañjñā`, `santoṣa`,
  `saṅkhyā`); the current tables and the dictionaries write `saṃ-`. This one is
  a rule, not a review: where the `saṃ-` spelling is a lemma of the current
  tables or a Monier-Williams headword, the lemma is that spelling. Decide how
  the *form* key is spelled too: the cascade reads `ṅ` as `ṃ` only after a miss
  (`WordCascade.resolve`), and `samMap` in `root_any_word` rewrites the first
  three letters. A text may write either. Say what you chose and test both
  spellings (`smṛtisaṃkaraś`, `saṅkaraḥ`).
- Different names (`ṛc` for `arc`, `pratyac` for `pratyañc`, `anaḍvah` for
  `anaḍuh`). Compute, by overlap with the forms of the current tables, which
  current lemma each Huet root or stem corresponds to. Write the candidates to
  a report and apply only what is in the reviewed override file
  (`tools/heritage_lemma_overrides.tsv`). Start it with the three above, and
  list the rest in your report for the owner.

**The two hit classes** (`HitReadings`), read in lemma mode only, beside an
existing reading:

- `lexeme`: a nominal Huet stem (not a participle) that is a Monier-Williams
  or Apte headword and that the current tables do not decline at all (no form
  of it comes back under that lemma), with at least one form that is a hit
  under another lemma. `bhuvaḥ` is `bhuva` today and gains `bhū`; so `divi`
  (`div`), `śunaḥ` (`śvan`), `dvāri` (`dvār`). My count was 143 lexemes and
  1,371 forms.
- `indeclinable`: a form that is a hit under a nominal lemma and that Huet
  also has as a lexical indeclinable whose own lemma is a Monier-Williams or
  Apte headword. `tataḥ` is `tata` today and gains `tatas`. My count was 38
  forms. The 242 forms in `-tas` that are also a verb dual (`balataḥ`) are
  not in it: they stay the verb, by the owner's decision.

Write both lists to the report directory. If your counts differ widely from
mine, do not tune the definition to match: report the difference with examples.
Words the current tables decline incompletely (`ap`, `śrī`, `yuvan`, `śreyas`,
`sat`) are outside both classes on purpose. Assert at import that no hit row
has a member of `SANSKRIT_PREFIXES` as its form.

### C. Lookup

`process_sanskrit/functions/heritageLookup.py`: `HeritageLookup` and
`HeritageParadigm`, the one place that turns a stored reading into the
five-field entry `[lemma, type, tags, forms, surface]` every consumer reads.

| Kind | `entry[0]` | Type code | `entry[2]` | `entry[3]` |
|---|---|---|---|---|
| `na` | lemma | new gender-only codes | from `cells` | 24 cells |
| `pa` | participle stem | new codes (kind, voice, gender) | from `cells` | 24 cells |
| `v` | root | the existing code where one exists (`pre-1a`, `opt-ca`, `aor-a`), else new | from `cells` | 9 cells |
| `vu` | root | `ind_abs`, `ind_inf`, `ind_cabs`, `ind_cinf` (already in `resources/type_map.tsv`, unused) | None | `[form]` |
| `uf` ind | the indeclinable | `ind` | None | `[lemma]` |
| `tasil` | the form in `-tas` (`yogatas`) | new `ind_tasil` | None | `[lemma]` |

New codes go into `resources/type_map.tsv`; `_direct_roots` already maps
`entry[1]` through it. Tags come from `cells`, not from `tags_for`, so a cell
with alternatives is tagged correctly.

**Where it is called.** In `_direct_roots` (`functions/rootAnyWord.py`), when
`SQLite_find_name` and `SQLite_find_verb` both return nothing. That is the one
place that reaches a word as typed (`gacchan`), a split token, and the
remainder after a stripped preverb (`sam` + `ā` + `gatya`).

- The word is looked up in pausa spelling: `japas` and `punar` find the rows
  `japaḥ` and `punaḥ`.
- Never returned: `iic` and `iiv` readings, empty `uf`, the 545 `X-tā` rows,
  vocative-only readings, the `-ate` dative of a present participle.
- The `iic` rows are stored all the same, and `HeritageLookup` has a separate
  method for them (the stems a compound-initial form stands for: `rāja` for
  `rājan`, `mahā` for `mahat`). Nothing calls it in this handoff; handoff 2
  reads it for hyphenated compounds. Test it.
- Order: the reading whose stem equals the form first, finite before
  invariable, primary conjugation before secondary.
- Outside `every_verb_root`, Huet verb entries go through the same
  first-root cut as the current ones.
- The memo entry becomes `(names, verbs, heritage, beside_hit)`. What is
  stored must not depend on who asked; what is returned may. `beside_hit` (the
  two hit classes) is returned only inside `every_verb_root`. **Do not add a
  second context variable**: `PieceLemmas` keeps its answers per engine, and a
  second switch would cache different answers depending on who asked first.
- The link table and the hit forms are small; load them once per engine with
  `EngineCache` (`utils/engineCache.py`), and register them where
  `_reset_reference_state` empties the others.
- A database without the Heritage tables gives one warning and today's
  answers, never an exception.
- `root_any_word` must return the same with and without a trace, as now.

### D. What counts as a verb

`is_verbal_entry` (`utils/paradigm.py`) is true for nine cells. Extend it: nine
cells, or `entry[1]` is one of the labels of the absolutive and infinitive
codes (a constant `VERBAL_INVARIABLE_TYPES` beside it). A label survives
`_freeze`/`_thaw` and the persistent cache; a list subclass would not.

It has three users, and all three need the change: the one-letter filter
(`is_one_letter_root`), `SUPPLETIVE_ROOTS`, and `LemmaBuilder._rejoined`.
Without it lemma mode re-joins `ā` + `gatya` into one noun, against rule 6 of
[lemma-mode.md](lemma-mode.md): a verb is never re-joined with its preverb.

### E. Lemma mode (`functions/lemmaAnalysis.py`)

- `LemmaLexicon.roots_of(lemma)`: the roots of a linked participle stem.
- `LemmaLexicon.suffix_members(lemma)`: `yoga`, `tas` for `yogatas`, from the
  Huet stem.
- **Roots are a pass after the parts are built**, like the preverb keys:
  `LemmaBuilder.finished` becomes
  `join_preverbs(with_typed_headword(word, with_roots(parts)))`. Do not add
  them in `LemmaBuilder._lemmas`. Two things break there: `_part` drops the
  members of a part with two lemmas, and `_rejoined` would join `sam` with the
  root into `saṃgam`, one part.
- The link is by lemma, so it also reaches a participle the current tables
  answered: `gataḥ` is a hit under `gata` and gains `gam`.
- `_rejoined` returns None when a stem is a linked participle: `anu` +
  `gataḥ` stays split, with `gata`, `gam`, and the keys `anugata`, `anugam`.
- `_part` asks `suffix_members` before `members`. Do not put the `-tas`
  members into `LemmaLexicon.members`: its cache is shared, and
  `tests/compound_members/test_readings.py` compares 3,011 headwords with it.
- `PieceLemmas` never calls `finished`, so citation forms do not see roots.
  Leave that so.
- `LemmaBuilder` never modifies an entry it reads and never calls
  `clean_results`. A part is never modified once made.

### F. Existing installs (`setup/updateDB.py`)

A user has no XML, so the importer cannot run on their machine. Today
`download_and_unzip` returns at once when the file exists.

- `update_database()`: a packaged database without current Heritage tables is
  replaced by a fresh download into staging, then renamed.
- A database set through `PROCESS_SANSKRIT_DB_PATH` raises
  `DatabaseUpdateError` with the remedy in the message.
- `tests/test_update_database.py` pins
  `test_an_existing_database_is_not_downloaded_again`; it stays true for a
  database that has current tables.
- Update [database-setup.md](database-setup.md).

### G. Credit

Attribution and the LGPLLR terms go into `README.md`,
`heritage_metadata`, and a new `documentation/heritage-morphology.md`. Write a
draft and mark it as a draft: the licence wording is the owner's to approve,
because the tables ship inside a database asset under another licence. Do not
hand-edit the generated `THIRD_PARTY_NOTICES.md`.

## Known traps

I simulated the rule in memory (Huet read where `_direct_roots` misses, nothing
written). On the Yoga Sūtra (`tests/datasets/yogaSutra.py`, 572 distinct
tokens) 17 words changed in lemma mode and 19 in `roots` mode; of the 400
benchmark compounds 44 changed, 30 with fewer parts and none with more. The 17
are your first regression list:

| Word | 1.8.0 | Simulated | Verdict |
|---|---|---|---|
| `panthāḥ` | `panthā` + `a` | `pathin` | gain |
| `anekeṣām` | `aneka` + `iṣa`\|`iṣ` | `aneka` | gain |
| `cāśiṣo` | `ca` + `āśi` + `a` | `ca` + `āśis` | gain |
| `dvandvānabhighātaḥ` | `dvandva` + `at`\|`ad` + `abhighāta` | `dvandva` + `abhighāta` | gain |
| `sattvaśuddhi…yogyatvāni` | … `ātma` … | … `ātman` … | gain |
| `bahir` | `bahiḥ`\|`bahir` | `bahis`\|`bahiḥ`\|`bahir` | gain |
| `svasvāmiśaktyoḥ` | `su` + `asva` + `amin` + `śakti` | `su` + `a` + `svāmin`\|`asvāmin` + `śakti` | gain |
| `prātibha…vārtā` | … `va`\|`vā`\|`vār` + `tā`\|`tṛ`\|`tan` | … `vārttā` | gain; check the name against `vārtā` |
| `vaśīkārasaṃjñā` | `saṃjña` | `sañjñā` | rename: must be the `saṃ-` spelling |
| `śaucasaṃtoṣa…` | `saṃtoṣa` | `santoṣa` | rename, same |
| `deśakālasaṃkhyābhiḥ` | `saṃkhya` | `saṅkhyā`\|`saṅkhya` | rename, same |
| `smṛtisaṃkaraś` | `saṃkara` | `saṅkara` | rename, same |
| `vṛttisārūpyam` | `vṛtti` | `vṛtti`\|`vṛttin` | noise: `vṛtti` is also the neuter of `vṛttin` |
| `nityaśucisukhātmakhyātir` | … `makhya` + `āti` | … `makhi` + `āti` | junk before and after |
| `tajjapas` | `tad`\|`tat`\|`taj` + `japa` | … + `japat`\|`jap` | **loss**: must keep `japa` |
| `kleśavad` | `kleśa` + `vat` | `kleś` + `avat`\|`av` | **loss**: must keep `kleśa` + `vat` |
| `anāśayam` | `anāśa` + `ya`\|`yad` | `naś` | accepted (a whole-word reading beats a split); count the class |

What they show:

1. **A retry pre-empted.** `root_any_word` retries a missed word in other
   spellings: the `variableSandhi` variants of the last letter, `-āv`, then
   `samMap`. With Huet inside `_direct_roots`, a rare Huet form of an early
   retry answers before the retry the current tables would have answered.
   `japas` missed, the variant `japat` hit a Huet participle, and `japaḥ` was
   never tried. The pausa lookup fixes this case. Count the class in the diff:
   words that resolved through a later retry before and now resolve through
   Huet on an earlier spelling. If it is not empty after the guards, read Huet
   for a retry only after every retry missed the current tables.
2. **The fallback scanner.** `root_compounds` asks `root_any_word` for every
   candidate cut, so more forms mean more cuts: `kleśavad`. Measure the scanner
   with and without Huet. Unless Huet is at least as good on the snapshot,
   keep it out of the scanner's cut choice. Do this by an explicit argument
   passed down, not by a context variable, and keep the memo independent of
   it.
3. **Bare stems.** A non-final compound member is a stem, and a stem is not a
   row of the current tables, so it reaches Huet. With `iic` and vocative-only
   readings withheld, what is left is a coincidence: `vṛtti` as the neuter of
   `vṛttin`, an imperative. In lemma mode the right headword must not be lost,
   and it comes first; a junk alternative after it is tolerated. In the other
   modes a word that resolved to the right lemma before must not lose it. If
   that cannot be held, nominal and participle readings go to lemma mode only
   (the first default above).
4. **A new wrong reading.** `ānayat` is the imperfect of `ā-nī`, and Huet also
   lists it as a causative form of `an`. It answers before the preverb is
   stripped. Handoff 2 (R1) handles the augment; note such cases, do not guard
   each by hand.
5. **Each miss costs one more query**, on the scanner path too. Time it.
6. **"Only words that missed change" is not checkable by word.** The scanner
   and the splitter path ask about pieces. Use the trace of section
   *Measurements*.

## Tests first

Write these before the code. Use the case file for the word lists; do not copy
the lists into the tests.

- **`tests/test_heritage_source.py`** (no database): the element inventory;
  `fut2`; an empty `uf`; duplicate lines; the `_` policy; a SHA mismatch
  raises.
- **`tests/test_heritage_builder.py`** (a toy database built in a temporary
  directory): the tables and metadata; `discover_dictionaries` unchanged; every
  form in the cell it names; the `X-tā` rows dropped; link samples (`gata` to
  `gam`, `ukta` to `vac`, `kurvat` to `kṛ`, none for a form in `-anīya`); both
  hit classes; a failed build leaves the file untouched.
- **`tests/test_heritage_lookup.py`:** a hit never reads Huet; a miss does;
  tags (`bhāvayet` Third Sg, `anāśayam` First Sg); `iic` and vocative-only
  readings not returned; the first-root cut outside `every_verb_root`; one memo
  serves both settings; `is_verbal_entry` on an absolutive; the query plan; a
  database without the tables answers as today.
- **`tests/test_heritage_lemma_mode.py`:** each group of the case file with a
  `floor_after_huet` reaches it; `gataḥ` gives `gata`, `gam`; `bhuvaḥ` gains
  `bhū`; `tato` gains `tatas`; `saṃgacchan` keeps `sam` and `gam` as two parts;
  `yogataḥ` has members `yoga`, `tas`; `tataḥ` has no `tan`; `tajjapas` keeps
  `japa`; `kleśavad` keeps `kleśa`; `roots` mode is unchanged for a word that
  was a hit.
- **`tests/test_update_database.py`** (additions): stale Heritage tables take
  the download path; a configured path raises.

Tests that need the real tables must skip, with a clear message, when the
database has none. The packaged database has none until the owner installs the
build.

**Pinned tests that will change.** Re-pin them one file at a time,
deliberately, and say in your report what each became. Do not loosen an
assertion to make it pass.

| Test | After this work |
|---|---|
| `test_lemma_mode` `test_dictionary_only_word`; `test_word_cascade` `gatvā` (stage and detailed lemmas) | `gam`, `gatvā`; stage MORPHOLOGY. The test needs a new dictionary-only example |
| `test_word_cascade` `test_unresolved_word_is_handed_on` (`śrutvā`) | resolves to `śru`; new example |
| `test_word_cascade` `arcayet` (SCANNER, FLAT, TOKENS); `test_one_letter_roots`, two preconditions | `arcayet` resolves whole, and the precondition fails as its own comment predicts; new token |
| `test_lemma_mode` `test_unknown_verb_keeps_the_stem_the_scanner_found` | `śru`, `bhū`; new examples |
| `test_lemma_mode` `samarcayet`, `upasamarcayet` | resolved by the prefix stripper, form `arcayet`; the lone-preverb path needs another example |
| `test_lemma_mode` `anubuddha` | gains `budh`, `anubudh` |
| `test_taddhita_derivation` ATMANEPADA, `test_atmanepada_verbs_keep_their_root` | must still pass: that is what withholding the `-ate` dative is for |
| `test_compound_preference`, `test_compound_inflection` (`niṣyanda`) | must still pass: that is what withholding vocative-only readings is for |
| `test_lemma_builder` `FakeLexicon` | needs `roots_of`, `suffix_members` |
| `test_reference_comparison` (three `root_compounds` pins), `test_made_up_word_has_no_lemmas` | expected unchanged, but exposed; run them first |
| `test_optimizations`, `test_shared_verb_forms`, `test_verb_persons`, `test_prefix_merge`, `test_prefix_segmentation`, `test_word_list_integrity` | unchanged |

## Measurements

1. **A snapshot tool, before any library code.** A class and a JSON
   configuration (inputs, modes, output directory under `build/`), because the
   comparison scripts of the earlier passes were scratch files and are gone.
   Inputs: the list of
   [lemma-mode-handoff.md](lemma-mode-handoff.md), "Verifying the pass" (the
   lines and distinct words of the Yoga Sūtra, the verbs listed there, and the
   1,500 held-out tokens read with `git show split-ranker:tests/datasets/split_gold/wsmp_dev.json`
   and its two siblings; do not check the branch out), plus every word of the
   case file. All four modes (`roots`, `parts`, detailed, `lemmas`),
   `cached=False`. It also diffs two snapshots.
2. `HeritageLookup` reports to an optional trace which words it answered and
   with which kind of reading. The diff then has two halves: changed and
   answered by Huet, classified by the stage that resolved the word before and
   by the kind of reading; and changed without Huet answering, **which must be
   empty**.
3. Parts that lost a verb root they reached before (a form that reached its
   root by a lucky split and now stops at an unlinked participle).
4. Database size, import time and peak memory; the time of the Yoga Sūtra run
   before and after.
5. The case file: `reached` per group, before and after, with the same rule
   the file's description gives.

## Order of work

1. Baseline snapshot on the packaged database.
2. Tests, then the source parser.
3. The builder on a toy database, then a full build into
   `build/heritage/SQliteDB.sqlite` (a copy of the packaged database with the
   new tables).
4. The override, link and hit-class reports.
5. The lookup on a miss, and `is_verbal_entry`. First diff. Re-pin tests one
   file at a time.
6. The lemma-mode additions. Second diff: the other three modes must equal the
   first diff.
7. `updateDB`, the bump to `hybrid-morphology-v15` (`utils/analysisCache.py`,
   and the documents that quote the value: `local-cache.md`, `final-av.md`,
   `CLAUDE.md`), documentation.
8. The targeted test modules, one at a time, then the independent review; fix
   what it finds and repeat the diff.

## Do not

- Commit, stash, or change branches.
- Write to `process_sanskrit/resources/SQliteDB.sqlite`, or to the owner's
  analysis cache.
- Change `SQLiteFind.py`, `wordCascade.py`, `inflect.py`, `cleanResults.py`.
  `compoundAnalysis.py` only to pass the scanner argument of trap 2, if the
  measurement calls for it.
- Start on the findings of handoff 2 (particles, hyphens, the augment,
  `-tā`/`-tva` members, feminines, `mahātmā`).
- Rename a lemma without the reviewed override file, or add a rule for an
  unlinked participle kind.
- Run the full suite, `tests/compound_members`, or any evaluation with
  workers.
- Bump the package version or `RELEASE_TAG`.

## Documentation to write

- `documentation/heritage-morphology.md`: the tables, the importer and how to
  run it, the lookup rule and its guards, the participle link, the two hit
  classes, the measurements, the credit.
- [lemma-mode.md](lemma-mode.md): the root of a participle, the members of a
  `-tas` adverb, the two hit classes.
- [known-errors.md](known-errors.md): an entry for each defect you find and
  leave open.
- `CLAUDE.md`: replace the sentence that says the Huet data is not used at
  runtime with a pointer.
- `tools/README.md`, and a line in `tests/README.md` for the new test files.

## What to hand back

A report with: the files added and changed; the snapshot diff by class, with
counts and examples; the case file before and after, per group; every pinned
test you re-pinned and what it became; database size, import time, timing;
the override candidates and the two hit-class lists for the owner; what you
did differently from this plan and why; and what is still wrong. State
failures plainly: a floor not reached, a test left failing, a step skipped.
