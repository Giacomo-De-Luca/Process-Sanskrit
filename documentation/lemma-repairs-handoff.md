# Lemma-mode repairs (handoff 2 of 2)

Written 2026-11-30 for the agent who takes this over. It is self-contained: you
do not need the conversation that produced it. It starts when
[huet-merge-handoff.md](huet-merge-handoff.md) has landed.

## Status: done, with R6 dropped (2026-11-30)

**Fix round (2026-12-01): done.** The owner's decisions after the independent
review, worked in the order A to F; nothing committed. Per item:

| Item | Result |
|---|---|
| A, R1 narrowed | done. `_augment_may_answer` (`rootAnyWord.py`): the augment answers only when every Heritage reading of the whole word is a participle or verb form (`HeritageLookup.is_verb_or_participle`); a noun or indeclinable stays, in the whole-word branch and in the prefix loop, so in every mode; not with `heritage=False` (the cut choice reads no Huet). R1's finite-verb narrowing and R2's two exclusions are recorded as accepted |
| B1 | done. `LemmaPart.verbal` also holds the preverb keys and the headword built from verbal lemmas alone (`join_preverbs`, `with_headwords`), which `as_stem` drops; a part left empty keeps all; no memoised part is modified |
| B2 | done, one step wider than described: the hit classes follow the caller's `heritage` (`_hit_classes`), not the `heritage=False` of the retries' current-tables-first pass. The literal fix lost `tatas` of `tato` (`test_heritage_lemma_mode`), since `tato` reaches the hit `tataḥ` through that pass. No snapshot output changed |
| B3 | done. `OrderedConcat` (`heritage_ordered_concat`), a Python aggregate; tables identical |
| B4, B5, B6 | done. The configured check runs before the index rebuild; `_release_heritage_tables` and `HeritageSchema.describe` say what the release and the install carry; the warning names `update-ps-database`, `process_sanskrit.update_database()` and, for a configured path, the importer |
| C | done. `RELEASE_TAG = "v1.0.3"`, `RELEASE_HERITAGE_IMPORTER_VERSION = 2`; database-setup.md, publishing.md, known-errors.md, csl-inflect-update-assessment.md; the update tests test behaviour (`test_the_release_constants_agree_with_this_library`, the release with older tables) |
| D1 | done. `HeritageSpelling` is in `utils/heritageTables.py`; `iast` became `HeritageSource.iast`. Checked against `read_final_sandhi`, `variableSandhi`, `pausa_readings`: none is the same function (`pausa` turns a final `s`/`r` into `ḥ`, `read_final_sandhi` keeps `s` and reads `y`, `v`, `d`, `āv`; nothing there reads `ḥ` back as `s`/`r`), so nothing was merged. `import process_sanskrit` loads no `heritageSource` (`ImportFootprintTests`) |
| D2 | done. The evaluation records `AnalysedPart.fixed_members` (`-tas`, rebuilt derivatives; store format 2); `MatchRule` and `RunningTextImpact` read them; tests in `tests/compound_members/` edited, **not run** (the coordinator's) |
| D3-D6 | done. `_with_prefixes` at the four call sites; `cell_index`/`cell_tag` (`utils/paradigm.py`) in the five places, and `is_verbal_paradigm` in `trace_kind`; `REJOINABLE_PREFIXES` in `utils/lexicalResources.py` (contents unchanged); `DerivedForm` from `exemplarDerivation`; one source hash; the stale comment removed |
| E | done. 24 root rows in `tools/heritage_lemma_overrides.tsv` (homonyms as the candidates report gives them, all as sent); the importer already applies a `root` row to finite forms, absolutives, infinitives and the participle links (`RootOverrideTests`) |

**Rebuild** (F.1), at 12:55, 80.7 s, 26 overrides applied, none unmatched
(log `build/heritage/build-run.log`; the previous `build-run-repairs.log`).
Old tables kept in `build/heritage/heritage-tables-before-fix.sqlite`, row
counts and SHA-256 in `build/heritage/reports/tables-{before,after}-fix-round.json`.
Row counts unchanged. `heritage_paradigms` and `heritage_hit_readings`
identical; `heritage_metadata` only `import_date`; `heritage_stems` 298 rows:
the 24 renamed roots and 274 participles whose linked root is renamed (no link
gained, lost or re-ruled; `dev,dīv` → `dev,div`); `heritage_forms` 4 rows,
rank only (the forms `dhyai`, `trai` now equal their lemma, so they rank
first). So the importer's code changes (B3, D1, D4, D6) changed nothing. The
candidates report lost the renamed stems' 40 rows (661 → 621).

**Snapshot** `repairs-fix` (37.7 s), diff `diff-repairs-fix` against
`repairs-all`:

| Mode | Changed | From |
|---|---:|---|
| lemmas | 18 | A 7, E 11 |
| `roots`, `parts` | 6 each | A |
| detailed | 6 | A |

- A: `cāśiṣo` (word and Yoga Sūtra line), `eṣāmāśiṣaḥ`, `kṛtāśiṣam` keep
  `āśis` in lemma mode, lose the wrong `śās` in every mode (`roots`: the
  scanner piece `āśi`, as before R1); `ṛṣabhākhyam`, `kleśākhyānacalān` lose
  the part `ā` and the junk `khyā` (lemma `ākhyā`; in `roots` mode
  `ṛṣabhākhyam` keeps the piece `ākhyam` unread: the cut choice still cuts
  there through the augment); `āsthāt` is `āsthā` / `ā` + `stha`, as before
  R1. The 13 lost verb roots are these: `śās` 8, `khyā` 3, `sthā` 2.
- E, lemma mode only (participle links and Huet's verb forms): `dṛh` →
  `dṛṃh` (`dṛḍhabhūmiḥ` word and line, `dṛḍhāghāta…`), `praś` → `prach`
  (`tamapṛcchadyudhiṣṭhiraḥ`, `pṛṣṭastena`), `śyā` → `śyai`
  (`svāduśītaiḥ`, `pravātāmlaśīta…`, `dṛḍhāghāta…`), `sphā` → `sphāy`,
  `und` → `ud`, `vyā` → `vye`, `sā` → `so` (with its key `avaso`).
- B1, B2: no snapshot input (no input has a verb before a hyphen; the cut
  choice reads only whether a piece resolves).
- **Differs from the expectation**: the wrong cuts go, but not every junk cut
  of the last snapshot. Left, because Huet reads a participle or nothing:
  `prabhāvayañchālākān` (`vā`), `āditastrīn…` (`dā` for `ādita`, a Huet
  participle), `śrīmatparākhye` (`parā` + `khyā` in `roots` mode; Huet has
  no reading, and the augment beats the headword `parākhyā`), `…ājuṣaḥ`
  (`juṣ`, better). known-errors.md, section 7.

**Case file**: augment 25 → 24 (`āsthāt`), every other group unchanged
(present-participle 23, non-finite 14, irregular 29, an-masculine 6, tas 28,
tas-lexical 23, taddhita 9, hyphen 10, particles 17, particles-controls 2,
feminine 0, sandhi 0); every floor holds. **Held-out** (1,497 tokens): lemma
mode 0.7383 / 0.7426 / 894 → 0.7401 / 0.7436 / 897 (the three tokens back;
0.7404 before R1, the difference is the part `ā` of the two participle cases
above); detailed 0.7281 / 0.7244 / 854 → 0.7274 / 0.7239 / 853
(`eṣāmāśiṣaḥ`; 852 before R1). Timing, Yoga Sūtra lines: roots 2.37 → 2.14
s, the other modes equal.

**Tests** (F.2), each module alone, fresh cache under `build/heritage/`, on
the built database and on the packaged one; no library file changed during
the runs. All pass on both: `test_lemma_repairs` 64 (packaged 22 skipped),
`test_lemma_mode` 89 (6 skipped), `test_lemma_builder` 116,
`test_word_cascade` 33 (5 skipped), `test_compound_members` 58 (1 skipped),
`test_taddhita_derivation` 17, `test_prefix_segmentation` 29 (3 expected
failures), `test_prefix_merge` 24, `test_presplit_options` 30,
`test_double_j` 19, `test_final_av` 9, `test_shared_verb_forms` 22,
`test_heritage_source` 29, `test_heritage_builder` 47, `test_heritage_lookup`
49 (packaged 27 skipped), `test_heritage_lemma_mode` 18 (packaged 18
skipped), `test_update_database` 44, `test_analysis_cache` 34,
`test_database_lifecycle` 5, `test_package_warnings` 5, `test_verb_persons`
7, `test_one_letter_roots` 19 (2 expected failures), `test_initial_ch` 8
(packaged 1 skipped). Not run: `tests/compound_members` (edited for D2; the
coordinator runs it), the full suite, the splitter modules, WSMP, DCS.

**For the owner before publishing.** The asset is
`build/heritage/SQliteDB.sqlite` (704,204,800 bytes, built from the final
code), gzipped as `SQliteDB.sqlite.gz` into release `v1.0.3`; upload it before
the package that names `v1.0.3`, or `update_database()` of every install
without the tables fails on the download (the installed file is kept). The
packaged `process_sanskrit/resources/SQliteDB.sqlite` is untouched (SHA-256
`7e7479…b0a4`). A development cache filled under `hybrid-morphology-v16`
before this round must be deleted (local-cache.md). The licence wording of
heritage-morphology.md, "Credit", is still marked as a draft.

Two agents worked this handoff; the second finished it. Nothing is committed.
The independent review is the coordinator's. **R0, R5, R3, R4, R7, R2, R1 and
R8 landed; R6 was dropped by the owner's rule.** Three departures from the
plan need the owner's confirmation (below). Every repair has a test class in
`tests/test_lemma_repairs.py`, every changed word of the snapshots is
explained by one repair, and the documentation is written.

**Per repair.**

| Repair | Result | How |
|---|---|---|
| R0 | landed | the anusvāra guard holds only on the cascade's whole-word call (`anusvara_retry=True`); the lexeme hit class tests a nasal-renamed stem in Huet's spelling (importer version 2) |
| R5 | landed | `FUSED_PARTICLES`, 17 rows, read in `LemmaAnalyzer._analyse` before the cascade, through `read_final_sandhi` |
| R6 | **dropped** | narrowed as the owner decided, it still dropped real neuter duals (`madhunī`, `jagatī`); removed, `bhikṣuṇī` keeps `bhikṣu` |
| R3 | landed | `WordResolution.derived`; a rebuilt derivative has its base and suffix as members |
| R4 | landed | a segment before `-`/`+` drops its verb-only lemmas and gains its citation forms (`LemmaBuilder.as_stem`, `_stem_parts`) |
| R7 | landed | a verb form keeps its preverb split; the whole word is the verb part's `headword`, added after the keys (`with_headwords`) |
| R2 | landed, narrowed | `_indeclinable_before_pausa`: a word in `-ḥ` read as the `ind` row of its `-s`/`-r` spelling; not for `duḥ`, not in the scanner's cut choice |
| R1 | landed, narrowed | `is_augmented_verb`; `a` + remainder first after `ā`/`parā`, and before a whole word only Huet reads; not when the remainder is a finite verb as written |
| R8 | landed | `AnStemDeriver` on the shared `ExemplarDeriver` (`functions/exemplarDerivation.py`), after the `-tā`/`-tva` deriver |

**Departures, for the owner** (all three accepted by the owner, 2026-12-01).
1. **R6 dropped.** The narrowed rule was measured with a light scan of the
   forms tables (candidates by SQL, then `SQLite_find_name`): 572 neuter-dual
   entries dropped as first built, 550 narrowed, and 546 forms lose a lemma.
   The narrowing saves 22 (`akṣiṇī`, `uṣasī`, `śreyasī`, `viduṣī` of `vidvas`)
   and still loses real neuter duals (`madhunī` of `madhu`, `jagatī` of
   `jagat`, `vārī` of `vār`, `vapuṣī` of `vapus`) and the base of every
   feminine adjective in `-ī` (`guṇavatī` lost `guṇavat`, `mahatī` `mahat`;
   292 `-in` bases, 204 `-t` bases). Per the owner's rule R6 is removed, the
   `feminine` group is not attempted, finding 8 stays open
   ([known-errors.md](known-errors.md), section 7, with two possible fixes).
2. **R1: a finite verb as written keeps its reading.** Without it `āyāti` (`ā`
   + `yāti`, `yā`) became `ā` + `ayāti`, the aorist passive of `yat`, in every
   mode (`mokṣamāyāti` in the snapshot), and the imperative `āgacchata` was
   lost. The augment is tried only when the remainder is no finite verb.
3. **R2: `duḥ` and the scanner's cut choice are left out.** `duḥ` because the
   prefix re-join reads that cut by name (`PrefixFillerContractTests` pins
   `root_any_word("duḥ")` as None). The cut choice (`heritage=False`) because
   there `śvaḥ` → `śvas` cut `yadaśvaḥ` as `yada` + `śvaḥ` for `yat` +
   `aśvaḥ`, as Huet's readings did before handoff 1 kept them out. R2 is not
   added to the retry guard: Huet's reading of the `-ḥ` word comes first, and
   it differs from the indeclinable for 7 of 694 (`pattaḥ` → `patta`,
   `prācaḥ` → `prāc`, `vājebhiḥ`, `yuṣmattaḥ`, three spellings).

Also for the owner: `HeritageSchema.IMPORTER_VERSION` 2 (R0), kept as the
coordinator asked; and R1's default against a whole word only Huet reads
(below, "Still open").

**Measured.** Snapshots in `build/heritage/snapshots/`, all on the built
database: `repairs-start` (the tree as handoff 1 left it, equal to its
`lemma` snapshot everywhere), `repairs-r0`, `repairs-lemma` (after R5, R6
dropped, R3, R4, R7), `repairs-all` (after R2, R1, R8; taken again after R2
left the cut choice; the first take is kept as `repairs-all-first.json`).
No library file changed during any run.

| Diff | `roots` | `parts` | detailed | lemmas |
|---|---:|---:|---:|---:|
| `diff-r0` (start → R0) | 0 | 0 | 0 | 6 |
| `diff-repairs-lemma` (R0 → lemma repairs) | 0 | 0 | 0 | 31 |
| `diff-repairs-all` (lemma repairs → all) | 26 | 26 | 28 | 28 |

- **R0, 6 lemma inputs:** `dvandvānabhighātaḥ` (line and word) `dvandvām` →
  `dvandvān`; `kiṃcidvivṛddhasya` `ki` + `cit` → `kiñcit`; `ahaṅkārādeva`
  `ahaṅkāra` + `at` → `ahaṅkārāt` (`ahaṃkāra`); `kāñcanacchāye`,
  `taptakāñcanasannibhaḥ` lose `kiṃcana`. Lexeme class 127 / 1,338 → 123 /
  1,272.
- **Lemma repairs, 31 lemma inputs:** R5 18 (the 17 particle words and the
  Yoga Sūtra line with `ceti`); R3 6 (`pratiprasavatvena`, `niṣyandatā`,
  `nirvikāratvāt`, `saṃgṛhītatvād` as word and in its line, `tatastayā`, an
  old junk derivation `tatastā` that gains `tatas`, `tā`); R4 6 (`kuru-`,
  `rāja-`, `bhava-`, `deva-` lose `kṛ`, `rāj`, `bhū`, `div`; `mahā-` gains
  `mahat`, `mano-` `manas`, `rāja-` `rājan`); R7 1 (`āgatya`, the only word it
  changes, an absolutive: the rule is right). Lost verb roots: the four of
  R4, by design, and the junk `trai` of `atrātha` (R5). `roots`, `parts`,
  detailed unchanged.
- **R2, R1, R8:** R8 4 in every mode (`mahātmā`, `-ānam`, `-ānaḥ`, `-ānau` →
  `mahātman`, members `mahā`, `tman`). R1 22 in `roots`/`parts`, 24 in
  detailed and lemma mode: the 14 augment cases (`āgacchat`, `ānayat`,
  `āharat`, `āviśat`, `ārohat`, `āpatat`, `ābhavat`, `āsthāt`,
  `samāgacchat`, `samānayat`, `samāviśat`, `pratyāgacchat`, `āgacchan`,
  `samāgacchan`) and `parājayat` (lemma mode, and a surface in detailed);
  `āśiṣaḥ`/`āśiṣam`/`cāśiṣo` and its line (`ā` + `śās`, wrong),
  `ṛṣabhākhyam`, `kleśākhyānacalān` (lemma mode; `ā` + `khyā`, junk),
  `prabhāvayañchālākān` (`vā` for `av`, junk either way),
  `samyagabhinnaśivatājuṣaḥ` (`juṣ` for Huet's `ājivas`, better),
  `śrīmatparākhye` (`parā` + `khyā`, junk), `āditastrīn…` (`dā` for `dita`,
  junk). R2 changes no snapshot input: its residue is outside them (below).
  Lost verb roots, 4, all junk or corrections: `an` of `ānayat`, `av`, `am`,
  `vij`/`at`/`ad` of `āviśat`. "Changed without Heritage" is not empty, as
  expected for rules on the current tables: R1's current-table imperfects
  and aorists and R8, each word listed above.
- **Held-out segmentation** (1,497 tokens): lemma mode 0.7404 / 0.7436 / 897
  exact → 0.7383 / 0.7426 / 894, all from R1's whole-word branch (`ākhyān`,
  `ākhyam`, `āśiṣaḥ` gain a part `ā`); detailed 0.7273 / 0.7237 / 852 →
  0.7281 / 0.7244 / 854 (`ṛṣabhākhyam`, `eṣāmāśiṣaḥ` now exact). R0 had
  moved lemma precision 0.7401 → 0.7404.
- **R2's residue**, measured before coding: 694 indeclinable keys in
  `-s`/`-r`; for 244 the `-ḥ` spelling missed in `root_any_word`, 55 of them
  through `process()` too. After R2, 243 of the 244 resolve in `roots` and
  lemma mode (`duḥ` is left out on purpose).
- **R1's competitions** (`scratchpad/r1_compete.py`, lemma and `roots` mode
  over the 2,966 inputs): 8 whole words only Huet reads (right `ānayat`,
  `āsthāt`; better `ājuṣaḥ`; junk either way `ākhyam`, `ākhyān`, `āvayan`;
  wrong `āśiṣam`, `āśiṣaḥ`), and 17 remainders where the augment beat the
  reading as written (the participles and nouns the case file needs, and junk
  cuts of split tokens: `kṣaram`, `phalam`, `rajaḥ`). The default was kept.
- **R8's reach:** 169 of the 767 neuter-only `-an` stems are read; the other
  598 syncopate or have `ṇ` (known-errors.md, section 1).
- **Timing:** the Yoga Sūtra lines, `roots` mode, best of two in one process:
  1.93 s with R1 and R2, 1.81 s without; the 1,497 held-out tokens 7.25 / 7.43
  s with, 8.75 / 6.82 s without (noise; load average 3 to 5). The first take
  of `repairs-all` (160 s) ran under load; the second took 36.5 s.

**Case file**, `reached` per group:

| Group | Start | After R0 | After lemma repairs | After all | Floor |
|---|---:|---:|---:|---:|---:|
| augment | 22 | 22 | 22 | 25 | 21 |
| present-participle | 23 | 23 | 23 | 23 | 23 |
| non-finite | 13 | 13 | 14 | 14 | 13 |
| irregular | 29 | 29 | 29 | 29 | 29 |
| an-masculine | 2 | 2 | 2 | 6 | |
| tas | 28 | 28 | 28 | 28 | 28 |
| tas-lexical | 23 | 23 | 23 | 23 | |
| taddhita | 6 | 6 | 9 | 9 | |
| hyphen | 5 | 5 | 10 | 10 | |
| particles | 0 | 0 | 17 | 17 | |
| particles-controls | 2 | 2 | 2 | 2 | |
| feminine | 0 | 0 | 0 | 0 | |
| sandhi | 0 | 0 | 0 | 0 | |

No case is lost and every floor holds. Unreached and why: augment `ādatta` (a
noun of the forms table answers the whole word) and `abhyāgacchat` (through
the splitter, whose preverb table has no `ā`); tas `kramataḥ`, `balataḥ`,
`phalataḥ` and tas-lexical `itaḥ` (verb duals and a hit, the owner's
decision); feminine (R6 dropped); the rest are handoff 1's or the appendix's.

**Tests** (each module alone, fresh cache under `build/heritage/`, final
code; built = `PROCESS_SANSKRIT_DB_PATH=build/heritage/SQliteDB.sqlite`,
packaged = unset). All pass on both databases:
`test_lemma_repairs` 54 (packaged: 14 skipped), `test_lemma_mode` 89 (6
skipped), `test_word_cascade` 33 (5 skipped), `test_compound_members` 58 (1
skipped), `test_taddhita_derivation` 17, `test_prefix_segmentation` 29 (3
expected failures), `test_presplit_options` 30, `test_double_j` 19,
`test_heritage_lemma_mode` 18 (packaged: 18 skipped), `test_lemma_builder`
111, `test_heritage_lookup` 46 (packaged: 27 skipped), `test_heritage_builder`
41, `test_heritage_source` 27, `test_prefix_merge` 24, `test_final_av` 9,
`test_one_letter_roots` 19 (2 expected failures), `test_shared_verb_forms` 22,
`test_initial_ch` 8 (packaged: 1 skipped), `test_analysis_cache` 34,
`test_compound_preference` 12, `test_compound_inflection` 6,
`test_reference_comparison` 12, `test_long_input` 16, `test_avagraha` 27,
`test_parts_components` 10, `test_analysis_result_contracts` 13. One packaged
failure was fixed in the test: `AugmentTests` read `āgatya`, which needs the
tables; that check lives in `VerbBehindHeadwordTests.test_agatya`
(`NEEDS_TABLES`). Not run: the full suite, `tests/compound_members` (the
package; its `test_readings.py` compares lemma mode's members and should be
run once, by itself, since R3 and R8 add members), the splitter modules,
`test_update_database`, the WSMP and DCS evaluations.

**Pins changed.** None outside this handoff's own tests. In
`test_lemma_builder.py`, `NeuterDualTests` (R6's) became one test that both
readings stay. In `test_lemma_repairs.py`, `FeminineDualTests` now pins the
open state (the feminine is a lemma; `bhikṣuṇī` keeps `bhikṣu`; `madhunī`,
`akṣiṇī`, `jagatī`, `guṇavatī`, `mahatī` keep their base), replacing R6's
group test and its failing `madhunī` control, whose name was also wrong
(`madhunī` has a feminine row). The first agent's R0 pins in
`test_heritage_lookup.py` and `test_heritage_builder.py` are listed under
R0 below.

**Still open.**
- R1's whole-word default: decided by the owner on 2026-12-01, the narrower
  rule (the augment beats only a participle or verb reading of Huet); done
  in the fix round above.
- Finding 8 (R6), `ādatta`, `abhyāgacchat`, `yuvānam`/`yūnaḥ` in `roots` mode
  and the 598 `-an` stems R8 does not read (sections 1 and 7).
- Found on the way, not fixed: Huet's `-tas` lemmas keep Huet's nasal
  (`saṅkṣepatas` for the tables' `saṃkṣepatas`; section 8).
- Reported, not changed then: the prefix loop of `root_any_word` repeated
  the same four lines (prefix entries, record, stamp, return) twice; the fix
  round made every call site use one helper (`_with_prefixes`). `AGENTS.md`
  differs from `CLAUDE.md`; the coordinator syncs it.

**Files.** Added: `functions/exemplarDerivation.py`,
`functions/anStemDerivation.py`, `tests/test_lemma_repairs.py`. Changed for
this handoff: `functions/rootAnyWord.py`, `functions/lemmaAnalysis.py`,
`functions/wordCascade.py`, `functions/taddhitaDerivation.py`,
`utils/paradigm.py`, `utils/lexicalResources.py`, `utils/heritageSource.py`,
`utils/heritageBuilder.py`, `utils/heritageTables.py`, `utils/analysisCache.py`
(v16 and its comment), `tests/test_lemma_builder.py`,
`tests/test_heritage_lookup.py`, `tests/test_heritage_builder.py`,
`tests/heritage_fixtures.py`, `benchmarks/analysis-snapshot.json`; documents
`lemma-mode.md`, `heritage-morphology.md`, `prefix-segmentation.md` ("The
augment"), `taddhita-derivation.md` ("The masculine strong forms of `-an`
stems"), `known-errors.md` (sections 1, 7, 8), `local-cache.md`,
`final-av.md`, `CLAUDE.md`, and the READMEs of `tests/`, `functions/` and
`utils/`. The built database is `build/heritage/SQliteDB.sqlite`, importer
version 2 (log `build/heritage/build-run.log`); the packaged database is
untouched. Scratch scripts of the measurements are in the session's
scratchpad (`r6_narrow_scan.py`, `r6_lost.py`, `r2_residue.py`,
`r2_process.py`, `r1_compete.py`, `snap.py`) and may be gone.

**R0 in detail** (the first agent's notes, kept).
- Guard: `rootAnyWord.py` has `_retry_spellings` (the function's own retries:
  pausa, other `sam-`), which runs for every caller and is stored in the
  memo, and `_cascade_retry_spellings` (`velar_anusvara_spelling`, new in
  `lexicalResources.py`, shared with `WordCascade.resolve`), applied in
  `_direct_roots` only under `root_any_word(anusvara_retry=True)`. The
  cascade's whole-word call passes it, and it is passed down every retry and
  stripped remainder; a split token is asked without it. The memo does not
  depend on who asked first.
- Hit class: in `HitReadings.build` (`heritageBuilder.py`) the headword test
  reads a nasal-renamed stem in Huet's own spelling (SQL function
  `heritage_nasal_rename`); overrides keep their names. Rebuilt at 11:09.
- Tests: `RetryGuardTests`, `HitClassRenameTests`; in
  `test_heritage_lookup.py` the toy tests cover the split token, the memo
  order and the own retries, and the pin
  `test_the_anusvara_spelling_of_the_tables_comes_before_huet` passes
  `anusvara_retry=True`; in `test_heritage_builder.py`
  `test_a_stem_the_nasal_rule_renamed_is_no_lexeme`. Two fixture rows were
  added (`kiñcana`/`kāñcana`, the override `pratyac`), so the pin
  `test_a_lexeme_the_tables_do_not_decline…` expects
  `[("bhuvaḥ","bhū"), ("pratīcaḥ","pratyañc")]`.

**Learned.** An Edit on `wordCascade.py` can fail on a non-breaking space in
a comment (replaced). Do not edit library files while a snapshot runs (some
modules are imported lazily). Snapshot timings depend on the machine's load;
compare timings within one process.

## The task in one paragraph

A search index built on lemma mode reported eight classes of errors
([lemma-search-findings-2026-11-28.md](lemma-search-findings-2026-11-28.md)).
Handoff 1 imported Gérard Huet's morphology and closed the gaps in the forms
tables (participles, irregular stems, `-tas` adverbs, absolutives). What is
left are rules: fused particles, hyphenated compounds, the augment after a
preverb in `-ā`, members for derived `-tā`/`-tva` words, a feminine that is
also a neuter dual, a verb form hidden behind a headword, and the masculine
forms of some `-an` stems. You make these eight repairs, in the order below,
after R0, two small defects handoff 1 left.
The appendix lists what was judged unrealistic. Do not attempt those.

**Done means:** each repair has its tests, the groups of
[`benchmarks/lemma-search-cases.json`](../benchmarks/lemma-search-cases.json)
it owns are reached (the file names the owner of each group in `handoff`),
every changed word of the snapshot is explained by one repair, and the
documentation is written.

## Before you start

1. Read [lemma-mode.md](lemma-mode.md) (the contract and its rules, rule 11
   included) and [heritage-morphology.md](heritage-morphology.md), which
   handoff 1 wrote.
2. Read the `## Status` section of [huet-merge-handoff.md](huet-merge-handoff.md):
   what handoff 1 built, where it departed from its plan, its measurements,
   and what it left wrong. Section 8 of [known-errors.md](known-errors.md)
   lists the open Heritage defects.
3. **Measure the case file again**, with the snapshot tool handoff 1 added
   (`scripts/analysis_snapshot.py`, configured by
   `benchmarks/analysis-snapshot.json`; the runs and diffs are named there).
   The `before` values in the case file are 1.8.0. As handoff 1 left it, the
   floors read: augment 22, present-participle 23, non-finite 13, irregular
   29, tas 28, tas-lexical 23, an-masculine 2; the groups this handoff owns
   are where 1.8.0 left them. Your baseline is your own measurement, not this
   text.

## State of the tree, and the rules

- Branch `main`, with uncommitted work, including all of handoff 1. **Do not
  commit, stash, reset or switch branches.**
- Rules are in `CLAUDE.md`. The ones that bite here: tests before code;
  `uv run python`; classes and `utils/`, no duplicated code; if you find a
  dysfunctional pattern in existing code, report it and do not fix it on the
  way; document the change in `documentation/` and keep only a pointer in
  `CLAUDE.md`.
- **Memory.** One job at a time. Do not run the full suite,
  `tests/compound_members`, the WSMP or DCS evaluations, or anything with
  worker processes; say in your report if one is needed. Targeted test modules
  and the snapshot tool are fine.
- **The database.** The Heritage tables are in the copy handoff 1 built,
  `build/heritage/SQliteDB.sqlite`, read through `PROCESS_SANSKRIT_DB_PATH`.
  Do not write to `process_sanskrit/resources/SQliteDB.sqlite`. Point
  `PROCESS_SANSKRIT_CACHE_PATH` at a file under `build/`, or pass
  `cached=False`.
- **No new table and no new import.** R0 may rebuild the copy with the
  existing importer (`uv run python tools/build_heritage_morphology.py`, about
  90 s); nothing else here needs a build. If a repair needs a new table, stop
  and report: the search side asked for one release, and it rebuilds a
  5.8M-line index for each.
- **Other sessions of the owner may edit this tree.** On 2026-11-30 one
  removed the package-wide warning filter (`process_sanskrit/__init__.py`,
  `documentation/warnings.md`) and replaced the dead `ch` retry of
  `WordCascade.resolve` (`read_initial_sandhi`, `documentation/initial-ch.md`).
  Keep those changes. Re-read a file just before editing it, check the
  modification times of `process_sanskrit/` before and after each snapshot,
  and take a run again if something changed during it. If you see another
  session's edits, do not undo them; report them.
- No `code-quality-reviewer` agent is defined here. Finish with an independent
  review by a general-purpose agent; give it the diff, not your conclusions.
- The version bump and the release are the owner's.

## Decisions the owner took (2026-11-30)

| Question | Decision |
|---|---|
| A verb form whose whole word is a headword | The preverb split is kept and the headword is added: `āgatya` gives `ā` + `gatya` (`gam`, `āgam`, `āgatya`). Nouns keep the whole-word rule |
| Fused particles | A closed table splits them, `nāsti`, `naiva` and `nāpi` included |
| Hyphenated compounds | The joined word is not looked up; the segments are read as stems |
| Output shape | Unchanged: `word`, `parts`, `form`, `lemmas`, optional `members` |
| R6, decided after the first attempt (2026-11-30) | As first built, R6 also dropped real neuter duals (`akṣiṇī` lost `akṣi`, `madhunī` lost `madhu`). Narrow it: drop the neuter dual only when its base also has a masculine paradigm (an adjective: `bhikṣu`, `yogin`). List every form the narrowed rule removes. If a real neuter dual is still lost, drop R6 altogether: `bhikṣuṇī` keeps `bhikṣu`, finding 8 stays open, and the `feminine` group is recorded as not attempted |

Contract points that still hold: no `known` flag; a preverb is an ordinary
part; a verb is never re-joined with its preverb; nothing is truncated or
dropped silently; `LemmaBuilder` never modifies an entry it reads and never
calls `clean_results`; a part is never modified once made.

## The repairs, in order

R0 finishes handoff 1 and goes first. R5, R6, R3, R4 and R7 change lemma mode
only. The earlier lemma-only pass needed no cache bump; check
[local-cache.md](local-cache.md) that nothing lemma mode writes to the
persistent cache changes, and bump if it does. R0, R2, R1 and R8 change
`root_any_word`, the cascade or the tables, so every mode: they share one bump
from `hybrid-morphology-v15` (handoff 1) to `hybrid-morphology-v16`
(`utils/analysisCache.py`, with a comment line, and the documents that quote
the value), made once, before the first of them lands.

### R0. Two defects handoff 1 left (known-errors, section 8)

Both come from the class-nasal rule of handoff 1 and are small.

- **The retry guard holds Huet back for spellings nothing reads.** Huet is
  not read for a word when the current tables have a spelling of it that a
  later retry would reach (`rootAnyWord._retry_spellings`). The anusvāra
  spellings were added to that guard, but the only anusvāra retry in the code
  is the cascade's `ṅ` → `ṃ` on a whole word. For `ñ`, `ṇ`, `n`, `m`, and for
  every split token, the guard defers to a spelling no step ever looks up, so
  neither source answers. Four inputs of the snapshot: `dvandvānabhighātaḥ`
  (the line and the word; Huet's `dvandvān` is withheld because `dvaṃdvān` is
  in the current tables, and the retry then reaches Huet's feminine
  `dvandvām`), `kiṃcidvivṛddhasya` (`ki` + `cit`), `ahaṅkārādeva`
  (`ahaṅkāra` + `at`|`ad` + `eva`). Rule: the guard holds only spellings
  that a later step of the same call actually tries. The lemma rename of
  handoff 1 already reports Huet's class-nasal stems under the current tables'
  spelling, so letting Huet answer costs no spelling. Say how you told the
  cascade's whole-word call from a split token, and list what changes.
- **The rename admits four lexemes to the hit class**, 66 forms:
  `nikuṃbhilā`, `śyainaṃpātā`, `asūryaṃpaśya`, `kiṃcana`. Visible as
  `kāñcanacchāye` gaining `kiṃcana`. The class is read beside a hit, and the
  owner chose its tightest definition to keep noise out. Find why the rename
  lets them through (the class tests the stem against the current tables;
  test the stem as Huet spells it, the renamed one, or both, whichever keeps
  them out without dropping a lexeme the class had), rebuild the copy, and
  check the class count against handoff 1's 127 lexemes / 1,338 forms.

Tests: the four inputs, `kāñcanacchāye` without `kiṃcana`, and the
`ToyTablesLookupTests` of `tests/test_heritage_lookup.py` extended to a split
token.

### R5. Fused particles (finding 7)

`ceti` is `ca iti`, `cāpi` is `ca api`, and they come back as one unknown or
wrong word (`cāpi` gives `cāpin`). Of 78 pairs of two common particles, 20 are
wrong today, among them `tathaiva` (read as `tatha` + `iva`), `athāpi`,
`atraiva`. The 17 checked ones are the `particles` group of the case file.

- A closed table `FUSED_PARTICLES` in `utils/lexicalResources.py`: the fused
  word and the words it stands for. No rule, no productive sandhi: every row
  is a form you checked.
- Read it in `LemmaAnalyzer._analyse`, **before the cascade**, and return the
  parts of the pieces directly (`self._parts(piece)` for each). Do not pass
  the fused word through `LemmaBuilder.finished`: `nāsti`, `naiva`, `nāpi` and
  `vāpi` are Monier-Williams headwords, and `with_typed_headword` would put
  them back as one part. `cāpi` is a hit in the forms table and `nāsti`,
  `naiva` are indeclinable rows, so the cascade would answer first.
- The cascade reads a final `-y` as `-i` (`read_final_sandhi`); decide whether
  `cety` and `nāpy` are looked up the same way, and test what you decide.
- `nātha` and `veti` look like two particles and are words (`nātha`; the verb
  `vī`). They are the `particles-controls` group and must not change. Check
  every row you add against the dictionaries this way.
- Lemma mode only. The other modes are not touched.

### R6. A feminine that is also a neuter dual (finding 8)

**Owner's decision of 2026-11-30 applies; see the decisions table.** The
rule below is the first version, which proved too wide.

`bhikṣuṇī` gives `bhikṣuṇī` and `bhikṣu`. The finding suspects a feminine
rule; it is not one. The forms table has `bhikṣuṇī` as the neuter dual of
`bhikṣu` (the `n_u` row), and so for `yoginī` (`yogin`), about 200 forms.

- A filter on the entries before `LemmaBuilder._lemmas` reads them: drop a
  neuter entry whose tags are all dual when another entry's lemma equals the
  form. The predicate goes in `utils/paradigm.py`. The filter builds a new
  list; it does not modify the entries.
- Run `tests/test_compound_members.py` afterwards: `PieceLemmas` uses the same
  builder.
- The `feminine` group of the case file: the feminine is a lemma, the base is
  not.

### R3. Members for a derived `-tā` or `-tva` word (finding 4)

`svarūpatvam` has members `svarūpa`, `tva` because Monier-Williams lists it.
`pratiprasavatvena` is rebuilt by `TaddhitaDeriver`
(`functions/taddhitaDerivation.py`) and has none.

- `WordResolution` (`functions/wordCascade.py`) gains an optional `derived`,
  the `DerivedForm` the deriver returned (it has `base` and `suffix`), set
  where the cascade returns the DERIVED stage.
- `LemmaBuilder.from_resolution`, DERIVED branch: the part has members
  `[base, suffix]`.
- The pinned builder test passes no `derived` and keeps "no members".
- [known-errors.md](known-errors.md), section 4, warns about suffix members
  (`tattva` as `tat` + `tva`). This repair only covers a word no dictionary
  lists, whose base is a headword, which is what the deriver already
  requires. The findings accept that.
- The deriver stays after the whole-word dictionary lookup and out of
  `root_any_word` (`CLAUDE.md`, last caution). A derivative inside a compound
  (`niṣyandatāvāda`) stays open.

### R4. Hyphenated compounds (finding 5)

`kuru-kṣetre` gives `kṛ` | `kuru` + `kṣetra`: the segment before the hyphen is
read as a free word, so the imperative of `kṛ` is a lemma of the Gītā's first
line. A segment before a hyphen is a stem.

- In the hyphen branch of `LemmaAnalyzer._analyse`, a non-final segment:
  1. loses its verbal readings (`is_verbal_entry`): `kuru` keeps `kuru`,
     `bhava` keeps `bhava`, `rāja` keeps `rāja`;
  2. gains its citation form, **added, never replacing** what it has: `manas`
     for `mano` (`CompoundForms.citation`, `utils/compoundMembers.py`), and
     the stem of Huet's compound-initial form, `rājan` for `rāja`, `mahat` for
     `mahā` (`HeritageLookup.compound_initial_stems`,
     `functions/heritageLookup.py`).
- Added, not replaced, because rule 9 gives the joined word `rājapuruṣa` the
  members `rāja`, `puruṣa`. A hyphenated query must still match a line indexed
  from the joined word.
- A segment is memoised by `_parts` under its own spelling, and the same
  spelling as a free word keeps its verb (`kuru` alone is still `kṛ`). The
  non-final reading needs its own key.
- The final segment is read as today. The joined word is not looked up:
  `tests/test_lemma_mode.py` pins `upa-gacchati` (two parts, no key across the
  hyphen) and `dharma-kṣetra`, and both must hold.
- `+` is split like `-` today. Read
  [pre-split-compounds.md](pre-split-compounds.md) and treat the two alike
  unless it says otherwise.
- A property test: for a sample of Monier-Williams compounds with two members
  `a`, `b`, the input `a-b` gives parts whose lemmas contain both.
- Lemma mode only.

### R7. A verb form hidden behind a headword (finding 1)

`āgatya` is a Monier-Williams headword. After handoff 1 `gatya` resolves to
`gam`, the stripper finds `ā` + `gatya`, and rule 7 of
[lemma-mode.md](lemma-mode.md) then replaces the split with the whole word. A
search for `gam` misses it.

- `LemmaBuilder.from_lookup`: where the whole word is a Monier-Williams or
  Apte headword and the stems are verbal entries (finite, absolutive or
  infinitive: `is_verbal_entry` as handoff 1 extended it), keep the preverb
  parts and the stem part, and add the headword to the stem part's lemmas.
- `LemmaBuilder.with_typed_headword`: several parts give way to one part
  today. When the parts are preverbs followed by a verbal part, keep them and
  add the word to the last part instead. A part does not record that it is
  verbal; an internal flag like `preverb`, not exported by `as_dict`, would do.
- Nouns keep the whole-word rule. `sev`, `samādhāv` and `virati` are pinned
  and must not change.
- Expected: `āgatya` gives `ā` + `gatya` with `gam`, `āgam`, `āgatya`. List
  every word of the snapshot this changes, and read the list: the rule is
  right only if the lost whole words were verb forms.

### R2. A final `ḥ` that stands for `s` or `r` (finding 3)

The forms table files indeclinables under their `s` or `r` spelling
(`svarūpatas`, `punar`, `bahis`, `uccais`). `yogato` reaches `yogatas`;
`yogataḥ` did not. Handoff 1 reads Huet under the pausa spelling, which closes
most of this.

- **Measure the residue first**: words in `-ḥ` that still miss, whose `-s` or
  `-r` spelling is an indeclinable row of the current table. If it is empty or
  a handful, drop R2 and say so.
- Otherwise: a retry of its own in `root_any_word`, for a missed word in
  `-ḥ`, against indeclinable rows only. Not through `variableSandhi`:
  `pausa_readings` shares that map with the compound members.
- A productive `-tas` rule (base + `tas` for a word nobody lists) only if the
  snapshot still shows a residue after that. It is probably not worth a
  deriver.

### R1. The augment after a preverb in `-ā` (finding 1)

`ā` + `agacchat` is written `āgacchat`, so the augment is hidden. After
handoff 1 `āgacchat` reaches `gam` through the neuter participle `gacchat`,
which is the wrong form, and the other persons, the middle and the aorist do
not resolve at all (`ādatta`, `āsthāt`, `ānayat`, `samānayat`).

- In the prefix loop of `root_any_word`: for a prefix ending in `ā`, try `a` +
  remainder first, and accept the result only if it is an augmented finite
  verb (imperfect, aorist, conditional). A new predicate `is_augmented_verb`
  in `utils/paradigm.py`.
- **A whole-word Huet reading may answer first.** `ānayat` is also a causative
  form of `an` in Huet, and a whole-word reading comes before the prefix
  loop. With the tables `samānayat` gives `sam` + `ānayat` (`an`, `saman`), a
  verb root lost, and `āsthāt` gives Huet's noun `āsthā`. Default: the augmented preverb analysis wins over a whole-word reading
  that only Huet gives, and in lemma mode the Huet lemma is kept as one more
  lemma of the stem part. List every word where the two compete, and report
  the count before you settle this.
- **Do not add `ā` to the `prefixes` list in `functions/inflect.py`.** It is
  one of four preverb tables that already disagree
  ([unification-handoff.md](unification-handoff.md)). Forms that need it
  (`abhyāgacchat` through the splitter) stay open; list them.
- The `augment` group of the case file. Every mode changes; this is under the
  bump.

### R8. Masculine forms of `-an` stems (known-errors, section 1)

`mahātmā` gives `maha` + `atma`. The forms table has 767 `-an` stems with the
neuter paradigm only; the masculine strong forms are not rows, and Huet does
not have `mahātmā` either. `yuvānam` and `yūnaḥ` come from Huet after handoff
1.

- A second exemplar deriver, after the dictionary miss in
  `WordCascade.resolve`, beside the `-tā`/`-tva` one: the masculine strong
  forms (`-ā`, `-ānam`, `-ānau`, `-ānaḥ`) of a stem the table has as `n_an`,
  with the endings read off an exemplar masculine row, as `TaddhitaDeriver`
  reads its endings off an exemplar. The two share a base class; do not copy
  the first.
- It runs last, like the first, so an attested word never reaches it.
- The `an-masculine` group; then rewrite section 1 of
  [known-errors.md](known-errors.md). Its "Test once fixed" line is your
  test, in `roots` and `lemmas` modes. `yuvā` is a hit under another reading
  and stays (appendix).

## Tests first

One test class per repair, written before its code. Read the word lists from
the case file; do not copy them. Each repair also needs its negative cases:
the controls of R5, a free `kuru` for R4, a noun for R7, an unaugmented form
for R1, a neuter `-an` stem for R8.

Tests that need the Heritage tables skip, with a clear message, on a database
without them.

Existing pins to keep in view: `tests/test_lemma_mode.py`,
`tests/test_lemma_builder.py`, `tests/test_word_cascade.py`,
`tests/test_taddhita_derivation.py`, `tests/test_compound_members.py`,
`tests/test_prefix_segmentation.py`, `tests/test_presplit_options.py`. If a
pin has to change, change it deliberately and say what it became. Do not
loosen an assertion.

## Verifying

1. The snapshot tool, all four modes, before any change.
2. After R0: every difference in every mode is accounted for by R0. This
   snapshot is the baseline for step 3.
3. After R5, R6, R3, R4, R7: `roots`, `parts` and detailed output are
   identical to that baseline. Every lemma-mode difference is accounted for by
   one repair.
4. After R2, R1, R8: every difference in every mode is accounted for by one
   repair. A word that changed for no named reason is a defect.
5. The case file, per group, before and after. No case of handoff 1's groups
   may be lost.
6. The test modules handoff 1 ran (the table in its Status section), one at a
   time, on the built database and on the packaged one.

## Documentation to write

- [lemma-mode.md](lemma-mode.md): rule 7 for verb forms, the fused particles,
  hyphenated segments, the members of a derived word, the feminine filter.
- A document for the augment and one for the `-an` deriver, or sections in
  [prefix-segmentation.md](prefix-segmentation.md) and
  [taddhita-derivation.md](taddhita-derivation.md) if they fit there.
- [known-errors.md](known-errors.md): remove what you fixed, add what you
  found and left.
- Pointers in `CLAUDE.md`; a line in `tests/README.md` for new test files.

## What to hand back

A report with: the files added and changed; per repair, what changed in the
snapshot, with counts and examples; the case file before and after, per
group; the pins you changed; R2's residue and what you decided; the words
where R1 competes with a Huet reading; what you did differently from this
plan and why; and what is still wrong. State failures plainly.

## Appendix: repairs not to attempt

Each was looked at and judged too hard, or not the library's to decide. They
are recorded so the next attempt does not start from zero.

**Sandhi splits (finding 6)**

- `janmādyasya`, `īśāvāsyamidaṃ`. The split chosen is a valid reading
  (`janma` + `ādyasya`). Nothing inside a single word decides it; a line typed
  with spaces (`janmādy asya`) already works.
- `tadañjanatā`, `karmaṇyevādhikāraste`. Right on the split-ranker trial
  merge, wrong on main ([known-errors.md](known-errors.md), section 6). They
  wait for that merge, which is a project of its own.
- `tadañjanatā` against Yogasūtra 1.41. The line has `tatsthatadañjanatā`,
  whose members are `tat` + `stha` + `tadañjanatā`. Matching it needs members
  of members.

**Roots that cannot be linked (finding 1)**

- Participles with no rule: gerundives in `-ya` and `-anīya`, perfect
  participles, participles in `-na`, denominative past participles (4,792 of
  the 14,735 stem kinds in the Heritage data). They stay at their stem.
- Infinitives and absolutives that the current table already has as a rare
  noun: `kartum` (`kartu`), `kṛtvā` (`kṛtvan`), `utthāya` (`uttha`); 27
  infinitives and 483 absolutives. Left as the noun, by the owner's decision:
  Huet is read on a miss only.
- Prefixed participles and absolutives the current table lists as words
  (`āgata`, `ādāya`). The root link has unprefixed stems only; peeling the
  preverb from a lemma and then linking is a separate piece of work.

**Irregular forms behind another word (finding 2)**

- Words the current table declines incompletely, where the missing form is a
  hit under another word: `āpaḥ` and `adbhiḥ` (`ap`), `śriyā` (`śrī`), `yuvā`
  (`yuvan`), `śreyāṃsam` (`śreyas`), `santam` and `sataḥ` (`sat`). They are
  outside the two hit classes of handoff 1. A hand list for the first class
  would take them, if the owner names them.

**Adverbs in `-tas` (finding 3)**

- The 242 forms that are also a verb dual (`balataḥ`, `phalataḥ`,
  `kramataḥ`). Left as the verb, by the owner's decision.

**Other**

- `anāśayam` as `an-āśayam`. Huet reads it as a form of `naś`, and a
  whole-word reading always beats a split.
- Fused particles outside the table: no productive rule.
- The joined headword of a hyphenated compound (`kurukṣetra` for
  `kuru-kṣetre`): the pins decline it, and the members already match.
- Queries typed without diacritics: the search side restores them.
- Choosing between homographs (`tata` or `tatas`): lemma mode gives both.

**Known gaps left as they are**

- The deriver inside a compound (`niṣyandatāvāda`).
- Affix and etymology members ([known-errors.md](known-errors.md), section 4).
- The member `tman` of `mahātman` (section 2).
- The four preverb spelling tables
  ([unification-handoff.md](unification-handoff.md)). R1 must not widen one of
  them.
