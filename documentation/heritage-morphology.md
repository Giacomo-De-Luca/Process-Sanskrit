# Huet's morphology: the `heritage_*` tables

Gérard Huet's Sanskrit Heritage platform publishes the morphology it generates
as an XML file. Its forms are imported into five tables of the lexicon
database. The library reads them where the current forms tables (`lgtab*`,
`vlgtab*`) miss a word: participles (`gacchan`), irregular stems (`panthāḥ`),
adverbs in `-tas`, absolutives and infinitives, causatives. In lemma mode it
also gives a participle its root and reads two classes of readings beside a
word the current tables answer.

The plan this implements is [huet-merge-handoff.md](huet-merge-handoff.md); its
Status section has the results of the first pass. The assessment that preceded
it is [huet-merge-assessment.md](huet-merge-assessment.md).

## The source

| | |
|---|---|
| File | `process_sanskrit/resources/HuetInflectionTables/SL_morph.xml.gz` (gitignored; provenance in that folder's README) |
| URL | <https://sanskrit.uohyd.ac.in/SKT/DATA/XML/SL_morph.xml.gz> |
| Version | Sanskrit Heritage Dictionary 3.84, 2026-09-30 |
| SHA-256 | `a6249412343fa81b15a798d83cef41d2bde76c6e31e5248d78d507bc1a189ea4` |
| Licence | Lesser General Public Licence for Linguistic Resources (LGPLLR), © Gérard Huet 1994-2026 |

One `<f form="...">` line per form and stem, in SLP1: every reading of the form
under that stem, then the stem (`<s stem="kf#1"/>`, homonym after `#`).
`HeritageSource` (`utils/heritageSource.py`) reads it one line at a time,
checks the SHA-256 first, and pins the inventory it was written for. The DTD is
older than the data (`fut2`, the `gn` attribute of `aor`, `inj`, `prs` and
`ppr`, gender `dei`, empty `<uf></uf>`, `<pv>` lines), so nothing is validated
against it; an element, attribute or line outside the pinned inventory raises
`HeritageInventoryError`.

Measured on this release:

| | |
|---|---|
| `<f>` lines | 1,289,204, of which 12,644 repeat an earlier line exactly |
| distinct forms | 1,024,519 (1,016,468 in the tables without the compound-initial ones) |
| readings | `na` 1,156,038, `pa` 931,368, `v` 193,773, `iic` 22,502, `iiv` 21,680, `uf` 13,992, `vu` 6,072 |
| `<pv form>` lines | 131, the preverb inventory; read past and counted |
| forms with `_` (hiatus) | 462, of 15 stems; skipped and counted (`_` is a pattern character here) |
| spurious `X-tā` rows | 545 (`svabhāvatas` as the masculine nominative of `svabhāvatā`); dropped |

## The tables

Built by `HeritageMorphologyBuilder` (`utils/heritageBuilder.py`):

```sql
heritage_metadata   (key, value)                  -- source URL, version, SHA-256, licence, copyright, import date, importer version, counts
heritage_stems      (stem_id, stem, homonym, kind, lemma, root_lemma, link_rule)
heritage_forms      (form, stem_id, paradigm, cells, rank)   PRIMARY KEY (form, stem_id, paradigm) WITHOUT ROWID
heritage_paradigms  (stem_id, paradigm, data)                PRIMARY KEY (stem_id, paradigm)       WITHOUT ROWID
heritage_hit_readings (form, stem_id, class)                 PRIMARY KEY (form, stem_id)           WITHOUT ROWID
```

- `form` is IAST in pausa (a final `s` or `r` is the visarga), as Huet spells
  it otherwise (class nasals). The primary key is the lookup index.
- `kind` is `nominal` (also the stems of compound-initial forms), `participle`,
  `root` (finite verbs, infinitives, absolutives) or `indeclinable` (the base
  of an adverb in `-tas`, or the indeclinable itself).
- `paradigm` names the table: `n.m`; `p.prim.ppr.para.1.m` (conjugation,
  participle, voice, class, gender); `v.ca.prs.op.para`, `v.prim.prs.1.pr.para`,
  `v.prim.tp.aor.5.para`, `v.prim.pas.pr`; `u.prim.abs`; `i.tasil`, `i.ind`,
  `i.prep`, `i.none`; `c.iic`, `c.iiv`.
- `cells` are indexes into the table read across, in the order of
  `NOMINAL_CASES` and `VERBAL_PERSONS` (`utils/paradigm.py`): 24 nominal cells,
  9 verbal ones, third person first. The builder checks that every form sits in
  each cell it names (`misplaced_forms`).
- `data` is the table: cells joined by `:`, alternatives by `/`, `''` for none.
- `rank` orders the readings of a form: the reading whose lemma is the form
  itself, then nominal, participle, finite, invariable, indeclinable,
  compound-initial; primary conjugation before secondary; then file order.
- No table carries `keys_iast`, `cleaned_body` and `components` together, so
  `WordListBuilder.discover_dictionaries` does not take one for a dictionary.

Sizes of this build (unchanged by the rebuild of 2026-12-01, which renamed 24
roots and the 274 participle links to them, and changed the rank of 4 form
rows, `dhyai` and `trai`, whose lemma now is the form itself): 46,482 stems (17,067 nominal, 14,735 participle, 13,765
indeclinable, 915 roots), 1,644,978 form rows, 114,919 paradigms, 1,377 hit
rows (1,338 lexeme, 39 indeclinable); with importer version 2 (2026-11-30),
1,311 hit rows (1,272 lexeme, 39 indeclinable). The database grows from 596,959,232 to
704,208,896 bytes (+107.2 MB; the plan expected 80 to 90 MB).

## Building the tables

```bash
uv run python tools/build_heritage_morphology.py
```

Settings are in `tools/heritage_morphology.json`: the source and its pinned
SHA-256, the database to copy (`source_database`) and the one to publish
(`database`, `build/heritage/SQliteDB.sqlite` by default), the reviewed files,
the report directory. The builder checks the checksum, copies the database to a
staged sibling of the target, drops and rebuilds the five tables there
(aggregating in SQL on the staged copy; Python holds one batch at a time), runs
`PRAGMA quick_check`, and publishes it with one atomic rename
(`utils/atomicFiles.py`). A failed build leaves the target untouched. The
current build took 92 s with a peak of 123 MB resident memory (264 s on a
loaded machine), and needs about twice the database size in free disk while
it runs. `HeritageSchema.IMPORTER_VERSION`
(now 2, `utils/heritageTables.py`) is what "current" means for an installed
database; bump it when the tables or their rules change. Version 2
(2026-11-30) changed the lexeme hit class (below); a database built by
version 1 reads as stale tables. No database with tables had been released,
so the root renames of 2026-12-01 (above) were built under the same version
2, and the first release asset with the tables, `v1.0.3`, carries version 2
(`RELEASE_HERITAGE_IMPORTER_VERSION`, [database-setup.md](database-setup.md)).
That module holds what the importer and the runtime share (the DDL, the
version, the one check of an installed database's state and its wording,
`HeritageSchema.describe`, `HeritageParadigm`, and `HeritageSpelling`, the
pausa spelling, the class nasal and the lookup keys), and loads no build
tooling: `import process_sanskrit` loads neither `heritageBuilder`, whose
`resource` import is Unix only, nor the XML reader `heritageSource` (pinned by
`ImportFootprintTests`). `HeritageSpelling` moved there from `heritageSource`
on 2026-12-01; none of its rules is the same function as the pausa helpers of
`utils/lexicalResources.py` (`read_final_sandhi` keeps a final `s` and reads
`y`, `v`, `d`, `āv`; nothing there reads a visarga back as `s`/`r`), so
nothing was merged.

The build runs on any SQLite the Python standard library ships: the two
ordered concatenations (the cells of a reading, the forms of a cell) are a
Python aggregate (`OrderedConcat`, `heritage_ordered_concat`), since an
`ORDER BY` inside `group_concat` needs SQLite 3.44. The source file is hashed
once (`HeritageSource.verified`), before the database is copied.

The reports (in `build/heritage/reports/`):

| File | What |
|---|---|
| `import-report.json` | counts, timings per phase, sizes, peak memory |
| `lemma-candidates.tsv` | Huet stems under a name the current tables lack, with the current lemma their forms share (661 rows before the root renames, 70 of them roots of 46 stems; 263 rows shared half their forms or more, 24 of those roots: `hū`/`hve`, `praś`/`prach`, `dhyā`/`dhyai`. Since the 24 renames of 2026-12-01: 621 rows, 30 of them roots of 22 stems, 246 sharing half their forms or more, 7 of those roots; the owner reviewed them and left them) |
| `participle-links.json` | links by rule, unlinked stems by kind with examples, stems with several roots, withheld links |
| `hit-lexemes.tsv`, `hit-indeclinables.tsv` | the two hit classes, form by form, with the current lemmas of each form |

### Lemma names (`LemmaReconciler`)

- **The nasal.** Huet writes the class nasal before a stop of its class
  (`saṅkara`, `sañjñā`, `ahaṅkāra`, `kiṅkara`); the current tables and
  Monier-Williams often write the anusvāra (`saṃkara`, `ahaṃkāra`,
  `kiṃkara`). The current tables decide first: Huet's spelling stays when it
  is theirs (the root `sañj`); otherwise an anusvāra spelling
  (`HeritageSpelling.anusvara_spellings`, fewest changes first) that is a lemma
  of the current tables, or else a Monier-Williams or Apte headword while
  Huet's spelling is none, is the lemma (199 stems in `saṃ-`, 349 elsewhere). The form keys keep
  Huet's spelling; a word with an anusvāra before a stop is also looked up with
  the class nasal (`HeritageSpelling.keys`), so `saṃkaraḥ` and `saṅkaraḥ` both
  find it. Checked on the build: no reported lemma is left in a class-nasal
  spelling whose anusvāra spelling the rule would choose. What is left is the
  rule's two exceptions: 613 lemmas the current tables spell with the class
  nasal (`abhyantara`, `acintya`, `sañj`), and 28 that are headwords in both
  spellings (`pañcan`/`paṃcan`, `andha`/`aṃdha`). The rule's effect on the
  snapshot is under *Measurements*.
- **Other names** are renamed only by `tools/heritage_lemma_overrides.tsv`
  (columns `huet_stem`, `homonym`, `kind`, `lemma`, `note`; `*` for every
  homonym). It holds:
  - `pratyac` → `pratyañc` and `anaḍvah` → `anaḍuh`, nominal (Monier-Williams'
    names; the forms tables have neither word);
  - **24 roots** (owner, 2026-12-01), each renamed to the name the current
    verb tables give the same root: `dhyā` → `dhyai`, `śyā` → `śyai`, `trā` →
    `trai`, `mlā` → `mlai`, `styā` → `styai`, `pyā` → `pyai`, `glā` → `glai`,
    `kṣā` → `kṣai`, `hū` → `hve`, `vyā` → `vye`, `praś` → `prach`, `bhṛjj` →
    `bhrajj`, `mlecch` → `mlech`, `mūrch` → `murch`, `dṛh` → `dṛṃh`, `sphā` →
    `sphāy`, `umbh` → `ubh`, `śū` → `śvi`, `sā` (homonym 1) → `so`, `śā` →
    `śi`, `sīv` → `siv`, `und` → `ud`, `dīv` (homonym 1) → `div`, `in` →
    `inv`. **The reason is search, not grammar**: the output feeds a search
    index, so a root must come out under one name whichever table answered.
    Before, `dhyāyati` (current tables) was `dhyai` and `dhyātvā` (Huet) was
    `dhyā`. The homonym of each row is the candidates report's. A row of kind
    `root` renames the one stem Huet files the root's finite forms,
    absolutives and infinitives under, and the participle linker, which runs
    after the overrides, links a participle to the new name (`dhyāta` →
    `dhyai`; `RootOverrideTests`).

  The other candidates of the report were reviewed by the owner and left as
  they are. The plan's `ṛc` → `arc` stays **not applied**: the verb table
  files `arcati` under the stem `arc` but reports the root `ṛc` (`refs`
  `38696,ṛc`), so both tables already give `ṛc`, and the rename would split
  one root's forms between two names.

### The participle link (`ParticipleLinker`)

Huet names no root for a participle. A rule builds a form of the same root
from the stem and looks for it under a root, in the same conjugation:

| Participle | Rule | Stems linked |
|---|---|---:|
| present, future active (`-at`) | stem + `i` / stem - `t` + `nti` is finite | 2,722 / 111 |
| present, future middle (`-amāna`, `-āna`) | stem - suffix + `ate` / `e` | 2,149 / 1 |
| present passive (`-yamāna`) | stem - `amāna` + `ate` | 1,279 |
| past passive (`-ta`, `-ṭa`, `-dha`, `-ḍha`) | stem - `a` + `vā` is an absolutive | 746 |
| past active (`-tavat`) | stem - `avat` + `vā` | 629 |
| gerundive in `-tavya` | stem - `avya` + `um` is an infinitive | 1,397 |

9,034 of the 14,735 participle stems are linked (the plan measured 9,943;
requiring the same conjugation may explain part of the gap). Gerundives in
`-ya` and `-anīya`, perfect participles, participles in `-na`, causative past
participles (`bhāvita`: the causative absolutive is `bhāvayitvā`) and 449
future middle participles without a middle future in Huet stay unlinked; no
rule is invented for them. 363 stems link to two roots (`akta`: `añc`, `añj`),
stored comma-joined. Two exclusions follow:

- no root for a participle whose masculine nominative is a lexical
  indeclinable of Huet whose lemma is a headword, whether or not the current
  tables make it a hit: `tata`, `yata`, `rājita` and `ita` (`tataḥ` is
  `tatas`, not `tan`; `itaḥ` is `itas` or a dual of `i`, and the verb dual is
  why it is no hit row, not why it would deserve the root);
- `tools/heritage_link_exclusions.tsv`, by lemma: a pronoun or indeclinable
  homograph unrelated to the root. `yat` (the pronoun, and the verb `yat`
  "strive"; Huet's `yat` is the participle of `i`, and a search for `i` must
  not hit every relative clause), `uta` (the particle, linked to `vā`
  "weave"), `camat` and `caṭat` (sound words), `janat` (a ritual exclamation).
  Kept on purpose: `bhavat` (the pronoun and the participle of `bhū`, which the
  plan names), `sat` (`as`), `dravat` (`dru`), and `bhītavat`, `bhūtavat`,
  `ghṛtavat`, `mṛtavat`, whose adverb in `-vat` is built on the same
  participle.

The link is by lemma, and lemma mode reads it only for a lemma a nominal or
participle entry gave: a verb's root (`yatate` is `yat`), a typed headword or a
key never gains a participle's root (`LemmaPart.nominal`).

### The two hit classes (`HitReadings`)

Read in lemma mode only, beside the reading the current tables give:

- `lexeme`: a nominal Huet stem (no participle) that is a Monier-Williams or
  Apte headword; that no current paradigm reports as its lemma; that is the
  stem of no `lgtab1` row, compared with the component hyphen removed
  (`vi-tṛṣṇā` is `vitṛṣṇā`); read only for its forms that are nominal hits
  (`lgtab2`) under another lemma, vocative-only forms left out. `bhuvaḥ` is
  `bhuva` and gains `bhū`; `divi` gains `div`, `śunaḥ` `śvan`, `dvāri` `dvār`.
  **123 lexemes, 1,272 forms** since importer version 2 (127 and 1,338
  before; the plan counted 143 and 1,371). The largest are `mādṛś`,
  `etādṛś`, `div`, `viṣvac`, `udac`, `bhū`, `śvan`, `pathin`.
- `indeclinable`: a form that is a hit under a nominal lemma and that Huet has
  as a lexical indeclinable whose own lemma is a headword, unless the verb
  table has the form (`balataḥ` stays the verb) or its current readings
  already give that lemma: `tataḥ` is `tata` and gains `tatas`. **39 forms**
  (the plan counted 38).

A preverb is never a hit row. The definition reaches `api` (the forms table
files it under `apya` and `ap`), which `root_any_word` answers before any table
is read; the builder leaves it out, reports it, and fails if one is ever
written.

**The owner narrowed the lexeme class on 2026-11-30.** The plan's definition
(no current paradigm reports the stem as its lemma) gave 324 lexemes and 5,756
forms. 223 of those lexemes (4,605 forms) were variant stems of a word the
tables have, mostly feminine `-ā` stems the tables decline under the `-a`
headword (`dhāraṇā`, `avidyā`, `bhāvanā`, `japā`). For search that is noise:
`bhāvanam` gained `bhāvanā`, `japaḥ` gained `japā`, and `vitṛṣṇasya` gained
`vitṛṣṇā` and lost its members. Four pinned tests failed for this reason. The
two added conditions remove the noise:

- the stem test leaves out a variant stem the tables decline under another
  headword (`japā`, `bhāvanā`);
- the nominal-hit test leaves out forms that only the verb table has
  (`apaśyat`, `atiṣṭhat`).

The stem test must fold the component hyphen: 211,210 of the 289,361 `lgtab1`
stems carry one. Compared exactly, the same definition gave 171 lexemes and
2,491 forms and kept `vitṛṣṇā`. With the hyphen folded the class comes close
to the plan's count. The four tests pass.

Four lexemes (66 forms) entered the class only through the nasal rename.
Monier-Williams writes them with the anusvāra and the current tables with the
class nasal, so the renamed lemma no longer matched the tables' stem. Three are
variant stems (`nikuṃbhilā` beside `nikumbhila`, `śyainaṃpātā` beside
`śyainampāta`, `asūryaṃpaśya` beside `asūryampaśyā`). The fourth, `kiṃcana`,
entered by a coincidence: its feminine accusative `kāñcana` is also the word
for gold, and `kāñcanacchāye` gained `kiṃcana`. **Importer version 2 keeps them
out** (2026-11-30): the headword test of `HitReadings.build` reads a stem the
nasal rule renamed in Huet's own spelling (the SQL function
`heritage_nasal_rename`), while the overrides keep their names (`anaḍuh`,
`pratyañc` stay). No lexeme the class had is lost. Pinned by
`test_a_stem_the_nasal_rule_renamed_is_no_lexeme` and `HitClassRenameTests`.

## Reading the tables (`HeritageLookup`)

`functions/heritageLookup.py`: `HeritageParadigm` turns a stored reading into
the five-field entry every consumer reads, and `HeritageLookup` runs the
queries and keeps, per database engine (`EngineCache`, emptied by
`_reset_reference_state`), whether the tables are current, the participle links
and the hit forms.

| Kind | `entry[0]` | Type (`resources/type_map.tsv`) | `entry[2]` | `entry[3]` |
|---|---|---|---|---|
| nominal | the lemma | `hn_m`, `hn_n`, `hn_f`, `hn_x` | from `cells` | 24 cells |
| participle | the participle stem | `hp_<kind>[_<voice>]_<gender>` | from `cells` | 24 cells |
| finite verb | the root | the existing code (`pre-1a`, `opt-ca`, `aor-a`), else new (`pre-da`, `pfu-a`, `sub-a`, `pre-11a`) | from `cells` | 9 cells |
| absolutive, infinitive | the root | `ind_abs`, `ind_inf`, `ind_cabs`, `ind_cinf`, `ind_dabs`, `ind_dinf` | None | `[form]` |
| indeclinable | the indeclinable | `ind` | None | `[lemma]` |
| adverb in `-tas` | the form (`yogatas`) | `ind_tasil` | None | `[lemma]` |

86 codes were added to `type_map.tsv`, one per code the built tables need. Tags
come from `cells`, so a cell with alternatives is tagged correctly.

### When the tables are read

In `_direct_roots` (`functions/rootAnyWord.py`), the one place that reaches a
word as typed, a split token and the remainder after a stripped preverb. The
memo entry is `(names, verbs, heritage, beside_hit)`; what is stored does not
depend on who asked, what is returned does:

1. **Only on a miss**, and only when the current tables miss the word in every
   spelling a later step of the same call tries. `root_any_word`'s own retries
   run for every caller (`_retry_spellings`): the pausa spelling (`japas` →
   `japaḥ`) and the other `sam-` spelling (`saṅkaraḥ` → `saṃkaraḥ`, through
   `other_sam_spelling`, `utils/lexicalResources.py`). The anusvāra spelling
   is held only where a step reads it (`_cascade_retry_spellings`, since
   2026-11-30): the cascade's `ṅ` → `ṃ` retry on a whole word
   (`velar_anusvara_spelling`, `utils/lexicalResources.py`, shared with
   `WordCascade.resolve`), so only when the cascade's whole-word call passes
   `root_any_word(anusvara_retry=True)`, which is passed down every retry and
   stripped remainder: `ahaṅkāraḥ` reaches the tables' `ahaṃkāraḥ` (members
   `aham`, `kāra`). A split token is asked without it, and for `ñ`, `ṇ`, `n`
   and `m` no step reads the anusvāra spelling, so Huet answers there, under
   the tables' lemma (the rename above): `dvandvān` (`dvaṃdva`) in
   `dvandvānabhighātaḥ`, `kiñcit` in `kiṃcidvivṛddhasya`, `ahaṅkārāt`
   (`ahaṃkāra`) in `ahaṅkārādeva`. Before, the guard held these back for a
   spelling nothing read, and the words lost Huet's reading. What the memo
   stores does not depend on who asked first. Huet is queried first and the
   guard only when Huet answers, so most misses cost one query. A caller that
   keeps Huet out does not pay even that: the memo holds "not read yet" until
   a caller wants the readings.
2. **The retries of `root_any_word`** (the last-letter variants, a final
   `-āv`, the other `sam-` spelling) are tried against the current tables
   first, all of them, then again with Huet. Without this, `japas` reached
   `japaś` → `japak` → `japat`, a Huet participle, before the retry `japaḥ`
   reached the current table (the plan's trap 1). A stripped remainder is a
   word as asked, not a retry: the first pass strips no prefix off the `sam-`
   spelling (otherwise `saṃgacchan` reached the junk retry `gaccham` before
   Huet's `gacchan`). A retry made in the second pass skips its own first pass
   (`_retries_missed`), which the first pass has already run with the same
   arguments. **A final `-ḥ` for the `-s` or `-r` of an indeclinable**
   (2026-11-30, `_indeclinable_before_pausa`): after every retry missed and
   before a preverb is stripped, a word in `-ḥ` is read as the indeclinable
   row of the current tables its `-s`, then `-r` spelling is (`akṣaraśaḥ` →
   `akṣaraśas`, `rathyāntaḥ` → `rathyāntar`, `atyuccaiḥ` → `atyuccais`, not
   `ati` + `uccais`). Only `ind` rows: the vocative `amantar` of `amantṛ` is no
   reading of `amantaḥ`. Huet, read in pausa, answers the word first; for 7 of
   the 694 indeclinables in `-s`/`-r` its reading differs (`pattaḥ` → `patta`,
   `prācaḥ` → `prāc`). It is not a `variableSandhi` entry (that map is shared
   with the compound members), it leaves `duḥ` unresolved (the prefix re-join
   reads that cut by name, `REJOINABLE_PREFIXES`), and it stays out of the
   scanner's cut choice (`heritage=False`), where `śvaḥ` → `śvas` cut
   `yadaśvaḥ` as `yada` + `śvaḥ`. Of the 244 indeclinables whose `-ḥ` spelling
   missed, 243 now resolve. [lemma-repairs-handoff.md](lemma-repairs-handoff.md),
   R2.
3. **Never returned:** compound-initial readings (`compound_initial_stems`
   reads them: `rāja` → `rājan`, `mahā` → `mahat`, for the segment before a
   hyphen in lemma mode, lemma-mode.md, "Special input"), an
   empty `uf`, a reading that is only a vocative (`niṣyanda`), the dative in
   `-ate` of a present participle (`śocate`, `nandate`, `stanate`), and the
   absolutive in `-am` (`trāyam`, `bhāvam`; 56 forms, 49 of them also
   accusatives of the current tables). That last one took `atrāyaṃ` (Yoga
   Sūtra 3.51) apart as the stripped `a` + `trā`; it was the only snapshot
   input either candidate guard touched (no Huet verb reading after a stripped
   negation; no absolutive in `-am`), and the second reaches 56 forms where the
   first would bar real negated absolutives (`akṛtvā`).
4. **Outside `every_verb_root`** (`roots`, `parts`, detailed output) only verb
   forms (finite, infinitive, absolutive) and indeclinables are returned, the
   verbs cut to the first root (`HeritageLookup.for_older_modes`). Nominal and
   participle readings are lemma mode's: in the older modes they cost words
   they had right, which no guard removes (measured below).
5. **Inside `every_verb_root`** (lemma mode) every reading, and, on a hit, the
   readings of the two hit classes after the current ones. `heritage=False`
   keeps the hit classes out too (since 2026-12-01; before, the scanner's cut
   choice was handed them inside lemma mode, and the trace counted them as
   Huet's answers; the cut choice reads only whether a piece resolves, so no
   output changed).
6. **The fallback scanner's cut choice** reads no Huet
   (`root_compounds(heritage_cuts=False)`, an explicit argument passed down to
   `dict_word_iterative` and `evaluate_compound_split`); a matched piece is
   still read with it. With Huet in the cut choice the held-out segmentation
   was the same and `kleśavad` became `kleś` + `avat`.
7. A database without current Heritage tables gives one `RuntimeWarning` per
   engine and the answers it always gave. The message is "The lexicon database
   has no Heritage morphology tables; …", or for stale tables "… has Heritage
   tables of importer version …, not …" (`HeritageSchema.describe`), and it
   names the remedy: run `update-ps-database` (or
   `process_sanskrit.update_database()`) to install the packaged database with
   them, or, for a database configured through `PROCESS_SANSKRIT_DB_PATH`,
   build them with `tools/build_heritage_morphology.py`. The package installs no warning
   filter, so the warning reaches the caller under the caller's own filters
   ([warnings.md](warnings.md)). It is reported at `utils/engineCache.py`, not
   at the caller's line. A caller who does not want it filters it:
   `warnings.filterwarnings("ignore", message="The lexicon database has",
   category=RuntimeWarning)`. Up to 1.8.0, `process_sanskrit/__init__.py`
   silenced every warning at import, this one included; that filter is gone.

`is_verbal_entry` (`utils/paradigm.py`) is also true for an absolutive or
infinitive, told by its type label (`VERBAL_INVARIABLE_TYPES`), so the
one-letter filter, `SUPPLETIVE_ROOTS` and `LemmaBuilder._rejoined` treat
`gatya` as the verb it is.

### In lemma mode

See [lemma-mode.md](lemma-mode.md), rule 11: a linked participle gains its root
(`gataḥ` → `gata`, `gam`; through `SUPPLETIVE_ROOTS`, `paśyan` → `paśyat`,
`paś`, `dṛś`) and is not re-joined with its preverb; an adverb in `-tas` has
its base and `tas` as members; the two hit classes add their lemma.

## Measurements

`scripts/analysis_snapshot.py`, configured by `benchmarks/analysis-snapshot.json`,
takes `process()` in all four modes (`cached=False`) over 2,966 inputs (the 195
Yoga Sūtra lines and its 572 distinct words, the 118 verbs of
[lemma-mode-handoff.md](lemma-mode-handoff.md), 1,497 held-out tokens of
WSMP/DCS read from the `split-ranker` branch with `git show`, the 400 benchmark
compounds and the 214 words of `benchmarks/lemma-search-cases.json`) and records
what Huet answered for each (`HeritageLookup.tracing`). A diff splits the
changes into those Huet answered and those it did not, scores segmentation
against the held-out gold, lists lost verb roots and scores the case file.
The runs of the final round, taken 2026-11-30 on the current code, one at a
time, with no file of the library changing during a run:

- `baseline`: 1.8.0 on the packaged database, the reference;
- `tree-without-heritage`: the working tree on the packaged database, which has
  no Heritage tables;
- `lemma`: the working tree on the built database.

The runs `lookup` (the Heritage read without the lemma-mode additions),
`every-mode` and `scanner-on` were taken on earlier states of the code. They
are kept as measurements and not retaken.

| | baseline → tree-without-heritage (`diff-tree`) | tree-without-heritage → lemma (`diff-tree-lemma`) |
|---|---:|---:|
| changed, `roots` / `parts` / detailed | 0 / 0 / 0 | 98 / 98 / 119 |
| changed, `lemmas` | 0 | 605 |
| changed without Huet answering | 0 | 0 in every mode |
| fewer / same / more pieces, `roots` | | 51 / 26 / 21 |
| fewer / same / more pieces, `lemmas` | | 160 / 443 / 2 |
| held-out segmentation, lemmas (precision / recall; exact tokens) | equal | 0.716 / 0.734 → 0.740 / 0.744; 865 → 897 |
| held-out segmentation, detailed | equal | 0.721 / 0.721 → 0.727 / 0.724; 846 → 852 |

- **The working tree without the tables equals 1.8.0 on all 2,966 inputs in
  every mode.** So `diff-lemma` (baseline → lemma) gives the same numbers as
  `diff-tree-lemma`.
- **The initial-`ch` change** ([initial-ch.md](initial-ch.md)) was made in the
  same tree, but is not part of this work. It touches none of the inputs. Three inputs start with `ch` (`chedadviguṇo`,
  `chalottaratvāpātādityapi`, `chandasamādhiḥ`), and each is a genuine `ch`
  word the cascade keeps.
- **Lemma mode changed on 605 inputs**, against 718 before the lexeme class was
  narrowed. The older modes changed as before. The `lookup` run, taken before
  the review fixes, had changed 521 inputs in lemma mode.

**Huet ahead of a retry.** These are inputs the current tables resolved before,
where Huet now answers the word itself ahead of the retry that resolved it.
There are 15, the same as on the earlier snapshot, and none loses a lemma a
current-table reading gave for the word:

- Six present participles and `vidvān`: the retry was a junk `-n` → `-m` reading
  (`gaccham` → `gaccha`, `vidvām` → `vidu`). Now `gacchan` → `gacchat`, `gam`;
  likewise `bruvan`, `jānan`, `paśyan`, `vadan`, and `vidvān` → `vidvas`.
- Five adverbs read before by a prefix strip: `abhi` + `ta`|`tas`, `a` + `ta`,
  `pari` + `ta`, `vi` + `śiṣ` (a verb dual of the remainder), and the roots-mode
  junk `a` + `dha` of `adhaḥ`. Now `abhitas`, `atas`, `paritas`, `viśeṣatas`,
  and `adhas` beside `adhaḥ`. The plan's rule applies: a whole-word reading
  beats a split.
- `āsthāt`: `ā` + `stha` (the ablative of `stha`) became Huet's nominal
  `āsthā`. R1 made it `ā` + `asthāt` (`sthā`) for a while; since the owner's
  narrower rule (2026-12-01) a noun Huet reads stays, and it is `āsthā` again
  ([prefix-segmentation.md](prefix-segmentation.md), "The augment").
- `pathā` gains `pathin` and keeps `patha`.
- `upasargā` and `vitarkā`: Huet's feminine nominative of the adjective answers
  ahead of the `-ā` → `-āḥ` retry. The lemma and the case file are unchanged.
  The form is now the text's spelling. The tag is the feminine singular where
  the text has a masculine plural, but lemma mode prints no tag, and nominal
  readings are not returned in the older modes.

**The class nasal outside `saṃ-`.** To measure this, a counterfactual snapshot
was taken (a scratch run, not configured). It used the same build with the
rule as it was before: the 349 renames outside `saṃ-` are reported in Huet's
spelling again, and the guard reads only the pausa and the other `sam-`
spelling. Against `lemma`, the general rule changes 6 inputs, all in lemma mode:

- `kāñcanacchāye` and `taptakāñcanasannibhaḥ`: `kāñcana` gains `kiṃcana`. This
  hit reading exists only through the rename (the residual noise of *The two
  hit classes*).
- `dvandvānabhighātaḥ` (the line and the word): the guard finds `dvaṃdvān` in
  the current tables and holds Huet's `dvandvān` back. Nothing ever reads
  `dvaṃdvān`, so the `-n` → `-m` retry reaches Huet's feminine `dvandvām`. The
  form is now wrong (`dvandvām` for `dvandvān`), and the lemma `dvaṃdva` is
  right only by that accident.
- `kiṃcidvivṛddhasya` and `ahaṅkārādeva`: on the split path the guard holds
  back Huet's `kiñcit` and `ahaṅkārāt`, whose anusvāra spellings only the
  current tables have. The words fall back to 1.8.0's cut: `ki` + `cit`, and
  `ahaṅkāra` + `at`|`ad` + `eva`. The held-out lemma precision is 0.7401 with the
  rule and 0.7404 without.

The gain the rule was made for is not in the snapshot inputs: a whole word in
`-ṅk-` (`ahaṅkāraḥ` → `ahaṃkāra`, members `aham`, `kāra`). It is pinned by
`test_the_class_nasal_outside_sam_keeps_the_current_lemma`.

The four guard inputs and the two `kiṃcana` inputs were repaired on
2026-11-30 (R0 of [lemma-repairs-handoff.md](lemma-repairs-handoff.md),
snapshot `repairs-r0`): `roots`, `parts` and detailed output unchanged, the
six lemma-mode inputs exactly these, held-out lemma precision 0.7401 →
0.7404. The repairs that followed, and the fix round of 2026-12-01 (snapshot
`repairs-fix`: the augment narrowed, the 24 root renames, 18 lemma-mode and 6
older-mode inputs changed), are measured in that handoff's Status.

Variants measured on the way, by earlier code states:

| Variant | `roots` changed | detailed segmentation | Lost verb roots | Note |
|---|---:|---|---:|---|
| nominal and participle readings in every mode (`every-mode`) | 245 | 0.740 / 0.729 | 165 | 17 inputs lost the root a split had found to its participle stem (`gacchantī` `gam` → `gacchat`, `cintayan` `cint` → `cintayat`); `aśuddhi` → `śuddhi` dropped the negation |
| also Huet in the scanner's cut choice (`scanner-on`) | 261 | 0.741 / 0.729 | 171 | `kleśavad` → `kleś` + `avat`; twice the run time before the guard was reordered |
| shipped (final round, `lemma`) | 98 | 0.727 / 0.724 | 91: 23 inputs in `roots` mode, 68 in lemma mode | in `roots` mode every lost root is junk (`at`/`ad`, the `vā` of `śrutvā`) or a correction (`bhāvayati` `bhā` → `bhū`, `varjayet` `ji` → `vṛj`, `viśeṣataḥ` `śiṣ` → `viśeṣatas`), except `samānayat` (`nī` → `saman`, trap 4); in lemma mode 25 inputs lose only `at`/`ad`/`vā`, most others are junk or corrections, and the real losses are `samānayat`, `balavannādaṃ` (`bala`, `bal` → `balava`), `…ājuṣaḥ` (`juṣ` → `ājivas`) and, mildly, `ṛṣabhākhyam` (`khyā` → the noun `ākhyā`) |

The case file, `reached` per group with its own rule:

| Group | 1.8.0 | Now | Floor |
|---|---:|---:|---:|
| augment | 11 | 22 | 21 |
| present-participle | 6 | 23 | 23 |
| non-finite | 0 | 13 | 13 |
| irregular | 4 | 29 | 29 |
| tas | 18 | 28 | 28 |
| tas-lexical | 10 | 23 | |
| an-masculine | 0 | 2 | |
| the six other groups | 13 | 13 | |

No case is lost, and every group with a floor reaches it. Time of the Yoga
Sūtra lines in all four modes, best of three, one process at a time: 5.43 s on
1.8.0, 5.66 s with the Heritage tables (+4%), 5.41 s on the packaged database
with the new code. This timing was taken before the review fixes and not
retaken. The final round's snapshot timings are not comparable: the machine
was loaded, and the `lemma` run took 121 s against 38 s before.

## Credit

> The `heritage_*` tables are derived from the morphology of the Sanskrit
> Heritage Dictionary (version 3.84, 2026-09-30), generated by Gérard Huet's
> Sanskrit Heritage platform and published at
> <https://sanskrit.uohyd.ac.in/SKT/xml.html>. Copyright © Gérard Huet
> 1994-2026. The morphology is distributed under the Lesser General Public
> Licence for Linguistic Resources (LGPLLR); the derived tables are covered by
> its terms, which apply to them separately from the licence of the rest of.

## Known limits

Listed with cause and reach in [known-errors.md](known-errors.md), section 8.
