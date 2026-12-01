# Known errors and possible fixes

The central list of analysis errors that are known and not yet fixed. Each entry
gives what goes wrong, why, how far it reaches, and how it could be fixed. Add an
entry when a defect is found and left open; when one is fixed, remove it and
record the fix in the document of the area it touched.

Several areas keep their own lists of open items; they are linked at the end
rather than copied here.

## 1. The masculine forms of some `-an` stems: what the deriver leaves

Found 2026-11-20; mostly fixed 2026-11-30. Affects every mode.

The forms table has 767 `-an` stems with the neuter paradigm `n_an` only, so
their masculine strong forms are no rows. `mahātmā`, one of the most frequent
words of epic narrative, came back as `maha` + `atma`. Since 2026-11-30 the
masculine `-an` deriver reads them (`functions/anStemDerivation.py`,
[taddhita-derivation.md](taddhita-derivation.md), "The masculine strong forms
of `-an` stems"): `mahātmā`, `mahātmānam`, `mahātmānau`, `mahātmānaḥ` →
`mahātman` in every mode. What is left:

| Input | Now | Should be |
|---|---|---|
| `yuvānam` (`roots`) | `yuvā`\|`yuṣmad` + `am` | `yuvan` |
| `yūnaḥ` (`roots`) | `yu` | `yuvan` |
| `X-karmā`, `-śarmā`, `-parvā` (strong forms) | split or unresolved | the `-an` stem |

- **Cause.** The deriver reads only a stem whose stored neuter oblique cells
  are built like the exemplar `ātman`'s: 169 of the 767. It leaves out the
  syncopating stems (`yuvan`, `yuvnā`; `nāman`, `nāmnā`; `-yāman`) and those
  with a retroflex `ṇ` after `r` (every `-karman`, `-śarman`, `-parvan`), whose
  masculine endings differ from `ātman`'s. In lemma mode `yuvānam` and
  `yūnaḥ` come from Huet (`yuvan`); the older modes do not read Huet's nominal
  readings ([heritage-morphology.md](heritage-morphology.md)).
- **Reach.** 598 neuter-only `-an` stems; by Monier-Williams most are neuter
  nouns whose masculine is rare, and the bahuvrīhi compounds in `-karman`
  (`ugrakarmā`) are the common case among them.
- **Possible fixes.** A second exemplar per pattern (`karman` / `m_an` for
  the retroflex stems, `rājan` for the syncopating ones), each accepted by the
  same oblique-cell test. Or the masculine paradigm in the database build.
  Before choosing, measure the general case: every stem for which
  Monier-Williams gives more genders (`mfn.`) than the forms table has
  paradigms.
- **Test once fixed.** `yuvānam`, `yūnaḥ` → `yuvan` in `roots` mode; `yuvā` is
  a hit under another reading and stays (the appendix of
  [lemma-repairs-handoff.md](lemma-repairs-handoff.md)).

## 2. Compound members cut after a merged vowel

Found 2026-11-20. Affects the pieces of `mode="parts"`, and in `mode="lemmas"`
the pairs listed under *Still open*.

| Headword | `parts` and the old `members` | Should be | `members` since 2026-11-25 |
|---|---|---|---|
| `mahātman` | `mahā` + `tman` | `mahā` + `ātman` | `mahā` + `tman` |
| `nānārtha` | `nānā` + `rtha` | `nānā` + `artha` | fixed |
| `yathārha` | `yathā` + `rha` | `yathā` + `arha` | fixed |
| `manonuga` | `mano` + `nuga` | `manas` + `anuga` | fixed |
| `citrāyudha` | `ci` + `trāyudha` | `citra` + `āyudha` | none (a tie) |
| `daśāvasthā` | `da` + `śāvasthā` | `daśa` + `avasthā` | fixed |
| `triṣṭubh` | `tri` + `ṣṭubh` | `tri` + `stubh` | fixed |

`daśāvasthā` is "the ten conditions (of a lover)" in Monier-Williams, so its
first member is the numeral `daśa`, not `daśā` "state" (corrected 2026-11-22).

**Cause.** Monier-Williams marks the boundary where the joined spelling is cut,
which after a merged vowel is behind the vowel the second member began with.
In some entries the mark also sits inside a member (`ci—trāyudha`), which looks
like an offset error in how the field was built. `ComponentMarks` cuts the
string as written.

**Fixed in lemma mode on 2026-11-25**, except as listed. `MemberRepair` and
`JunctionSandhi` (`utils/compoundMembers.py`, rule 9 of
[lemma-mode.md](lemma-mode.md)) read a pair with a side that is no Sanskrit
headword again where sandhi joined it: a merged vowel at the mark or up to two
letters after it, a semivowel, an `a` elided where an avagraha marks it, a
retroflex `ṣ`/`ṇ`, and `cch`/`ch`. An avagraha is followed even between two
headwords (`paro—'kṣa` → `paras` + `akṣa`, `go—'śva` → `go` + `aśva`). A pair
no reading makes words of keeps the dictionary's cut.

This replaced the repair of 2026-11-22, which re-cut such a pair with the
vendored splitter's sandhi rules and dropped its members when no re-cut gave
two words. Those rules re-cut any pair, not only one at a junction, and any
headword counted as a word, also `na`, `ī` and `ka`: `vitṛṣṇa` (Yoga Sūtra
1.15) became `vitṛṣ` + `na`, `guṇavatī` became `guṇavat` + `ī`, and
`samaprabha` became `sam` + `aprabha`. The code review of 2026-11-24 counted
258 headwords with a one-letter member and 407 with a new two-letter one, and
12,189 headwords that dropping left with no members, among them correct cuts
such as `para` + `cittajñāna`. Loading the rules also took about 200 MB per
process.

**Still open.**

- **`mahātman`** (3,195 DCS occurrences). `tman` is itself a Vedic word, so
  nothing marks the pair as wrong. Restoring a vowel whenever it is possible
  makes `mahākāla` `mahā` + `akāla` and `rājaputra` `rāj` + `aputra`
  (measured, `p5-vowel-always` in
  [compound-members-evaluation.md](compound-members-evaluation.md)). A fix
  needs to know which words: a short list, or a frequency prior.
- **Names now get their etymology in real words.** Before, they got it in
  junk. `yudhiṣṭhira` had `yudhi` + `ṣṭhira` and has `yudhi` + `sthira`
  (2,689 DCS occurrences, all of the name). `suṣeṇa` had `su` + `ṣeṇa` and has
  `su` + `sena`. A search for `sthira` therefore also reaches Yudhiṣṭhira.
  This is the name problem of section 4: over all words DCS never splits, the
  repair changes the members of 397 headwords (9,025 occurrences), and the
  rest are mostly right (`agniṣṭoma` → `agni` + `stoma`).
- **A restored vowel that reads as a negation.** `yathākramam` → `yathā` +
  `akramam` (298 DCS occurrences, all unsplit), `māhātmya` → `māhā` + `ātmya`.
  Restoring a vowel only before a right side that no word could start with
  (`rtha`, `ṅga`, `ttama`) avoids these. Measured on 2026-11-25, it also loses
  61 DCS-verified occurrences (`mahā` + `aṭavī`, `kathā` + `ādi`), so it was
  not adopted.
- **Rare words a misplaced mark can still spell**, above the dictionary floor:
  `keśaromā` → `keśara` + `umā`, `itihoti` → `itiha` + `ūti`. The length of a
  restored vowel is also a guess: `kanyāgāra` → `kanya` + `āgāra`, where DCS
  has `kanyā`.
- **A mark further off than two letters, or a different bracketing**, keeps
  the dictionary's cut: `go` + `stanākāra` (DCS: `gostana` + `ākāra`),
  `bīja` + `pūrarasa` (DCS: `bījapūra` + `rasa`).
- **`parts` mode** reads the components as written, so every row of the table
  is still wrong there; see section 3 for the same split between the modes.

## 3. `parts` mode lets a rare homograph decide a word's pieces

Found 2026-11-20.

| Input | `mode="parts"` now |
|---|---|
| `sukha` | `['su', 'kha']` |
| `bhāvana` | `['bhā', 'vana']` |
| `ayoga` | `['ayo', 'ga']` |

**Cause.** `roots_splitted` (`functions/cleanResults.py`) reads the `components`
of one dictionary entry. Lemma mode was given a vote over all of a headword's
entries on 2026-11-20 (rule 9 of [lemma-mode.md](lemma-mode.md),
`ComponentMarks.prevailing_members`), and `parts` mode was not.

**Possible fix.** Let `roots_splitted` take the reading most of the headword's
entries give. Its vote has to be over `ComponentMarks.parts` rather than over
members, because `parts` also reports prefix boundaries (`nirodha` →
`['ni', 'rodha']`). This changes `parts` output, so check the consumers of that
mode (Sanskrit Voyager) before changing it.

## 4. Compound members that are an affix, or the etymology of a simple word

Found 2026-11-22. Affects `members` in `mode="lemmas"`.

| Headword | `members` | DCS occurrences | Should be |
|---|---|---:|---|
| `tattva` | `tat` + `tva` | 2,315 | none |
| `duryodhana` | `dur` + `yodhana` | 1,458 | none (a name) |
| `dhīmat` | `dhī` + `mat` | 1,059 | none, or `dhī` |
| `tadvat` | `tad` + `vat` | 1,015 | none |
| `āyuṣmat` | `āyus` + `mat` | 917 | none |
| `pitāmaha` | `pitā` + `maha` | 1,488 | none |
| `subhaga` | `su` + `bhaga` | 438 | none |

**Cause.** Monier-Williams writes `—` also before a suffix (`tat—tva`, `dhī—mat`)
and after a particle (`dur—yodhana`, `su—bhaga`), and for the etymology of
lexicalised words and names (`pitā—maha`, `dhṛta—rāṣṭra`).

**Reach.** It is the largest precision cost in lemma mode's members. Of the
occurrences of words DCS never splits that get members today (134,821), a
blind judgment of a frequency-weighted sample rejected 85%: 30% as wrong, 55%
as etymology. Every such occurrence is indexed under its members, so `tattva`
lines are found by a search for `tat`.

**Measured** (`p6-mw-affixes`, `p6-mw-affixes-narrow` in
[compound-members-evaluation.md](compound-members-evaluation.md)). Gluing the
affixes back removes these members (70,130 occurrences with the narrow rule)
and changes no error DCS can check. But the search simulation loses matches,
because gluing a suffix back also removes the useful base. `svarūpatva` had
`svarūpa` + `tva` and is then no longer indexed under `svarūpa`, and
`sumahātman` loses `mahātman` the same way.

**Possible fix.** Keep the base as the only member of a productive formation
(`svarūpatva` → `svarūpa`), and give a lexicalised word none (`tattva`).
- It changes the members contract: a single member would act as an extra
  lemma, so the search side has to agree.
- It needs a test for productive formations; the `-tā`/`-tva` deriver
  ([taddhita-derivation.md](taddhita-derivation.md)) already reconstructs them.
- Measure it with the evaluation before shipping.

## 5. Members in a compound-initial spelling no entry covers

Found 2026-11-22. Affects `members` in `mode="lemmas"`.

| Headword | `members` | Should be |
|---|---|---|
| `tryaha` | `try` + `aha` | `tri` + `aha` |
| `dvyaṅgula` | `dvy` + `aṅgula` | `dvi` + `aṅgula` |
| `haryaśva` | `hary` + `aśva` | `hari` + `aśva` |
| `prāṅmukha`, `udaṅmukha` | `prāṅ`, `udaṅ` + `mukha` | `prāñc`/`prāk`, `udañc`/`udak` + `mukha` |
| `ṣaṇmāsa` | `ṣaṇ` + `māsa` | `ṣaṣ` + `māsa` |
| `catuṣpada` | `catuṣ` + `pada` | `catur` + `pada` |
| `tanmātra` | `tan` + `mātra` | `tad` + `mātra` |
| `antarātman` | `antar` + `ātman` | `antara` + `ātman` |

**Cause.** The citation forms come from Monier-Williams' "in compound for X"
entries (rule 9 of [lemma-mode.md](lemma-mode.md)).
- These spellings have no such entry, or they are a word of their own (`tan`
  is also the root "stretch"), so they are left as written.
- `MemberRepair` does not touch them either, when the spelling is itself a
  headword.

**Reach.** The rows above are 1,628 DCS occurrences. All are among the wrong
members the evaluation still finds for the shipped rule (`conservative`).

**Possible fix.** Read a member that is no Sanskrit headword through
`pausa_readings` (`try` → `tri`, `prāṅ` → `prāk`), and take the reading lemma
mode gives as a lemma of the split piece, guarded as the citation forms are.
Measure it before shipping. `tan` needs the homograph question settled
another way.

## 6. The split ranker: what a trial merge with main showed

Found 2026-11-22, in an uncommitted trial merge of main and branch
`split-ranker` (`hybrid-morphology-v14`). These are not errors on main. They
must be decided when the branch is merged.

- **The branch predates lemma mode.** `LemmaAnalyzer._split` calls
  `analyze_hybrid(text, session=…, _memo=…)`, and the ranker's
  `analyze_hybrid` takes neither argument. The `TypeError` is swallowed, so a
  word on the `"hybrid"` split source comes back unsplit. The trial merge
  calls `analyze_hybrid(text)`.
- **Five main-era tests pin splits made without the ranker.** These fail:
  - `tadarthabhāvanam` is now `tat` + `artha` + `bhāvanam`, not `tadartha` +
    `bhāvanam`; its members test still holds;
  - `rudrakopabhavatvena` ends in `tve` + `ina`, so it no longer exercises the
    `-n` rule (`test_the_n_rule_sees_the_list_it_always_saw`), and it may be a
    worse split;
  - `ko 'pi tatra tatra` gives four roots, not three
    (`test_length_is_measured_before_cleaning_as_the_old_cut_measured_it`);
  - a lone `ऽ` comes back as the word `a`, not as an unknown part
    (`test_token_the_splitter_rejects_is_an_unknown_part`). This comes from
    the branch's avagraha correction meeting lemma mode's token restoration;
  - the `"hybrid"` and `"statistical"` split sources now give the same split
    (`test_hybrid_split_is_really_a_different_split`). Separately, the merged
    scheme detection reads the ASCII test word `xyzabc` as SLP1 (`ḷyṣabc`).
- **Everything else passes**: 741 of 746 tests. The compound-member
  evaluation's member errors are unchanged with the ranker, and its search
  gains grow ([compound-members-evaluation.md](compound-members-evaluation.md),
  "With the split ranker").

## 7. The lemma-search findings of 2026-11-28

Found by the search index built on 1.8.0
([lemma-search-findings-2026-11-28.md](lemma-search-findings-2026-11-28.md)).
All eight classes reproduce; the 214 measured words are in
`benchmarks/lemma-search-cases.json`.

| Finding | 1.8.0 | Planned in |
|---|---|---|
| Participles, absolutives, infinitives do not reach their root (`gacchan` gives `gaccha`) | 6 of 25 participles, 0 of 18 other non-finite forms | [huet-merge-handoff.md](huet-merge-handoff.md): now 23 of 25 and 13 of 18; what is left is in section 8 |
| Irregular stems (`panthāḥ` gives `panthā` + `a`) | 4 of 34 | huet-merge-handoff.md: now 29 of 34 |
| Adverbs in `-tas` (`yogataḥ` keeps the suffix) | 18 of 31 reach the base | huet-merge-handoff.md: now 28 of 31 and 23 of 24 lexical; then R2 |
| The augment after a preverb in `-ā` (`samāgacchat`) | 11 of 27 | lemma-repairs-handoff.md, R1: now 24 of 27 (`ādatta`, a noun of the forms table, and `abhyāgacchat`, through the splitter, are open; `āsthāt` is Huet's noun `āsthā` under the owner's narrower rule) |
| Derived `-tā`/`-tva` words have no members | 6 of 9 | R3: 9 of 9 |
| A segment before a hyphen is read as a free word (`kuru-kṣetre` gives `kṛ`) | 5 of 10 | R4: 10 of 10 |
| Two particles written as one (`ceti`, `cāpi`) | 0 of 17 | R5: 17 of 17, controls kept |
| A feminine that is also a neuter dual (`bhikṣuṇī` gives `bhikṣu` too) | 0 of 7 | R6: not made, by the owner's decision; open, below |
| A verb form behind a headword (`āgatya`) | | R7: `ā` + `gatya` (`gam`, `āgam`, `āgatya`) |

**Left by lemma-repairs-handoff.md** (its Status has the measurements):

- **A feminine that is also a neuter dual keeps both readings** (finding 8).
  `bhikṣuṇī` → `bhikṣuṇī`, `bhikṣu`; `yoginī` → `yoginī`, `yogin`.
  - *Cause.* The forms table has the spelling as a feminine (`f_I`) and as the
    neuter dual of the base, 572 forms.
  - *Why not fixed.* Dropping the dual beside the feminine also dropped real
    neuter duals (`madhunī`, `akṣiṇī`, `jagatī`) and the base of every
    feminine adjective in `-ī` (`guṇavatī` lost `guṇavat`). The owner's
    narrowing (only a base with a masculine paradigm) still dropped 546
    lemmas, `madhu`, `jagat`, `vār`, `vapus` and every `-vat`/`-mat`/`-in`
    adjective among them, so R6 was removed.
  - *Possible fix.* A closed list of the feminine nouns in `-inī`/`-uṇī` whose
    base is another word (`bhikṣuṇī`, `yoginī`, `hastinī`), checked by hand
    like `FUSED_PARTICLES`; or a Monier-Williams test that the feminine has a
    sense of its own. The `feminine` case group is 0 of 7.
- **The augment against a whole word only Huet reads: decided, the narrower
  rule** (owner, 2026-12-01). The augment wins only over a participle or verb
  reading of Huet; a noun or indeclinable Huet reads stays whole, in every
  mode ([prefix-segmentation.md](prefix-segmentation.md), "The augment").
  `āśiṣaḥ`, `āśiṣam` keep `āśis`; `ākhyam`, `ākhyān` are `ākhyā`; lemma mode is
  back to 897 exact held-out tokens. What it costs and leaves:
  - `āsthāt` is Huet's noun `āsthā` again (lemma mode) and `ā` + `stha` in
    `roots` mode; the `augment` group is 24 of 27.
  - Huet's participle still loses to the augment where the participle is
    the wrong reading too: `prabhāvayañchālākān` (`ā` + `avayan`, `vā`, junk
    either way), `ādita` of `āditastrīnanuvākānanuvācayet` (`ā` + `adita`,
    `dā`, junk; before R1 `dita`).
  - Without any Huet reading the augment beats a dictionary headword the
    older modes found: `śrīmatparākhye` is `parā` + `khyā` in `roots` mode,
    where it was `parākhyā` before R1. *Possible fix*: try the augment only
    after the whole-word dictionary check of the cascade, not in
    `root_any_word`; that moves a step the older modes share, so it was not
    attempted in the fix round.
  - The cut choice reads no Huet, so it still cuts through the augment where
    the piece's own reading refuses it: `ṛṣabhākhyam` is `ṛṣabha` + the
    unread piece `ākhyam` in `roots` mode (was `khyā`, junk).
- **The augment beats a junk cut as written** (`ākṣaram`, `āphalam`,
  `ārajaḥ` in split tokens): the junk changes, the cut does not. The `-ā`
  prefix of a split token is no better a reading either way.

**Left open on purpose.** The appendix of
[lemma-repairs-handoff.md](lemma-repairs-handoff.md) lists what neither plan
attempts, with the reason for each: the sandhi splits of finding 6
(`janmādyasya`, `īśāvāsyamidaṃ`; `tadañjanatā` and `karmaṇyevādhikāraste`
wait for the split ranker, section 6), participles no rule links to a root,
infinitives and absolutives the forms table has as a rare noun (`kartum`,
`kṛtvā`), irregular forms that are a hit under another word (`āpaḥ`, `śriyā`,
`yuvā`), and adverbs in `-tas` that are also a verb dual (`balataḥ`).

When a handoff lands, replace its rows here with what it left open.

## 8. Huet's morphology: what the first pass left wrong

The `heritage_*` tables and how they are read are in
[heritage-morphology.md](heritage-morphology.md); the measurements behind these
entries are in its "Measurements" section and in the Status of
[huet-merge-handoff.md](huet-merge-handoff.md).

- **Huet's adverbs in `-tas` keep Huet's nasal.** The lemma of an adverb in
  `-tas` is the form itself (`yogatas`), and the nasal rename compares stems,
  so it never reaches it: `saṃkṣepataḥ` comes back as Huet's `saṅkṣepatas`
  where the forms table and Monier-Williams have `saṃkṣepatas`. Found
  2026-11-30 while measuring R2 of
  [lemma-repairs-handoff.md](lemma-repairs-handoff.md); reach not measured.
  *Possible fix.* Apply `LemmaReconciler`'s rule to the lemma of an `ind_tasil`
  reading too (an importer change, so a new importer version).
- **`ṛc`, not `arc`.** The verb table reports the root of `arcati` as `ṛc`, so
  the reviewed rename `ṛc` → `arc` was left out; `arcayet` and `samarcayet`
  now come back as `ṛc` (they were `arc`, which the scanner took from the
  dictionary). A search for `arc` misses them. The owner decides which name
  the two tables should share.
- **Root names the verb table spells otherwise.** 70 rows of the candidate
  report (46 Huet roots) overlap a current root under another name
  (`hū`/`hve`, `praś`/`prach`, `dhyā`/`dhyai`, `dev`/`div`); a form only Huet
  has comes back under Huet's name. The candidates are in `build/heritage/reports/lemma-candidates.tsv`,
  for review into `tools/heritage_lemma_overrides.tsv`.
- **Unlinked participles** keep their stem only: gerundives in `-ya` and
  `-anīya`, perfect participles, causative past participles (`bhāvita`), 449
  future middle participles, participles in `-na`. 5,701 of 14,735 stems no
  rule links; 9 more are linked and then cleared (5 excluded, 4 withheld), so
  5,710 stems have no root.
- **Coincidental readings left after the guards**, lemma mode:
  - `vṛtti` gains `vṛttin` (its neuter);
  - `balavannādaṃ` became `balava` + `nāda` (was `bala` + `va` + `nāda`);
  - `…ājuṣaḥ` and `ṛṣabhākhyam` were read as Huet's `ājivas` and `ākhyā`;
    since the augment repair `…ājuṣaḥ` is `ā` + `ajuṣaḥ` (`juṣ`, `ājivas`:
    Huet's reading is a participle), while `ṛṣabhākhyam` is `ākhyā` again
    under the narrower rule (a noun), section 7.

  `sukha` no longer gains `sukhā`, since the narrowed class left it out.
- **Huet's feminine answers ahead of the `-ā` → `-āḥ` retry.** `upasargā` and
  `vitarkā` (Yoga Sūtra) are read as the feminine nominative singular of the
  adjective, ahead of the retry `upasargāḥ` (masculine plural) that the
  current tables answer. The lemma is the same, and so far the wrong tag shows
  in no output: lemma mode prints none, and the older modes return no nominal
  Huet reading. It would matter for a feminine noun whose stem differs from
  the masculine word the retry reaches.
- **The release asset.** The tables reach an existing install only through a
  release asset that carries them. `RELEASE_TAG` is `v1.0.3` and
  `RELEASE_HERITAGE_IMPORTER_VERSION` is 2 since 2026-12-01; until the owner
  uploads that asset, `update_database()` on an install without the tables
  fails on the download and keeps the installed file
  ([database-setup.md](database-setup.md)). Users who do not update get
  today's answers and the Heritage warning, which names `update-ps-database`.

## 9. An initial `ch` on the split path

The single-word cascade reads an initial `ch` as `ś` (`chāstram` → `śāstra`,
[initial-ch.md](initial-ch.md)); the split path does not.

- **What goes wrong.** `process("tac chrutvā", mode="roots")` returns `tad`,
  `hrut`, `vā`, and so do `parts` and detailed output; lemma mode is right,
  because it reads each word through the cascade. A compound whose `ś` member
  follows a `t` (`tacchāstra`) depends on the splitter alone.
- **Why.** The tokens the splitter hands on are read by `root_any_word` and
  the compound scanner (`root_compounds`, `functions/compoundAnalysis.py`),
  never by the cascade. The scanner has its own copy of the rule, and it is
  broken twice. `'ś' + remaining[1:]` keeps the `h` (`śhrutvā`), so it never
  matches. If it were spelled `'ś' + remaining[2:]`, it would still fail: the
  scanner advances by the length of the matched word, `śāstra` (6), over the
  typed `chāstra` (7), and so would start the next piece one letter early.
- **Reach.** Every sentence or compound a reader passes to `process()` outside
  lemma mode that contains a `ś` word printed after `t`/`d`. Searches built on
  lemma mode are not affected.
- **Possible fix.** Use `read_initial_sandhi` in the scanner and advance by the
  typed length (`len(matched) + 1` for a `ś` reading), and give a split token
  a retry like the `-āv` one, after the check for an attested `ch` headword
  (`chur`, `chava`) as in the cascade. Both change
  what the split path computes, so the hybrid cache signature must go above
  the numbers already taken (v15, v16).

## Open items kept elsewhere

- [analysis-audit.md](analysis-audit.md), "Remaining issues that need separate
  work": `jj` inside compound tokens, the position-dependent `-n` replacement,
  one-character output, the type of an empty `roots` result.
- [lemma-mode.md](lemma-mode.md), "Known limitations".
- [lemma-mode-handoff.md](lemma-mode-handoff.md), "Later, not in this pass":
  participles, absolutives and causatives not linked to their root, Pali
  headwords winning over a failed prefix strip, wider testing of the `-āv` fix,
  the four preverb spelling tables.
- [prefix-rejoin.md](prefix-rejoin.md), "Known defects remaining in the same block".
- [taddhita-derivation.md](taddhita-derivation.md), "Known gaps".
- [compound-members-evaluation.md](compound-members-evaluation.md), "What
  `conservative` still gets wrong" and "Limitations" (DCS lemmatises a
  participle under its root, so it is not perfect gold).
- [double-j.md](double-j.md), "Known limits".
- [pre-split-compounds.md](pre-split-compounds.md), "Known wart".
- [database-location.md](database-location.md), "Known issue".
- [avagraha-normalization.md](avagraha-normalization.md), "Known duplication".
- [sentence-vs-word-evaluation.md](sentence-vs-word-evaluation.md), "Issues found
  along the way".
