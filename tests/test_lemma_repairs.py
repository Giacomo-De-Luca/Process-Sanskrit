"""The lemma-mode repairs of documentation/lemma-repairs-handoff.md, one class per repair.

Most classes run `process()` on the configured database.  The word lists come
from `benchmarks/lemma-search-cases.json` and are scored with the rule its
description gives (`CaseFile`, scripts/analysis_snapshot.py); the group a class
reads is named in the case file's `handoff`.  A class or test that needs the
Heritage tables is marked `NEEDS_TABLES` and skips, saying so, on a database
without them (the packaged one).  The rules that need no
lexicon are pinned in tests/test_lemma_builder.py, and the toy-table behaviour
of R0 in tests/test_heritage_lookup.py and tests/test_heritage_builder.py.
"""

import unittest

from sqlalchemy import text

from process_sanskrit import process
from process_sanskrit.functions.anStemDerivation import an_stem_deriver
from process_sanskrit.functions.rootAnyWord import root_any_word
from process_sanskrit.utils.componentMarks import ComponentMarks
from process_sanskrit.utils.databaseSetup import session_scope
from process_sanskrit.utils.heritageTables import HeritageSpelling
from process_sanskrit.utils.lexicalResources import FUSED_PARTICLES
from process_sanskrit.utils.loadResources import type_map
from process_sanskrit.utils.paradigm import is_augmented_verb
from scripts.analysis_snapshot import ROOT, CaseFile
from tests.heritage_fixtures import NEEDS_TABLES

CASES = CaseFile(ROOT / "benchmarks" / "lemma-search-cases.json")


def lemma_items(text_):
    return process(text_, mode="lemmas", cached=False)


def parts(word):
    """`(form, lemmas)` of each part of a one-word input."""
    result = lemma_items(word)
    assert len(result) == 1, result
    return [(part["form"], part["lemmas"]) for part in result[0]["parts"]]


def all_lemmas(word):
    return [lemma for _, found in parts(word) for lemma in found]


def group(group_id):
    (found,) = [entry for entry in CASES.groups if entry["id"] == group_id]
    return found


class _CaseGroupTests(unittest.TestCase):
    """Every case of the groups a repair owns is reached."""

    GROUPS: tuple = ()

    def assert_reached(self, group_id):
        for case in group(group_id)["cases"]:
            with self.subTest(group=group_id, word=case["word"]):
                items = lemma_items(case["word"])
                self.assertTrue(CASES.reached(case, items), items)


## --- R0: two defects handoff 1 left ------------------------------------------


@NEEDS_TABLES
class RetryGuardTests(unittest.TestCase):
    """R0: the retry guard holds only a spelling a later step of the same call tries.

    The only anusvāra retry is the cascade's `ṅ` -> `ṃ` on a whole word.  A split
    token, and a class nasal other than `ṅ`, has no step that reads the
    anusvāra spelling, so Huet answers it (under the tables' lemma, which the
    rename of handoff 1 reports).
    """

    def test_a_split_token_in_n_reads_huets_form(self):
        """`dvaṃdvān` is in the tables, but nothing reads it: Huet's `dvandvān`, not `dvandvām`."""
        self.assertEqual(parts("dvandvānabhighātaḥ")[0], ("dvandvān", ["dvaṃdva"]))

    def test_the_line_reads_it_the_same_way(self):
        (_, item) = lemma_items("tato dvandvānabhighātaḥ")
        self.assertEqual(item["parts"][0], {"form": "dvandvān", "lemmas": ["dvaṃdva"]})

    def test_a_split_token_in_n_before_c(self):
        """`kiṃcidvivṛddhasya` was `ki` + `cit`."""
        found = parts("kiṃcidvivṛddhasya")
        self.assertNotIn(("ki", ["ki"]), found)
        self.assertIn("kiñcit", [lemma for _, lemmas in found for lemma in lemmas])

    def test_a_split_token_in_velar_n(self):
        """`ahaṅkārādeva` was `ahaṅkāra` + `at`|`ad` + `eva`."""
        found = all_lemmas("ahaṅkārādeva")
        self.assertIn("ahaṃkāra", found)
        self.assertNotIn("ad", found)

    def test_the_whole_word_still_defers_to_the_cascades_retry(self):
        """`ahaṅkāraḥ` reaches the tables' `ahaṃkāraḥ` through the cascade's retry, members and all."""
        result = lemma_items("ahaṅkāraḥ")[0]["parts"]
        self.assertEqual(result, [{"form": "ahaṃkāraḥ", "lemmas": ["ahaṃkāra"], "members": ["aham", "kāra"]}])


@NEEDS_TABLES
class HitClassRenameTests(unittest.TestCase):
    """R0: a stem the nasal rule renamed is no lexeme of the hit class."""

    def test_gold_does_not_gain_kimcana(self):
        found = parts("kāñcanacchāye")
        self.assertIn(("kāñcana", ["kāñcana"]), found)
        self.assertNotIn("kiṃcana", [lemma for _, lemmas in found for lemma in lemmas])

    def test_no_nasal_rename_is_a_lexeme_and_the_overrides_stay(self):
        with session_scope() as session:
            rows = session.execute(text(
                "SELECT DISTINCT s.stem, s.lemma FROM heritage_hit_readings h JOIN heritage_stems s USING (stem_id) "
                "WHERE h.class = 'lexeme'")).fetchall()
        renamed = [(stem, lemma) for stem, lemma in rows if lemma in HeritageSpelling.anusvara_spellings(stem)]
        self.assertEqual(renamed, [])
        self.assertLessEqual({"anaḍuh", "pratyañc"}, {lemma for _, lemma in rows})


## --- R5: fused particles ---------------------------------------------------------


def flat_parts(text_):
    return [(part["form"], part["lemmas"]) for item in lemma_items(text_) for part in item["parts"]]


class FusedParticleTests(_CaseGroupTests):
    """R5: two particles written as one word are the parts of the two words (`FUSED_PARTICLES`)."""

    def test_the_particles_group_is_reached(self):
        self.assert_reached("particles")

    def test_the_controls_stay_one_word(self):
        """`nātha` and `veti` look like two particles and are words."""
        self.assert_reached("particles-controls")
        for case in group("particles-controls")["cases"]:
            with self.subTest(word=case["word"]):
                self.assertEqual(len(parts(case["word"])), 1)

    def test_each_word_is_read_as_typed_apart(self):
        for fused, words in FUSED_PARTICLES.items():
            with self.subTest(word=fused):
                self.assertEqual(parts(fused), flat_parts(" ".join(words)))

    def test_a_headword_does_not_put_the_two_back_together(self):
        """`nāsti`, `naiva`, `nāpi` and `vāpi` are Monier-Williams headwords."""
        for word in ("nāsti", "naiva", "nāpi", "vāpi"):
            with self.subTest(word=word):
                self.assertEqual(len(parts(word)), 2)

    def test_a_final_y_before_a_vowel_is_read_as_i(self):
        """`cety` is `ceti` before a vowel, as the cascade reads a final `-y` (`read_final_sandhi`)."""
        self.assertEqual(parts("cety"), parts("ceti"))
        self.assertEqual(parts("nāpy"), parts("nāpi"))

    def test_every_word_of_the_table_has_a_lemma(self):
        for words in FUSED_PARTICLES.values():
            for word in words:
                with self.subTest(word=word):
                    self.assertTrue(all_lemmas(word))

    def test_in_running_text(self):
        (_, item, _) = lemma_items("satyaṃ cāpi vadet")
        self.assertEqual([part["form"] for part in item["parts"]], ["ca", "api"])


## --- R6: a feminine that is also a neuter dual -------------------------------------


class FeminineDualTests(unittest.TestCase):
    """R6, dropped: a feminine that is also a neuter dual keeps both readings.

    The forms table has `bhikṣuṇī` as a feminine and as the neuter dual of
    `bhikṣu`.  Dropping the dual beside the feminine also dropped real neuter
    duals (`madhunī`, `jagatī`) and the base of feminine adjectives
    (`guṇavatī`, `mahatī`), and so did the owner's narrowing to bases with a
    masculine paradigm, so by the owner's decision R6 is not made: the
    `feminine` group stays unreached and finding 8 stays open
    (documentation/known-errors.md).
    """

    def test_the_feminine_is_a_lemma(self):
        for case in group("feminine")["cases"]:
            with self.subTest(word=case["word"]):
                self.assertLessEqual(set(case["expected"]), set(all_lemmas(case["word"])))

    def test_the_base_stays_beside_the_feminine(self):
        """Finding 8, open: `bhikṣuṇī` keeps `bhikṣu`."""
        self.assertEqual(all_lemmas("bhikṣuṇī"), ["bhikṣuṇī", "bhikṣu"])

    def test_a_real_neuter_dual_keeps_its_base(self):
        for word, base in (("madhunī", "madhu"), ("akṣiṇī", "akṣi"), ("jagatī", "jagat")):
            with self.subTest(word=word):
                self.assertIn(base, all_lemmas(word))

    def test_a_feminine_adjective_keeps_its_base(self):
        for word, base in (("guṇavatī", "guṇavat"), ("mahatī", "mahat")):
            with self.subTest(word=word):
                self.assertIn(base, all_lemmas(word))


## --- R3: members of a derived -tā / -tva word --------------------------------------


class DerivedMemberTests(_CaseGroupTests):
    """R3: a derivative the deriver rebuilt has its base and suffix as members."""

    def test_the_taddhita_group_is_reached(self):
        self.assert_reached("taddhita")

    def test_the_members_are_base_and_suffix(self):
        (part,) = lemma_items("pratiprasavatvena")[0]["parts"]
        self.assertEqual(part, {"form": "pratiprasavatvena", "lemmas": ["pratiprasavatva"],
                                "members": ["pratiprasava", "tva"]})

    def test_a_listed_derivative_keeps_the_dictionarys_members(self):
        (part,) = lemma_items("svarūpatvam")[0]["parts"]
        self.assertEqual(part.get("members"), ["svarūpa", "tva"])


## --- R4: hyphenated compounds ---------------------------------------------------------


class HyphenSegmentTests(_CaseGroupTests):
    """R4: a segment before a hyphen is a stem: no verbal reading, its citation form added."""

    @NEEDS_TABLES
    def test_the_hyphen_group_is_reached(self):
        """`mahā` -> `mahat` and `rāja` -> `rājan` are the stems of Huet's compound-initial forms."""
        self.assert_reached("hyphen")

    def test_a_free_kuru_keeps_its_verb(self):
        free, hyphenated = lemma_items("kuru kuru-kṣetre")
        self.assertIn("kṛ", free["parts"][0]["lemmas"])
        self.assertNotIn("kṛ", hyphenated["parts"][0]["lemmas"])
        self.assertIn("kṛ", all_lemmas("kuru"))

    @NEEDS_TABLES
    def test_the_citation_form_is_added_and_replaces_nothing(self):
        """The joined `rājapuruṣa` has the members `rāja`, `puruṣa`: both spellings must match."""
        first = parts("rāja-puruṣaḥ")[0][1]
        self.assertIn("rāja", first)
        self.assertIn("rājan", first)

    def test_the_monier_williams_citation_form_is_added(self):
        """`mano` is "in compound for `manas`" in Monier-Williams; no Heritage table is read."""
        first = parts("mano-rathaḥ")[0][1]
        self.assertIn("mano", first)
        self.assertIn("manas", first)

    def test_plus_is_read_like_the_hyphen(self):
        self.assertEqual(parts("kuru+kṣetre"), parts("kuru-kṣetre"))

    def test_a_verb_drops_its_key_with_it(self):
        """`āgacchati-` gave `ā` + `āgam`: the key `āgam` is built from `gam` and goes with it.

        Here that leaves the part empty, so it keeps all it has.
        """
        self.assertEqual(parts("āgacchati-kṣetre")[:2], [("ā", ["ā"]), ("gacchati", ["gam", "āgam"])])

    @NEEDS_TABLES
    def test_a_verb_drops_its_headword_with_it(self):
        """`āgatya-` gave `ā` + `āgam`|`āgatya`: the key and the headword are the verb's too."""
        self.assertEqual(parts("āgatya-kṣetre")[:2], [("ā", ["ā"]), ("gatya", ["gam", "āgam", "āgatya"])])

    def test_the_last_segment_is_read_as_a_free_word(self):
        self.assertEqual(parts("dharma-kṣetre")[-1], parts("kṣetre")[0])

    def test_a_sample_of_monier_williams_compounds(self):
        """`a-b` gives parts whose lemmas contain `a` and `b`, for two-member compounds."""
        misses = []
        sample = monier_williams_pairs()
        for left, right in sample:
            found = set(all_lemmas(f"{left}-{right}"))
            if not {left, right} <= found:
                misses.append((left, right, sorted(found)))
        self.assertEqual(misses, [], f"{len(misses)} of {len(sample)}")


def monier_williams_pairs(size=40):
    """Every n-th Monier-Williams compound whose `components` mark two members, both headwords."""
    with session_scope() as session:
        rows = session.execute(text(
            "SELECT DISTINCT components FROM mw WHERE components LIKE '%—%' AND components NOT LIKE '%—%—%' "
            "ORDER BY components")).fetchall()
        headwords = {row[0] for row in session.execute(text("SELECT DISTINCT keys_iast FROM mw"))}
    pairs = []
    for (components,) in rows:
        left, right = (ComponentMarks.letters(side) for side in components.split("—"))
        if len(left) > 2 and len(right) > 2 and left in headwords and right in headwords:
            pairs.append((left, right))
    step = max(1, len(pairs) // size)
    return pairs[::step][:size]


## --- R7: a verb form behind a headword -------------------------------------------


class VerbBehindHeadwordTests(unittest.TestCase):
    """R7: a verb form whose whole word is a headword keeps its preverb split."""

    @NEEDS_TABLES
    def test_agatya(self):
        """`gatya` is the absolutive of `gam` only in the Heritage tables."""
        self.assertEqual(parts("āgatya"), [("ā", ["ā"]), ("gatya", ["gam", "āgam", "āgatya"])])

    def test_nouns_keep_the_whole_word_rule(self):
        self.assertEqual(parts("virati"), [("virati", ["virati"])])
        self.assertEqual(parts("sev"), [("sev", ["sev"])])
        self.assertIn("samādhi", all_lemmas("samādhāv"))


## --- R2: a final ḥ that stands for s or r ----------------------------------------


def stems(word):
    """The lemmas `root_any_word` gives `word`, outside lemma mode; [] for a miss."""
    with session_scope() as session:
        return [entry[0] for entry in root_any_word(word, session=session, _memo={}) or []]


class PausaIndeclinableTests(unittest.TestCase):
    """R2: a word in `-ḥ` that the tables and Huet miss is the indeclinable row of its `-s` or `-r` spelling.

    The forms table files indeclinables under `-s` and `-r` (`akṣaraśas`,
    `rathyāntar`); the visarga spelling of a text reached none of them.  Every
    mode reads it: the retry is `root_any_word`'s.
    """

    def test_an_adverb_in_sas_in_every_mode(self):
        for word, lemma in (("akṣaraśaḥ", "akṣaraśas"), ("tilaśaḥ", "tilaśas")):
            with self.subTest(word=word):
                self.assertEqual(process(word, mode="roots", cached=False), [lemma])
                ## a dictionary that files the visarga spelling adds it after (rule of `from_resolution`)
                self.assertEqual([found[0] for _, found in parts(word)], [lemma])
                self.assertEqual([entry[0] for entry in process(word, cached=False)], [lemma])

    def test_an_r_spelling(self):
        """`rathyāntar`, one word: lemma mode cut it as `rathya` + `antaḥ`."""
        self.assertEqual(parts("rathyāntaḥ"), [("rathyāntar", ["rathyāntar"])])

    def test_the_whole_word_comes_before_a_preverb_split(self):
        self.assertEqual(stems("atyuccaiḥ"), ["atyuccais"])

    def test_only_indeclinable_rows_are_read(self):
        """`amantar` is the vocative of `amantṛ`, not an indeclinable: no reading."""
        self.assertEqual(stems("amantaḥ"), [])

    def test_duh_stays_a_compound_cut(self):
        """The prefix re-join reads `duḥ` by its own spelling (tests/test_prefix_merge.py)."""
        self.assertEqual(stems("duḥ"), [])

    def test_a_hit_keeps_its_reading(self):
        self.assertEqual(stems("tataḥ"), ["tata"])

    def test_not_in_the_scanners_cut_choice(self):
        """With `śvaḥ` -> `śvas` there, the scanner cut `yadaśvaḥ` as `yada` + `śvaḥ`."""
        roots = process("yadaśvaḥ", mode="roots", cached=False)
        flat = [root for found in roots for root in (found if isinstance(found, (list, tuple)) else [found])]
        self.assertIn("aśva", flat)
        self.assertNotIn("śvas", flat)


## --- R1: the augment after a preverb in -ā -----------------------------------------


class AugmentPredicateTests(unittest.TestCase):
    """R1: `is_augmented_verb` is true for the imperfect, aorist and conditional only."""

    def entry(self, code, forms=None):
        return ["gam", type_map.get(code, code), [("Third", "Sg")], forms or ["a"] * 9, "x"]

    def test_the_augmented_tenses(self):
        for code in ("ipf-1a", "ipf-ca", "aor-a", "aor-m", "con-a"):
            with self.subTest(code=code):
                self.assertTrue(is_augmented_verb(self.entry(code)))

    def test_other_verbs_and_nouns(self):
        for code in ("pre-1a", "opt-1a", "ipv-1a", "fut-a", "prf-a", "inj-a"):
            with self.subTest(code=code):
                self.assertFalse(is_augmented_verb(self.entry(code)))
        self.assertFalse(is_augmented_verb(["gata", "masculine noun/adjective ending in -a", [], ["a"] * 24, "x"]))
        self.assertFalse(is_augmented_verb("agacchat"))


class AugmentTests(unittest.TestCase):
    """R1: `ā` + `agacchat` is written `āgacchat`; the augmented verb is tried first after `ā` and `parā`."""

    def test_the_imperfect_after_a(self):
        self.assertEqual(parts("āgacchat")[0], ("ā", ["ā"]))
        self.assertEqual(parts("āgacchat")[1][0], "agacchat")
        self.assertIn("gam", parts("āgacchat")[1][1])
        self.assertIn("gam", process("āgacchat", mode="roots", cached=False))

    def test_an_outer_preverb(self):
        """`samānayat` is `sam` + `ā` + `anayat`; `nī` was lost to `saman`."""
        found = all_lemmas("samānayat")
        self.assertLessEqual({"sam", "ā", "nī"}, set(found))
        roots = process("samānayat", mode="roots", cached=False)
        self.assertIn("nī", roots)
        self.assertNotIn("saman", roots)

    def test_para(self):
        self.assertIn("ji", all_lemmas("parājayat"))
        self.assertEqual(parts("parājayat")[0], ("parā", ["parā"]))

    def test_an_unaugmented_form_is_read_as_before(self):
        """The present `āgacchati` has no augment: `ā` + `gacchati`."""
        self.assertEqual([form for form, _ in parts("āgacchati")], ["ā", "gacchati"])

    def test_a_finite_verb_as_written_keeps_its_reading(self):
        """`āyāti` is `ā` + `yāti` (`yā`); `ayāti` is also the aorist passive of `yat`."""
        roots = process("āyāti", mode="roots", cached=False)
        self.assertIn("yā", [root for found in roots for root in ([found] if isinstance(found, str) else found)])
        self.assertNotIn("yat", all_lemmas("āyāti"))
        self.assertNotIn("yat", str(roots))

    def test_a_word_of_the_current_tables_is_not_split(self):
        """`ādatta` is a noun of the forms table; the augment does not beat a word the tables have."""
        self.assertEqual(parts("ādatta"), [("ādatta", ["ādatta"])])

    def test_the_scanners_cut_choice_still_reads_the_augment(self):
        """With `heritage=False` no Huet reading is read, so Huet's noun `āsthā` cannot keep the augment out."""
        with session_scope() as session:
            found = root_any_word("āsthāt", session=session, _memo={}, heritage=False)
        self.assertIn("sthā", [entry[0] for entry in found or []])


def flat_roots(word):
    """Every root `roots` mode gives `word`, alternatives flattened."""
    found = process(word, mode="roots", cached=False)
    return [root for item in found for root in ([item] if isinstance(item, str) else item)]


@NEEDS_TABLES
class AugmentBeforeHuetTests(_CaseGroupTests):
    """R1, narrowed by the owner (2026-12-01): the augment wins only over a participle or verb reading of Huet.

    A whole word only Huet reads gives way to the augment when every Huet
    reading of it is a participle or a verb form (`ānayat`: the participle
    `ānayat`, the causative of `an`), and lemma mode keeps them as more lemmas
    of the stem.  A noun or an indeclinable Huet reads stays, in every mode:
    `āśiṣaḥ` is `āśis`, not `ā` + the aorist of `śās`.
    """

    ## not reached, and why: `ādatta` is a word of the forms table, which the
    ## augment does not beat; `abhyāgacchat` reaches lemma mode through the
    ## splitter, whose preverb table has no `ā` (functions/inflect.py); `āsthāt`
    ## is Huet's noun `āsthā`, which the narrower rule keeps
    OPEN = {"ādatta", "abhyāgacchat", "āsthāt"}

    def test_the_augment_group_is_reached(self):
        for case in group("augment")["cases"]:
            if case["word"] in self.OPEN:
                continue
            with self.subTest(word=case["word"]):
                items = lemma_items(case["word"])
                self.assertTrue(CASES.reached(case, items), items)

    def test_huets_participle_and_verb_are_kept_in_lemma_mode(self):
        """`ānayat` is `ā` + `anayat` (`nī`); Huet's participle `ānayat` and the causative `an` stay lemmas."""
        found = parts("ānayat")
        self.assertEqual(found[0], ("ā", ["ā"]))
        self.assertIn("nī", found[1][1])
        self.assertIn("ānayat", found[1][1])
        self.assertIn("an", found[1][1])

    def test_huets_whole_word_is_not_returned_in_the_older_modes(self):
        roots = process("ānayat", mode="roots", cached=False)
        self.assertIn("nī", roots)
        self.assertNotIn("an", roots)

    def test_a_noun_huet_reads_stays_in_lemma_mode(self):
        """`āśiṣaḥ` and `āśiṣam` are `āśis`; `āsthāt` is `āsthā`: no part `ā`, no aorist."""
        for word, lemma, verb in (("āśiṣaḥ", "āśis", "śās"), ("āśiṣam", "āśis", "śās"), ("āsthāt", "āsthā", "sthā")):
            with self.subTest(word=word):
                found = parts(word)
                self.assertEqual(len(found), 1, found)
                self.assertIn(lemma, found[0][1])
                self.assertNotIn(verb, found[0][1])

    def test_a_noun_huet_reads_is_not_cut_after_a(self):
        """`ākhyam` and `ākhyān` (Huet's `ākhyā`) were cut `ā` + `khyā`."""
        for word in ("ākhyam", "ākhyān"):
            with self.subTest(word=word):
                self.assertNotIn(("ā", ["ā"]), parts(word))
                self.assertNotIn("khyā", all_lemmas(word))
                self.assertNotIn("khyā", flat_roots(word))

    def test_a_noun_huet_reads_keeps_the_older_modes_off_the_augment(self):
        """Huet's noun is lemma mode's only, so the older modes read `āśiṣaḥ` as before R1, never as `śās`."""
        for word in ("āśiṣaḥ", "āśiṣam", "eṣāmāśiṣaḥ"):
            with self.subTest(word=word):
                self.assertNotIn("śās", flat_roots(word))

    def test_an_indeclinable_huet_reads_stays(self):
        """`āditaḥ` is Huet's adverb `āditas` (and the participle `ādita`), not `ā` + the aorist `adita` of `dā`."""
        self.assertIn("āditas", flat_roots("āditaḥ"))
        self.assertNotIn("dā", flat_roots("āditaḥ"))
        self.assertNotIn("dā", all_lemmas("āditaḥ"))


## --- R8: masculine forms of -an stems ------------------------------------------------


def derive_an(word):
    with session_scope() as session:
        return an_stem_deriver.derive(word, session=session)


class AnMasculineTests(_CaseGroupTests):
    """R8: a masculine strong form of a stem the forms table declines as a neuter only (`mahātmā`).

    known-errors.md, section 1, "Test once fixed": `mahātmā`, `mahātmānam`,
    `mahātmānaḥ` -> `mahātman` in `roots` and lemma mode.  `yuvānam` and
    `yūnaḥ` are Huet's, in lemma mode; `yuvā` is a hit under another reading
    and stays (the appendix of documentation/lemma-repairs-handoff.md).
    """

    STRONG = ("mahātmā", "mahātmānam", "mahātmānaḥ", "mahātmānau")

    def test_the_strong_forms_in_roots_and_lemma_mode(self):
        for word in self.STRONG:
            with self.subTest(word=word):
                self.assertEqual(process(word, mode="roots", cached=False), ["mahātman"])
                (part,) = lemma_items(word)[0]["parts"]
                self.assertEqual(part["lemmas"], ["mahātman"])

    def test_the_derived_entry(self):
        derived = derive_an("mahātmā")
        self.assertEqual(
            (derived.lemma, derived.base, derived.model, derived.tags, derived.members),
            ("mahātman", "mahātman", "m_an", [("Nom", "Sg")], ()),
        )
        self.assertEqual(derived.forms[:4], ["mahātmā", "mahātmānau", "mahātmānaḥ", "mahātmānam"])
        self.assertEqual(derived.forms[6], "mahātmanā")

    def test_a_neuter_whose_oblique_cells_differ_is_not_read(self):
        """`nāman` syncopates (`nāmnā`), `yuvan` too (`yuvnā`), `karman` has `ṇ` and a masculine row."""
        for word in ("nāmā", "yuvānam", "karmā"):
            with self.subTest(word=word):
                self.assertIsNone(derive_an(word))

    def test_only_a_strong_form_licenses(self):
        """The weak and middle cells are the neuter's too, and a neuter form is no masculine."""
        for word in ("mahātmanā", "mahātma", "mahātmāni", "janmani"):
            with self.subTest(word=word):
                self.assertIsNone(derive_an(word))

    def test_a_word_the_tables_have_does_not_reach_it(self):
        """`ātmā` is a row of the masculine `ātman`."""
        self.assertEqual(process("ātmā", mode="roots", cached=False), ["ātman"])

    @NEEDS_TABLES
    def test_the_an_masculine_group_is_reached(self):
        self.assert_reached("an-masculine")


## --- Fix round E: one name per root ---------------------------------------------------


@NEEDS_TABLES
class HuetRootNameTests(unittest.TestCase):
    """A root Huet names otherwise comes out under the current tables' name (owner, 2026-12-01).

    The output feeds a search index, so a root has one name whichever table
    answered: `dhyāyati` was `dhyai` (current tables) and `dhyātvā` `dhyā`
    (Huet).  `tools/heritage_lemma_overrides.tsv` renames 24 Huet roots;
    documentation/heritage-morphology.md, "Lemma names".
    """

    ## (a form only Huet has, the current tables' name, Huet's own name)
    CASES = (
        ("dhyātvā", "dhyai", "dhyā"),
        ("hūtvā", "hve", "hū"),
        ("syūtvā", "siv", "sīv"),
        ("praṣṭum", "prach", "praś"),
        ("śūtvā", "śvi", "śū"),
    )

    def test_a_huet_form_takes_the_current_name_in_every_mode(self):
        for word, name, huet in self.CASES:
            with self.subTest(word=word):
                self.assertIn(name, flat_roots(word))
                self.assertNotIn(huet, flat_roots(word))
                self.assertIn(name, all_lemmas(word))
                self.assertNotIn(huet, all_lemmas(word))

    def test_a_participle_is_linked_to_the_current_name(self):
        """`dhyātaḥ` had `dhyai` (current tables) and `dhyā` (Huet's link)."""
        found = all_lemmas("dhyātaḥ")
        self.assertIn("dhyai", found)
        self.assertNotIn("dhyā", found)

    def test_the_current_tables_give_the_same_name(self):
        for word, name in (("dhyāyati", "dhyai"), ("hvayati", "hve"), ("pṛcchati", "prach"), ("śvayati", "śvi")):
            with self.subTest(word=word):
                self.assertIn(name, flat_roots(word))


if __name__ == "__main__":
    unittest.main()
