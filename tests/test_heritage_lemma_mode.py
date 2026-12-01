"""Lemma mode with the Heritage tables: participle roots, `-tas` members, the two hit classes.

These tests need a database built by `tools/build_heritage_morphology.py` and
skip, saying so, without one.  The word lists come from
`benchmarks/lemma-search-cases.json`, scored with the rule its description
gives (`CaseFile`, scripts/analysis_snapshot.py).  See
documentation/heritage-morphology.md and documentation/lemma-mode.md.
"""

import unittest

from process_sanskrit import process
from scripts.analysis_snapshot import ROOT, CaseFile
from tests.heritage_fixtures import NEEDS_TABLES

CASES = CaseFile(ROOT / "benchmarks" / "lemma-search-cases.json")


def lemmas(text):
    return process(text, mode="lemmas", cached=False)


def parts(word):
    result = lemmas(word)
    assert len(result) == 1, result
    return [(part["form"], part["lemmas"]) for part in result[0]["parts"]]


def all_lemmas(word):
    return [lemma for _, found in parts(word) for lemma in found]


@NEEDS_TABLES
class CaseFileFloorTests(unittest.TestCase):
    """Each group of the case file that carries a `floor_after_huet` reaches it."""

    def test_every_floor_is_reached(self):
        for group in CASES.groups:
            floor = group.get("floor_after_huet")
            if floor is None:
                continue
            reached = [case["word"] for case in group["cases"] if CASES.reached(case, lemmas(case["word"]))]
            with self.subTest(group=group["id"]):
                self.assertGreaterEqual(len(reached), floor, f"{group['id']}: {len(reached)} of {floor}: {reached}")


@NEEDS_TABLES
class ParticipleRootTests(unittest.TestCase):
    def test_a_past_participle_gains_its_root(self):
        self.assertEqual(parts("gataḥ"), [("gataḥ", ["gata", "gam"])])

    def test_a_present_participle_gains_its_root(self):
        self.assertEqual(parts("gacchan"), [("gacchan", ["gacchat", "gam"])])

    def test_a_preverb_stays_a_part_and_the_root_gets_its_key(self):
        """`saṃgacchan`: `sam` and `gam` stay two parts, and the root its compound."""
        found = parts("saṃgacchan")
        self.assertEqual(found[0], ("sam", ["sam"]))
        self.assertIn("gam", found[1][1])
        self.assertIn("saṃgam", found[1][1])

    def test_a_linked_participle_is_not_rejoined_with_its_preverb(self):
        """The brief's `anugataḥ` is a word of the current tables; `anuvartamānaḥ` reaches the stripper."""
        self.assertEqual(
            parts("anuvartamānaḥ"),
            [("anu", ["anu"]), ("vartamānaḥ", ["vartamāna", "vṛt", "anuvartamāna", "anuvṛt"])],
        )

    def test_a_linked_root_brings_its_suppletive_root(self):
        self.assertEqual(parts("paśyan"), [("paśyan", ["paśyat", "paś", "dṛś"])])

    def test_a_participle_whose_nominative_is_a_lexical_indeclinable_gets_no_root(self):
        self.assertNotIn("tan", all_lemmas("tataḥ"))


@NEEDS_TABLES
class HitClassTests(unittest.TestCase):
    def test_a_lexeme_the_tables_do_not_decline_is_read_beside_the_hit(self):
        self.assertEqual(all_lemmas("bhuvaḥ")[:2], ["bhuva", "bhū"])

    def test_a_lexical_indeclinable_is_read_beside_the_hit(self):
        self.assertIn("tatas", all_lemmas("tataḥ"))
        self.assertIn("tatas", all_lemmas("tato"))


@NEEDS_TABLES
class SuffixMemberTests(unittest.TestCase):
    def test_an_adverb_in_tas_has_its_base_and_tas_as_members(self):
        (part,) = lemmas("yogataḥ")[0]["parts"]
        self.assertIn("yogatas", part["lemmas"])
        self.assertEqual(part["members"], ["yoga", "tas"])


@NEEDS_TABLES
class GuardTests(unittest.TestCase):
    """What the guards are for: the right reading is not lost to a Huet coincidence."""

    def test_tajjapas_keeps_japa(self):
        """`japa` first; the lexeme class adds `japā` after it (see the hit-class breakdown)."""
        form, found = parts("tajjapas")[-1]
        self.assertEqual((form, found[0]), ("japaḥ", "japa"))

    def test_klesavad_keeps_klesa(self):
        self.assertEqual([found for _, found in parts("kleśavad")], [["kleśa"], ["vat"]])

    def test_atrayam_is_split_as_it_was(self):
        """Yoga Sūtra 3.51: the stripper took `a` + Huet's absolutive `trāyam`."""
        self.assertEqual(process("atrāyaṃ", mode="roots", cached=False), ["atra", ("aya", "idam")])
        self.assertEqual(parts("atrāyaṃ")[0], ("atra", ["atra"]))
        self.assertIn("idam", all_lemmas("atrāyaṃ"))

    def test_the_class_nasal_outside_sam_keeps_the_current_lemma(self):
        """1.8.0: `ahaṃkāra` (members `aham`, `kāra`), `alaṃkāra`, `śaṃkara`."""
        found = lemmas("ahaṅkāraḥ")[0]["parts"]
        self.assertEqual((found[0]["lemmas"][0], found[0].get("members")), ("ahaṃkāra", ["aham", "kāra"]))
        self.assertEqual(all_lemmas("alaṅkāraḥ")[0], "alaṃkāra")
        self.assertEqual(all_lemmas("śaṅkaraḥ")[0], "śaṃkara")

    def test_a_verbs_root_gains_no_participle_root(self):
        """`yatate` is the verb `yat`; `yat` the pronoun; `itaḥ` the indeclinable `itas` or a dual of `i`."""
        self.assertEqual(all_lemmas("yatate"), ["yat"])
        self.assertNotIn("i", all_lemmas("yat"))
        self.assertNotIn("vā", all_lemmas("uta"))

    def test_both_nasal_spellings_keep_the_current_lemma(self):
        self.assertIn("saṃkara", all_lemmas("smṛtisaṃkaraś"))
        self.assertIn("saṃkara", all_lemmas("saṅkaraḥ"))


@NEEDS_TABLES
class OtherModesTests(unittest.TestCase):
    """`roots` mode with the tables gives what 1.8.0 gave (the baseline snapshot's values).

    Five words the current tables answer, among them a participle and the two
    hit-class forms, and two split words the guards protect (`kleśavad`: the
    scanner's cut choice reads no Huet; `tajjapas`: the retries try the
    current tables first).
    """

    HITS_AS_ON_1_8_0 = {
        "gacchati": ["gacchati", "gam"],
        "karoti": ["karoti", "kṛ"],
        "gataḥ": ["gata"],
        "tataḥ": ["tata"],
        "bhuvaḥ": ["bhuvaḥ", "bhuva"],
    }
    SPLITS_AS_ON_1_8_0 = {
        "kleśavad": ["kleśa", "vat"],
        "tajjapas": ["tad", "japa"],
    }

    def test_a_hit_gives_its_1_8_0_roots(self):
        for word, expected in self.HITS_AS_ON_1_8_0.items():
            with self.subTest(word=word):
                self.assertEqual(process(word, mode="roots", cached=False), expected)

    def test_a_guarded_split_gives_its_1_8_0_roots(self):
        for word, expected in self.SPLITS_AS_ON_1_8_0.items():
            with self.subTest(word=word):
                self.assertEqual(process(word, mode="roots", cached=False), expected)


if __name__ == "__main__":
    unittest.main()
