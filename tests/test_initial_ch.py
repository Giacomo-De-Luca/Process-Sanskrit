"""An initial `ch` is the sandhi spelling of `ś` after a final `t`/`d`.

`tat śrutvā` is printed `tac chrutvā`.  The single-word cascade tested
`text[0:1] == "ch"`, one character against two, so its `ś` retry never ran and
`chāstram` came back as `cha` + `tra`.  Now a word that neither the forms
tables nor the dictionaries know is read with `ś` (`chāstram` -> `śāstra`),
and an attested `ch` word keeps its own reading: the retry comes after the
whole-word dictionary check.

See documentation/initial-ch.md.  `cached=False` throughout.
"""

import unittest

from process_sanskrit import process
from process_sanskrit.utils.lexicalResources import read_initial_sandhi
from process_sanskrit.utils.resourcePaths import get_database_path
from tests.heritage_fixtures import NEEDS_TABLES


def roots(text):
    return process(text, mode="roots", cached=False, input_scheme="IAST")


def lemmas(text):
    return [
        [(part["form"], part["lemmas"]) for part in item["parts"]]
        for item in process(text, mode="lemmas", cached=False, input_scheme="IAST")
    ]


class ReadingTests(unittest.TestCase):
    """`read_initial_sandhi`: an initial `ch` as the `ś` it stands for (no database)."""

    def test_an_initial_ch_reads_sa(self):
        self.assertEqual(read_initial_sandhi("chrutvā"), "śrutvā")
        self.assertEqual(read_initial_sandhi("chāstram"), "śāstram")

    def test_only_the_initial_letters_are_read(self):
        self.assertEqual(read_initial_sandhi("ucchrita"), "ucchrita")
        self.assertEqual(read_initial_sandhi("cakṣuḥ"), "cakṣuḥ")
        self.assertEqual(read_initial_sandhi("śāstram"), "śāstram")
        self.assertEqual(read_initial_sandhi(""), "")


@unittest.skipUnless(get_database_path().exists(), "lexicon database is not installed")
class SingleWordTests(unittest.TestCase):
    def test_a_sandhi_spelling_reaches_its_sa_stem(self):
        self.assertEqual(roots("chāstram"), ["śāstra"])
        self.assertEqual(roots("chivaḥ"), ["śiva"])
        self.assertEqual(roots("chṛṇu"), ["śru"])

    def test_an_attested_ch_headword_keeps_its_reading(self):
        """`chur` and `chup` are Monier-Williams roots, `chava` a Pali (CPED) and
        BHS headword; each also has a `ś` reading (`śuc`, `śubh`, `śava`)."""
        self.assertEqual(roots("chur"), ["chur"])
        self.assertEqual(roots("chup"), ["chup"])
        self.assertEqual(roots("chava"), ["chava"])

    def test_a_declined_ch_word_is_unchanged(self):
        """`chalau` is also a form of `śala`; the forms table answers first."""
        self.assertEqual(roots("chāyā"), ["chāyā"])
        self.assertEqual(roots("chalau"), ["chala"])
        self.assertEqual(roots("chidyate"), ["chid"])

    def test_in_lemma_mode(self):
        self.assertEqual(lemmas("chāstram"), [[("śāstram", ["śāstra"])]])

    def test_in_lemma_mode_running_text(self):
        """Lemma mode reads each word through the cascade, so the edition's
        spacing (`tac chāstram`) is enough."""
        self.assertEqual(lemmas("tac chāstram")[1], [("śāstram", ["śāstra"])])


@unittest.skipUnless(get_database_path().exists(), "lexicon database is not installed")
class HeritageTests(unittest.TestCase):
    @NEEDS_TABLES
    def test_an_absolutive_needs_the_heritage_tables(self):
        """The current forms tables have no absolutive `śrutvā`."""
        self.assertEqual(roots("chrutvā"), ["śru"])
        self.assertEqual(lemmas("tac chrutvā")[1], [("śrutvā", ["śru"])])


if __name__ == "__main__":
    unittest.main()
