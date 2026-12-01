"""CSL verb tables store third, second, then first person, each Sg/Du/Pl."""

import unittest

from process_sanskrit import process
from process_sanskrit.utils.paradigm import NOMINAL_CASES, NUMBERS, VERBAL_PERSONS, cell_index, cell_tag, tags_for
from process_sanskrit.utils.resourcePaths import get_database_path


# The bhū present active paradigm in CSL's stored order. Expected tags are
# explicit grammatical readings, independent of the parser's row arithmetic.
PRESENT_BHU = (
    ("bhavati", ("Third", "Sg")),
    ("bhavataḥ", ("Third", "Du")),
    ("bhavanti", ("Third", "Pl")),
    ("bhavasi", ("Second", "Sg")),
    ("bhavathaḥ", ("Second", "Du")),
    ("bhavatha", ("Second", "Pl")),
    ("bhavāmi", ("First", "Sg")),
    ("bhavāvaḥ", ("First", "Du")),
    ("bhavāmaḥ", ("First", "Pl")),
)


class VerbPersonTests(unittest.TestCase):
    def test_present_paradigm_covers_every_person_and_number(self):
        forms = [word for word, _ in PRESENT_BHU]
        for word, expected in PRESENT_BHU:
            with self.subTest(word=word):
                self.assertEqual(
                    tags_for(forms, word, rows=VERBAL_PERSONS), [expected]
                )


class CellIndexTests(unittest.TestCase):
    """`cell_index` and `cell_tag`: the one place a table read across is indexed."""

    def test_a_nominal_cell(self):
        self.assertEqual(cell_index("Dat", "Sg"), 9)
        self.assertEqual(cell_tag(9), ("Dat", "Sg"))

    def test_a_verbal_cell(self):
        self.assertEqual(cell_index("First", "Pl", rows=VERBAL_PERSONS), 8)
        self.assertEqual(cell_tag(8, rows=VERBAL_PERSONS), ("First", "Pl"))

    def test_other_names_for_the_rows_and_numbers(self):
        """Huet's file names the cases and numbers its own way, in the same order."""
        huet_cases = ("nom", "acc", "ins", "dat", "abl", "gen", "loc", "voc")
        self.assertEqual(cell_index("voc", "du", rows=huet_cases, numbers=("sg", "du", "pl")), 22)

    def test_every_cell_round_trips(self):
        for rows in (NOMINAL_CASES, VERBAL_PERSONS):
            for index in range(len(rows) * len(NUMBERS)):
                with self.subTest(rows=rows[0], index=index):
                    self.assertEqual(cell_index(*cell_tag(index, rows=rows), rows=rows), index)

    def test_tags_for_names_the_same_cells(self):
        forms = [word for word, _ in PRESENT_BHU]
        for index, word in enumerate(forms):
            self.assertEqual(tags_for(forms, word, rows=VERBAL_PERSONS), [cell_tag(index, rows=VERBAL_PERSONS)])


@unittest.skipUnless(get_database_path().exists(), "lexicon database is not installed")
class PublicVerbPersonTests(unittest.TestCase):
    def test_public_morphology_preserves_person_across_tenses_and_scripts(self):
        cases = PRESENT_BHU + (
            ("abhavat", ("Third", "Sg")),
            ("abhavam", ("First", "Sg")),
            ("bhaviṣyati", ("Third", "Sg")),
            ("bhaviṣyāmi", ("First", "Sg")),
            ("भवति", ("Third", "Sg")),
        )
        for word, expected in cases:
            with self.subTest(word=word):
                # Some surfaces also have nominal/dictionary readings.
                verbs = [
                    entry for entry in process(word, cached=False)
                    if entry[0] == "bhū" and entry[1].startswith("verb,")
                ]
                self.assertTrue(verbs)
                for entry in verbs:
                    self.assertEqual(entry[2], [expected])


if __name__ == "__main__":
    unittest.main()
