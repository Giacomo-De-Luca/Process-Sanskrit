"""`HeritageSource`: Huet's morphology XML read one line at a time, without the database.

The published DTD is older than the data, so the reader does not validate
against it.  It pins the element inventory observed in the 2026-09-30 file and
fails on anything new: a release that adds an element must be looked at before
it is imported.  See documentation/heritage-morphology.md.
"""

import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from process_sanskrit.utils.heritageSource import (
    HeritageChecksumError,
    HeritageInventoryError,
    HeritageReading,
    HeritageSource,
)
from process_sanskrit.utils.heritageTables import HeritageSpelling

HEADER = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<!DOCTYPE forms SYSTEM "SL_morph.dtd">',
    "<!-- Header",
    '<meta name="title" content="Sanskrit Morphology"">',
    '<meta name="author" content="Gérard Huet"><meta name="date" content="30 Septembre 2026">',
    '<meta name="copyright" content="© Gérard Huet 1994-2026">',
    '<meta name="keywords" content="sanskrit; morphology"> -->',
    "<forms>",
]

LINES = [
    '<f form="gacCan"><pa><na><nom/><sg/><mas/></na><kr><cj><prim/></cj><no><ppr gn="1"><para/></ppr></no></kr></pa><s stem="gacCat"/></f>',
    '<f form="aMSakAByAm"><na><abl/><du/><mas/></na><na><dat/><du/><mas/></na><na><ins/><du/><mas/></na><s stem="aMSaka#2"/></f>',
    '<f form="aMSayitA"><v><cj><prim/></cj><sys><tp><fut2/><para/></tp></sys><np><sg/><trd/></np></v><s stem="aMSa"/></f>',
    '<f form="BAvayet"><v><cj><ca/></cj><sys><prs><md><op/></md><para/></prs></sys><np><sg/><trd/></np></v><s stem="BU#1"/></f>',
    '<f form="agamat"><v><cj><prim/></cj><sys><tp><aor gn="2"/><para/></tp></sys><np><sg/><trd/></np></v><s stem="gam"/></f>',
    '<f form="gamyate"><v><cj><prim/></cj><sys><pas><md><pr/></md></pas></sys><np><sg/><trd/></np></v><s stem="gam"/></f>',
    '<f form="gatvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="gam"/></f>',
    '<f form="gantum"><vu><cj><prim/></cj><iv><inf/></iv></vu><s stem="gam"/></f>',
    '<f form="gantum"><vu><cj><prim/></cj><iv><inf/></iv></vu><s stem="gam"/></f>',
    '<f form="yogatas"><uf><tasil/></uf><s stem="yoga"/></f>',
    '<f form="kAram"><uf></uf><s stem="kf#1"/></f>',
    '<f form="aMSa"><iic/><s stem="aMSa"/></f>',
    '<f form="aMSakI"><iiv/><s stem="aMSaka#2"/></f>',
    '<f form="kartavyam"><pa><na><nom/><sg/><neu/></na><kr><cj><prim/></cj><no><pfutp><tav/></pfutp></no></kr></pa><s stem="kartavya"/></f>',
    '<f form="AtmA"><na><nom/><sg/><dei/></na><s stem="Atman"/></f>',
    '<f form="go_agram"><na><nom/><sg/><neu/></na><s stem="go_agra"/></f>',
    '<pv form="sam"/>',
]

FOOTER = ["</forms>"]


def write_source(directory, lines):
    path = Path(directory) / "SL_morph.xml.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(HEADER + lines + FOOTER) + "\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class _SourceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path, self.sha256 = write_source(self.directory.name, LINES)

    def source(self, lines=None):
        if lines is None:
            return HeritageSource(self.path, self.sha256)
        path, sha256 = write_source(tempfile.mkdtemp(dir=self.directory.name), lines)
        return HeritageSource(path, sha256)

    def readings(self, lines=None):
        return list(self.source(lines).readings())


class ChecksumTests(_SourceTest):
    def test_the_pinned_checksum_is_accepted(self):
        self.assertEqual(self.source().verify(), self.sha256)

    def test_a_checksum_mismatch_raises_before_anything_is_read(self):
        source = HeritageSource(self.path, "0" * 64)
        with self.assertRaises(HeritageChecksumError):
            list(source.readings())

    def test_a_verified_file_is_hashed_once(self):
        """The build verifies before it copies the database; reading the file does not hash it again."""
        source = self.source()
        with patch("process_sanskrit.utils.heritageSource.hashlib.sha256", wraps=hashlib.sha256) as digest:
            source.verify()
            list(source.readings())
            list(source.readings())
        self.assertEqual(digest.call_count, 1)

    def test_an_unverified_file_is_hashed_when_read(self):
        source = self.source()
        with patch("process_sanskrit.utils.heritageSource.hashlib.sha256", wraps=hashlib.sha256) as digest:
            list(source.readings())
        self.assertEqual(digest.call_count, 1)


class InventoryTests(_SourceTest):
    def test_every_line_kind_of_the_file_is_read(self):
        kinds = {reading.kind for reading in self.readings()}
        self.assertEqual(kinds, {"na", "pa", "v", "vu", "uf", "iic", "iiv"})

    def test_an_unknown_element_fails(self):
        line = '<f form="gatvA"><vu><cj><prim/></cj><iv><pef/></iv></vu><s stem="gam"/></f>'
        with self.assertRaises(HeritageInventoryError):
            self.readings([line])

    def test_an_unknown_reading_kind_fails(self):
        line = '<f form="ca"><avya/><s stem="ca"/></f>'
        with self.assertRaises(HeritageInventoryError):
            self.readings([line])

    def test_an_unknown_attribute_fails(self):
        line = '<f form="agamat"><v><cj><prim/></cj><sys><tp><aor class="2"/><para/></tp></sys><np><sg/><trd/></np></v><s stem="gam"/></f>'
        with self.assertRaises(HeritageInventoryError):
            self.readings([line])

    def test_an_unknown_line_fails(self):
        with self.assertRaises(HeritageInventoryError):
            self.readings(['<g form="x"/>'])

    def test_the_inventory_is_counted(self):
        source = self.source()
        list(source.readings())
        self.assertEqual(source.report.lines, len([line for line in LINES if line.startswith("<f ")]))
        self.assertEqual(source.report.preverbs, 1)
        self.assertEqual(source.report.readings["na"], 4)


class ReadingTests(_SourceTest):
    def reading(self, form, kind=None):
        found = [reading for reading in self.readings() if reading.form == form and kind in (None, reading.kind)]
        self.assertTrue(found, form)
        return found[0]

    def test_a_nominal_reading_names_its_cell(self):
        reading = self.reading("aMSakAByAm")
        self.assertEqual((reading.stem, reading.homonym, reading.paradigm), ("aMSaka", 2, "n.m"))
        cells = sorted(r.cell for r in self.readings() if r.form == "aMSakAByAm")
        ## Inst, Dat, Abl dual of a 24-cell table read across
        self.assertEqual(cells, [7, 10, 13])

    def test_a_participle_names_kind_voice_class_and_gender(self):
        reading = self.reading("gacCan")
        self.assertEqual(reading.paradigm, "p.prim.ppr.para.1.m")
        self.assertEqual(reading.cell, 0)

    def test_a_gerundive_names_its_suffix(self):
        self.assertEqual(self.reading("kartavyam").paradigm, "p.prim.pfutp.tav.n")

    def test_the_periphrastic_future_is_read(self):
        """`fut2` occurs 14,049 times and the DTD does not declare it."""
        reading = self.reading("aMSayitA")
        self.assertEqual(reading.paradigm, "v.prim.tp.fut2.para")
        self.assertEqual(reading.cell, 0)

    def test_a_finite_verb_cell_follows_the_stored_person_order(self):
        """Third person first, as `VERBAL_PERSONS` stores it."""
        self.assertEqual(self.reading("BAvayet").paradigm, "v.ca.prs.op.para")
        self.assertEqual(self.reading("BAvayet").cell, 0)

    def test_the_aorist_class_is_an_attribute(self):
        self.assertEqual(self.reading("agamat").paradigm, "v.prim.tp.aor.2.para")

    def test_the_passive_has_no_voice(self):
        self.assertEqual(self.reading("gamyate").paradigm, "v.prim.pas.pr")

    def test_absolutive_and_infinitive(self):
        self.assertEqual(self.reading("gatvA").paradigm, "u.prim.abs")
        self.assertEqual(self.reading("gantum").paradigm, "u.prim.inf")
        self.assertIsNone(self.reading("gatvA").cell)

    def test_an_empty_indeclinable_is_read_as_such(self):
        """11 `<uf></uf>` are empty in the file (`kAram` under `kf#1`)."""
        reading = self.reading("kAram")
        self.assertEqual((reading.kind, reading.paradigm), ("uf", "i.none"))

    def test_tasil_and_compound_initial(self):
        self.assertEqual(self.reading("yogatas").paradigm, "i.tasil")
        self.assertEqual(self.reading("aMSa").paradigm, "c.iic")
        self.assertEqual(self.reading("aMSakI").paradigm, "c.iiv")

    def test_the_gender_dei_is_kept(self):
        self.assertEqual(self.reading("AtmA").paradigm, "n.x")


class LinePolicyTests(_SourceTest):
    def test_duplicate_lines_are_all_read(self):
        """The file repeats lines (`gantum` twice); the builder's tables keep one row."""
        self.assertEqual(len([r for r in self.readings() if r.form == "gantum"]), 2)

    def test_a_form_with_a_hiatus_mark_is_skipped_and_counted(self):
        """`_` marks a hiatus in 462 forms and is a pattern character here."""
        source = self.source()
        readings = list(source.readings())
        self.assertFalse([r for r in readings if "_" in r.form])
        self.assertEqual(source.report.skipped_hiatus, 1)

    def test_every_reading_knows_its_line(self):
        lines = [reading.line for reading in self.readings()]
        self.assertEqual(lines, sorted(lines))
        self.assertTrue(all(isinstance(line, int) and line > 0 for line in lines))


class SpellingTests(unittest.TestCase):
    def test_slp1_to_iast(self):
        self.assertEqual(HeritageSource.iast("gacCan"), "gacchan")
        self.assertEqual(HeritageSource.iast("saYjYA"), "sañjñā")
        self.assertEqual(HeritageSource.iast("fc"), "ṛc")

    def test_pausa_spelling_of_a_final_s_or_r(self):
        self.assertEqual(HeritageSpelling.pausa("japas"), "japaḥ")
        self.assertEqual(HeritageSpelling.pausa("punar"), "punaḥ")
        self.assertEqual(HeritageSpelling.pausa("gacchan"), "gacchan")

    def test_lookup_keys_cover_both_nasal_spellings(self):
        """A text writes `saṃkaraḥ`; Huet writes the class nasal, `saṅkaraḥ`."""
        self.assertEqual(HeritageSpelling.keys("saṃkaras"), ("saṃkaraḥ", "saṅkaraḥ"))
        self.assertEqual(HeritageSpelling.keys("saṅkaraḥ"), ("saṅkaraḥ",))
        self.assertEqual(HeritageSpelling.keys("gacchan"), ("gacchan",))
        self.assertEqual(HeritageSpelling.keys("saṃyogaḥ"), ("saṃyogaḥ",))

    def test_a_final_anusvara_is_looked_up_as_m(self):
        self.assertEqual(HeritageSpelling.keys("anāśayaṃ"), ("anāśayam",))

    def test_a_reading_is_hashable_and_frozen(self):
        reading = HeritageReading(line=1, form="gatvA", stem="gam", homonym=0, kind="vu",
                                  conjugation="prim", invariable="abs")
        self.assertEqual(reading, HeritageReading(line=1, form="gatvA", stem="gam", homonym=0,
                                                  kind="vu", conjugation="prim", invariable="abs"))
        with self.assertRaises(Exception):
            reading.form = "x"


if __name__ == "__main__":
    unittest.main()
