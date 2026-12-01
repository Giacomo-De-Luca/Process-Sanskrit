"""`HeritageMorphologyBuilder` on a toy lexicon: the tables, the links, the hit classes.

The toy database and XML are in `tests/heritage_fixtures.py`; nothing here needs
the real database or the real XML.  See documentation/heritage-morphology.md.
"""

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from process_sanskrit.utils.heritageBuilder import (
    HeritageBuildConfiguration,
    HeritageMorphologyBuilder,
    OrderedConcat,
    ParticipleLinker,
)
from process_sanskrit.utils.heritageSource import HeritageChecksumError, HeritageInventoryError
from process_sanskrit.utils.heritageTables import HeritageSchema
from process_sanskrit.utils.lexicalResources import SANSKRIT_PREFIXES
from process_sanskrit.utils.wordListBuilder import WordListBuilder
from tests.heritage_fixtures import (
    HERITAGE_LINES,
    OVERRIDES,
    PREFIX_HIT_LINE,
    ToyLexicon,
    _participle,
    write_heritage_source,
)


class _ToyBuild(unittest.TestCase):
    """Build the toy XML into a copy of the toy lexicon, once per class."""

    LINES = HERITAGE_LINES

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.lexicon = ToyLexicon.create(root / "lexicon.sqlite")
        cls.source, cls.sha256 = write_heritage_source(root, cls.LINES)
        (root / "overrides.tsv").write_text(OVERRIDES, encoding="utf-8")
        (root / "exclusions.tsv").write_text("lemma\tnote\n", encoding="utf-8")
        cls.configuration = cls.configure(root)
        cls.report = HeritageMorphologyBuilder(cls.configuration).build()
        cls.connection = sqlite3.connect(cls.configuration.database)

    @classmethod
    def configure(cls, root, **changes):
        settings = {
            "source": {"path": str(cls.source), "sha256": cls.sha256, "url": "https://example.org/SL_morph.xml.gz",
                       "dictionary_version": "toy", "licence": "LGPLLR", "copyright": "© Gérard Huet"},
            "source_database": str(cls.lexicon),
            "database": str(root / "built" / "SQliteDB.sqlite"),
            "lemma_overrides": str(root / "overrides.tsv"),
            "link_exclusions": str(root / "exclusions.tsv"),
            "reports": str(root / "reports"),
        }
        settings.update(changes)
        return HeritageBuildConfiguration(settings, root=root)

    @classmethod
    def tearDownClass(cls):
        cls.connection.close()
        cls.directory.cleanup()

    def stem(self, stem, kind):
        row = self.connection.execute(
            "SELECT stem_id, lemma, root_lemma, link_rule FROM heritage_stems WHERE stem = ? AND kind = ?",
            (stem, kind),
        ).fetchone()
        self.assertIsNotNone(row, (stem, kind))
        return row

    def forms(self, form):
        return self.connection.execute(
            "SELECT s.stem, s.kind, f.paradigm, f.cells FROM heritage_forms f JOIN heritage_stems s USING (stem_id) "
            "WHERE f.form = ? ORDER BY f.rank", (form,),
        ).fetchall()


class TableTests(_ToyBuild):
    def test_the_tables_exist(self):
        tables = {name for (name,) in self.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertLessEqual(
            {"heritage_metadata", "heritage_stems", "heritage_forms", "heritage_paradigms", "heritage_hit_readings"},
            tables,
        )

    def test_the_metadata_names_the_source(self):
        metadata = dict(self.connection.execute("SELECT key, value FROM heritage_metadata"))
        self.assertEqual(metadata["sha256"], self.sha256)
        self.assertEqual(metadata["licence"], "LGPLLR")
        self.assertEqual(metadata["importer_version"], str(HeritageSchema.IMPORTER_VERSION))
        for key in ("source_url", "dictionary_version", "copyright", "import_date"):
            self.assertTrue(metadata[key], key)

    def test_the_build_is_current(self):
        self.assertTrue(HeritageSchema.is_current(self.connection))
        self.assertEqual(HeritageSchema.status_of_connection(self.connection),
                         (HeritageSchema.CURRENT, str(HeritageSchema.IMPORTER_VERSION)))

    def test_no_table_is_mistaken_for_a_dictionary(self):
        source = sqlite3.connect(self.lexicon)
        self.addCleanup(source.close)
        self.assertEqual(
            WordListBuilder.discover_dictionaries(self.connection),
            WordListBuilder.discover_dictionaries(source),
        )

    def test_the_current_tables_are_untouched(self):
        source = sqlite3.connect(self.lexicon)
        self.addCleanup(source.close)
        for table in ("lgtab1", "lgtab2", "vlgtab1", "vlgtab2", "word_list"):
            with self.subTest(table=table):
                self.assertEqual(
                    sorted(self.connection.execute(f"SELECT * FROM {table}")),
                    sorted(source.execute(f"SELECT * FROM {table}")),
                )

    def test_forms_are_stored_in_pausa_spelling(self):
        self.assertTrue(self.forms("gataḥ"))
        self.assertFalse(self.forms("gatas"))

    def test_every_form_sits_in_the_cell_it_names(self):
        self.assertEqual(HeritageMorphologyBuilder.misplaced_forms(self.connection), [])

    def test_a_misplaced_form_is_found(self):
        copy = sqlite3.connect(":memory:")
        self.addCleanup(copy.close)
        self.connection.backup(copy)
        copy.execute("UPDATE heritage_paradigms SET data = replace(data, 'gataḥ', 'gatam') WHERE data LIKE 'gataḥ:%'")
        self.assertTrue(HeritageMorphologyBuilder.misplaced_forms(copy))

    def test_cells_name_every_cell_of_a_reading(self):
        self.assertIn(("gata", "participle", "p.prim.ppp.m", "3"), self.forms("gatam"))
        self.assertIn(("gata", "participle", "p.prim.ppp.n", "0"), self.forms("gatam"))
        ## Nom Pl, Acc Pl, Abl Sg, Gen Sg of a 24-cell table read across
        cells = {row[2]: row[3] for row in self.forms("bhuvaḥ")}
        self.assertEqual(cells["n.f"], "2,5,12,15")

    def test_a_duplicate_line_gives_one_row(self):
        self.assertEqual(len(self.forms("yogataḥ")), 1)

    def test_the_paradigm_holds_24_or_9_cells(self):
        for paradigm, data in self.connection.execute("SELECT paradigm, data FROM heritage_paradigms"):
            with self.subTest(paradigm=paradigm):
                self.assertEqual(len(data.split(":")), 9 if paradigm.startswith("v.") else 24)

    def test_the_spurious_masculine_of_an_X_ta_stem_is_dropped(self):
        self.assertEqual([row[:3] for row in self.forms("svabhāvataḥ")], [("svabhāva", "indeclinable", "i.tasil")])
        self.assertEqual(self.report["dropped_ta_rows"], 1)

    def test_a_hiatus_form_is_skipped_and_counted(self):
        self.assertFalse(self.connection.execute(
            "SELECT 1 FROM heritage_forms WHERE form LIKE '%\\_%' ESCAPE '\\'").fetchone())
        self.assertEqual(self.report["skipped_hiatus"], 1)

    def test_the_lookup_index_is_the_primary_key(self):
        plan = " ".join(row[-1] for row in self.connection.execute(
            "EXPLAIN QUERY PLAN SELECT stem_id, paradigm, cells FROM heritage_forms WHERE form = 'gataḥ'"))
        self.assertIn("PRIMARY KEY", plan)
        self.assertNotIn("SCAN", plan)


class LemmaNameTests(_ToyBuild):
    def test_the_class_nasal_becomes_the_spelling_of_the_tables(self):
        self.assertEqual(self.stem("saṅkara", "nominal")[1], "saṃkara")

    def test_a_class_nasal_the_current_tables_use_is_kept(self):
        self.assertEqual(self.stem("sañj", "root")[1], "sañj")

    def test_a_reviewed_override_renames_a_root(self):
        self.assertEqual(self.stem("ṛc", "root")[1], "arc")

    def test_the_class_nasal_outside_sam_becomes_the_spelling_of_the_tables(self):
        self.assertEqual(self.stem("ahaṅkāra", "nominal")[1], "ahaṃkāra")

    def test_homonyms_collapse_to_one_lemma(self):
        self.assertEqual(self.stem("kṛ", "root")[1], "kṛ")

    def test_the_candidates_are_reported(self):
        self.assertTrue((Path(self.configuration.reports) / "lemma-candidates.tsv").exists())


class RootOverrideTests(_ToyBuild):
    """An override of kind `root` names every reading filed under the root.

    Finite forms, absolutives and infinitives are one stem of kind `root`, so
    the override reaches them all, and the participle linker, which runs after
    it, links a participle to the new name (`tools/heritage_lemma_overrides.tsv`:
    one name per root for search, `dhyā` -> `dhyai`).
    """

    LINES = HERITAGE_LINES + [
        '<f form="arcitvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="fc#1"/></f>',
        '<f form="arcitum"><vu><cj><prim/></cj><iv><inf/></iv></vu><s stem="fc#1"/></f>',
        f'<f form="arcitas">{_participle("nom", "sg", "mas", "<ppp/>")}<s stem="arcita"/></f>',
    ]

    def lemmas_of(self, form):
        return {row[0] for row in self.connection.execute(
            "SELECT s.lemma FROM heritage_forms f JOIN heritage_stems s USING (stem_id) WHERE f.form = ?", (form,))}

    def test_the_finite_form_absolutive_and_infinitive_take_the_new_name(self):
        for form in ("arcati", "arcitvā", "arcitum"):
            with self.subTest(form=form):
                self.assertEqual(self.lemmas_of(form), {"arc"})

    def test_the_participle_is_linked_to_the_new_name(self):
        self.assertEqual(self.stem("arcita", "participle")[2:], ("arc", "ppp-tvā"))

    def test_the_overrides_are_counted(self):
        self.assertEqual(self.report["lemmas"]["overrides_unmatched"], [])


class ParticipleLinkTests(_ToyBuild):
    def test_past_participle_through_its_absolutive(self):
        _, lemma, root, rule = self.stem("gata", "participle")
        self.assertEqual((lemma, root, rule), ("gata", "gam", "ppp-tvā"))

    def test_ukta_reaches_vac(self):
        self.assertEqual(self.stem("ukta", "participle")[2], "vac")

    def test_present_participle_through_its_third_plural(self):
        _, _, root, rule = self.stem("kurvat", "participle")
        self.assertEqual((root, rule), ("kṛ", "ppr-nti"))

    def test_present_participle_through_its_third_singular(self):
        self.assertEqual(self.stem("gacchat", "participle")[2:], ("gam", "ppr-i"))

    def test_gerundive_in_tavya_through_its_infinitive(self):
        self.assertEqual(self.stem("gantavya", "participle")[2:], ("gam", "tavya-tum"))

    def test_no_rule_for_a_gerundive_in_aniya(self):
        self.assertEqual(self.stem("karaṇīya", "participle")[2:], (None, None))

    def test_a_participle_whose_nominative_is_a_lexical_indeclinable_gets_no_root(self):
        self.assertEqual(self.stem("tata", "participle")[2:], (None, "withheld:indeclinable"))

    def test_also_when_the_indeclinable_is_no_hit(self):
        """`itaḥ` is a dual of `i` in the verb table, so no hit row; `ita` still gets no root."""
        self.assertEqual(self.stem("ita", "participle")[2:], (None, "withheld:indeclinable"))
        self.assertNotIn("itaḥ", [form for form, _ in HitClassTests.hits(self, "indeclinable")])

    def test_unlinked_participles_are_reported_by_kind(self):
        report = json.loads((Path(self.configuration.reports) / "participle-links.json").read_text())
        self.assertIn("p.prim.pfutp.iya", report["unlinked_by_kind"])


class HitClassTests(_ToyBuild):
    def hits(self, hit_class):
        return sorted(self.connection.execute(
            "SELECT h.form, s.lemma FROM heritage_hit_readings h JOIN heritage_stems s USING (stem_id) WHERE h.class = ?",
            (hit_class,),
        ))

    def test_a_lexeme_the_tables_do_not_decline_is_read_beside_the_hit(self):
        """`bhuvaḥ` is `bhuva` in the tables; `bhuvi` is no hit and reaches Huet anyway.

        `japā` is a stem of the tables (declined under `japa`), `vitṛṣṇā` too,
        written `vi-tṛṣṇā`, and `apaśyat` a hit of the verb table only: none is
        a lexeme.  `pratyañc` is one under the reviewed override's name.
        """
        self.assertEqual(self.hits("lexeme"), [("bhuvaḥ", "bhū"), ("pratīcaḥ", "pratyañc")])

    def test_a_stem_the_nasal_rule_renamed_is_no_lexeme(self):
        """`kiñcana` is reported as `kiṃcana`, the headword; `kāñcana` (gold) must not gain it.

        Before the rename `kiñcana` failed the headword test; a spelling change
        must not let it in (lemma-repairs-handoff.md, R0).
        """
        self.assertEqual(self.stem("kiñcana", "nominal")[1], "kiṃcana")
        self.assertNotIn("kiṃcana", [lemma for _, lemma in self.hits("lexeme")])

    def test_no_hit_row_is_a_preverb(self):
        forms = [form for (form,) in self.connection.execute("SELECT form FROM heritage_hit_readings")]
        self.assertFalse(set(forms) & set(SANSKRIT_PREFIXES))

    def test_a_lexical_indeclinable_is_read_beside_a_nominal_hit(self):
        """`tataḥ` is `tata` in the tables and `tatas` in Huet; `yogataḥ` is no hit."""
        self.assertEqual(self.hits("indeclinable"), [("tataḥ", "tad")])

    def test_the_lists_are_written(self):
        for name in ("hit-lexemes.tsv", "hit-indeclinables.tsv"):
            with self.subTest(name=name):
                self.assertTrue((Path(self.configuration.reports) / name).exists())


class FailedBuildTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.lexicon = ToyLexicon.create(self.root / "lexicon.sqlite")
        self.database = self.root / "built" / "SQliteDB.sqlite"
        self.database.parent.mkdir()
        shutil.copy2(self.lexicon, self.database)
        self.before = self.database.read_bytes()
        (self.root / "overrides.tsv").write_text(OVERRIDES, encoding="utf-8")
        (self.root / "exclusions.tsv").write_text("lemma\tnote\n", encoding="utf-8")

    def configuration(self, lines=None, sha256=None):
        source, digest = write_heritage_source(self.root, lines)
        return HeritageBuildConfiguration({
            "source": {"path": str(source), "sha256": sha256 or digest, "url": "u", "dictionary_version": "v",
                       "licence": "LGPLLR", "copyright": "c"},
            "source_database": str(self.lexicon),
            "database": str(self.database),
            "lemma_overrides": str(self.root / "overrides.tsv"),
            "link_exclusions": str(self.root / "exclusions.tsv"),
            "reports": str(self.root / "reports"),
        }, root=self.root)

    def assert_untouched(self):
        self.assertEqual(self.database.read_bytes(), self.before)
        self.assertEqual(sorted(path.name for path in self.database.parent.iterdir()), [self.database.name])

    def test_a_checksum_mismatch_leaves_the_database_untouched(self):
        with self.assertRaises(HeritageChecksumError):
            HeritageMorphologyBuilder(self.configuration(sha256="0" * 64)).build()
        self.assert_untouched()

    def test_a_failure_during_the_build_leaves_the_database_untouched(self):
        with patch.object(ParticipleLinker, "link", side_effect=RuntimeError("simulated")):
            with self.assertRaises(RuntimeError):
                HeritageMorphologyBuilder(self.configuration()).build()
        self.assert_untouched()

    def test_a_preverb_the_hit_definition_reaches_is_left_out_and_reported(self):
        """A preverb the indeclinable class reaches is never a hit row; it is reported.

        In the real tables the preverb is `api` (a hit under `apya` and `ap`, and
        Huet's particle); here it is `ati`, a hit under the toy noun `at`.
        """
        report = HeritageMorphologyBuilder(self.configuration(HERITAGE_LINES + [PREFIX_HIT_LINE])).build()
        self.assertEqual(report["hits"]["excluded_preverbs"], ["ati"])
        connection = sqlite3.connect(self.database)
        self.addCleanup(connection.close)
        self.assertIsNone(connection.execute("SELECT 1 FROM heritage_hit_readings WHERE form = 'ati'").fetchone())

    def test_an_unknown_element_fails_the_build(self):
        line = '<f form="gatvA"><vu><cj><prim/></cj><iv><pef/></iv></vu><s stem="gam"/></f>'
        with self.assertRaises(HeritageInventoryError):
            HeritageMorphologyBuilder(self.configuration(HERITAGE_LINES + [line])).build()
        self.assert_untouched()


class OrderedConcatTests(unittest.TestCase):
    """`heritage_ordered_concat(value, key, separator)` is `group_concat(value, separator ORDER BY key)`.

    An `ORDER BY` inside an aggregate needs SQLite 3.44; the build must run on
    older ones too, with the same tables.
    """

    ROWS = [("a", "z", 3), ("a", "x", 1), ("a", None, 0), ("a", "y", 2), ("b", None, 5), ("c", 7, 2), ("c", 12, 1)]

    def connection(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        OrderedConcat.register(connection)
        connection.execute("CREATE TABLE t (g TEXT, value, key INTEGER)")
        connection.executemany("INSERT INTO t VALUES (?, ?, ?)", self.ROWS)
        return connection

    def test_the_values_are_joined_in_key_order(self):
        rows = self.connection().execute(
            "SELECT g, heritage_ordered_concat(value, key, ',') FROM t GROUP BY g ORDER BY g").fetchall()
        self.assertEqual(rows, [("a", "x,y,z"), ("b", None), ("c", "12,7")])

    @unittest.skipUnless(sqlite3.sqlite_version_info >= (3, 44, 0), "group_concat ... ORDER BY needs SQLite 3.44")
    def test_it_equals_the_ordered_group_concat(self):
        connection = self.connection()
        ours = connection.execute(
            "SELECT g, heritage_ordered_concat(value, key, '/') FROM t GROUP BY g ORDER BY g").fetchall()
        theirs = connection.execute(
            "SELECT g, group_concat(value, '/' ORDER BY key) FROM t GROUP BY g ORDER BY g").fetchall()
        self.assertEqual(ours, theirs)

    def test_the_builder_orders_no_aggregate_in_sql(self):
        import inspect
        import re

        from process_sanskrit.utils import heritageBuilder

        ## SQL, with a quoted separator: `group_concat(cell, ',' ORDER BY cell)`
        source = inspect.getsource(heritageBuilder)
        self.assertIsNone(re.search(r"group_concat\([^)]*'[^']*'\s+ORDER BY", source))


class CurrencyTests(unittest.TestCase):
    def test_a_database_without_the_tables_is_absent(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        self.assertFalse(HeritageSchema.is_current(connection))
        self.assertEqual(HeritageSchema.status_of_connection(connection), (HeritageSchema.ABSENT, None))

    def test_an_older_importer_version_is_stale(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.execute("CREATE TABLE heritage_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO heritage_metadata VALUES ('importer_version', '0')")
        for table in HeritageSchema.TABLES:
            if table != "heritage_metadata":
                connection.execute(f"CREATE TABLE {table} (x)")
        self.assertFalse(HeritageSchema.is_current(connection))
        self.assertEqual(HeritageSchema.status_of_connection(connection), (HeritageSchema.STALE, "0"))

    def test_some_of_the_tables_are_stale(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.execute("CREATE TABLE heritage_forms (x)")
        self.assertEqual(HeritageSchema.status_of_connection(connection)[0], HeritageSchema.STALE)


if __name__ == "__main__":
    unittest.main()
