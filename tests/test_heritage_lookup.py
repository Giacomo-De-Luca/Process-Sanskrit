"""`HeritageLookup` read where the current forms tables miss a word.

`_direct_roots` (`functions/rootAnyWord.py`) reads the Heritage tables only
when `SQLite_find_name` and `SQLite_find_verb` both return nothing for the word
and for every spelling a later retry of theirs would try.  These tests need a
database built by `tools/build_heritage_morphology.py`; they skip, saying so,
when the configured database has no current Heritage tables (the packaged one
has none until the owner installs the build).  The last class needs no
database.  See documentation/heritage-morphology.md.
"""

import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from process_sanskrit import process
from process_sanskrit.functions.SQLiteFind import SQLite_find_verb
from process_sanskrit.functions.heritageLookup import HeritageLookup, HeritageParadigm
from process_sanskrit.functions.rootAnyWord import _direct_roots, every_verb_root, root_any_word
from process_sanskrit.functions.lemmaAnalysis import LemmaBuilder, LemmaLexicon, LemmaPart
from process_sanskrit.utils.databaseSetup import session_scope
from process_sanskrit.utils.heritageBuilder import HeritageBuildConfiguration, HeritageMorphologyBuilder
from process_sanskrit.utils.lexicalResources import SANSKRIT_PREFIXES
from process_sanskrit.utils.loadResources import type_map
from process_sanskrit.utils.paradigm import is_one_letter_root, is_verbal_entry
from tests.heritage_fixtures import NEEDS_TABLES, OVERRIDES, ToyLexicon, write_heritage_source

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


class _WithSession(unittest.TestCase):
    def setUp(self):
        context = session_scope()
        self.session = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.lookup = HeritageLookup(self.session)

    def roots(self, word, **options):
        return root_any_word(word, session=self.session, _memo={}, **options) or []

    def lemmas(self, word, **options):
        return [entry[0] for entry in self.roots(word, **options)]


@NEEDS_TABLES
class WhenHeritageIsReadTests(_WithSession):
    def test_a_hit_never_reads_heritage(self):
        with HeritageLookup.tracing() as trace:
            entries = self.roots("gacchati")
        self.assertFalse(trace)
        self.assertEqual([entry[0] for entry in entries], [SQLite_find_verb("gacchati", session=self.session)[0][0]])

    def test_a_miss_does(self):
        with HeritageLookup.tracing() as trace, every_verb_root():
            entries = self.roots("gacchan")
        self.assertEqual([entry[0] for entry in entries], ["gacchat"])
        self.assertEqual(trace.as_list(), [{"word": "gacchan", "kinds": ["pa"], "hit": False}])

    def test_the_older_modes_read_verb_forms_and_indeclinables_only(self):
        """Nominal and participle readings cost them words they had right (`gacchantī` was `gam`)."""
        self.assertEqual(self.lemmas("gatvā"), ["gam"])
        self.assertEqual(self.lemmas("bhāvayet"), ["bhū"])
        self.assertEqual(self.lemmas("yogataḥ"), ["yogatas"])
        self.assertNotIn("gacchat", self.lemmas("gacchan"))
        self.assertNotIn("pathin", self.lemmas("panthāḥ"))
        with every_verb_root():
            self.assertEqual(self.lemmas("panthāḥ"), ["pathin"])

    def readings(self, word):
        """The readings of `word` without their surface, which is the word as asked."""
        return [entry[:4] for entry in self.lookup.readings(word)]

    def test_the_word_is_looked_up_in_pausa(self):
        self.assertEqual(self.readings("yogatas"), self.readings("yogataḥ"))
        self.assertEqual([entry[0] for entry in self.lookup.readings("yogatas")], ["yogatas"])

    def test_a_final_anusvara_finds_the_final_m(self):
        self.assertEqual(self.readings("anāśayaṃ"), self.readings("anāśayam"))

    def test_a_retry_the_current_tables_answer_is_not_pre_empted(self):
        """`japas` reaches `japaḥ` through a retry; `japat`, a Huet participle, must not answer first."""
        entries = self.roots("japas")
        self.assertEqual([entry[0] for entry in entries], ["japa"])
        self.assertEqual(entries[0][1], type_map["m_a"])

    def test_both_nasal_spellings_keep_the_current_reading(self):
        self.assertEqual(self.lemmas("saṅkaraḥ"), ["saṃkara"])
        self.assertIn("saṃkara", process("smṛtisaṃkaraś", mode="roots", cached=False))

    def test_the_heritage_argument_keeps_it_out_and_shares_the_memo(self):
        memo = {}
        without = root_any_word("gacchan", session=self.session, _memo=memo, heritage=False) or []
        self.assertNotIn("gacchat", [entry[0] for entry in without])
        with every_verb_root():
            found = root_any_word("gacchan", session=self.session, _memo=memo)
        self.assertEqual([entry[0] for entry in found], ["gacchat"])


@NEEDS_TABLES
class EntryShapeTests(_WithSession):
    def test_finite_verb_tags_follow_the_stored_person_order(self):
        (entry,) = self.lookup.readings("bhāvayet")
        self.assertEqual((entry[0], entry[2]), ("bhū", [("Third", "Sg")]))
        self.assertEqual(len(entry[3]), 9)
        self.assertEqual(entry[1], type_map["opt-ca"])

    def test_a_first_person_imperfect(self):
        (entry,) = self.lookup.readings("anāśayam")
        self.assertEqual((entry[0], entry[2]), ("naś", [("First", "Sg")]))

    def test_a_participle_is_nominal_with_its_table(self):
        (entry,) = self.lookup.readings("gacchan")
        self.assertEqual((entry[0], entry[2], len(entry[3])), ("gacchat", [("Nom", "Sg")], 24))
        self.assertIn("gacchan", entry[3][0].split("/"))
        self.assertFalse(is_verbal_entry(entry))

    def test_an_absolutive_is_verbal(self):
        (entry,) = self.lookup.readings("gatvā")
        self.assertEqual(entry[:4], ["gam", type_map["ind_abs"], None, ["gatvā"]])
        self.assertTrue(is_verbal_entry(entry))
        self.assertTrue(is_verbal_entry(entry + ["gatvā", {"mw": {}}]))

    def test_an_adverb_in_tas_is_its_own_lemma(self):
        (entry,) = self.lookup.readings("yogataḥ")
        self.assertEqual(entry[:4], ["yogatas", type_map["ind_tasil"], None, ["yogatas"]])

    def test_the_surface_is_the_word_as_asked(self):
        self.assertEqual(self.lookup.readings("anāśayaṃ")[0][4], "anāśayaṃ")

    def test_every_code_the_tables_need_is_in_the_type_map(self):
        missing = {
            HeritageParadigm.type_code(paradigm)
            for (paradigm,) in self.session.execute(text("SELECT DISTINCT paradigm FROM heritage_forms"))
            if HeritageParadigm.returned("", paradigm, "")
        } - set(type_map)
        self.assertEqual(missing, set())


@NEEDS_TABLES
class WithheldReadingTests(_WithSession):
    def test_a_vocative_only_reading_is_never_returned(self):
        """`niṣyanda` is a vocative and a compound-initial form only."""
        self.assertEqual(self.lookup.readings("niṣyanda"), [])
        with HeritageLookup.tracing() as trace, every_verb_root():
            self.roots("niṣyanda")
        self.assertFalse(trace)

    def test_the_ate_dative_of_a_present_participle_is_never_returned(self):
        for word in ("śocate", "nandate", "stanate"):
            with self.subTest(word=word):
                self.assertEqual(self.lookup.readings(word), [])

    def test_an_absolutive_in_am_is_never_returned(self):
        """Huet's 56 absolutives in `-am` are mostly accusatives too; `trāyam` took `atrāyaṃ` apart."""
        self.assertEqual(self.lookup.readings("trāyam"), [])
        self.assertEqual(self.lookup.readings("gatvā")[0][0], "gam")

    def test_compound_initial_forms_are_read_by_their_own_method(self):
        self.assertEqual(self.lookup.compound_initial_stems("rāja"), ["rājan"])
        self.assertIn("mahat", self.lookup.compound_initial_stems("mahā"))
        self.assertNotIn("rājan", [entry[0] for entry in self.lookup.readings("rāja")])


@NEEDS_TABLES
class VerbRootPolicyTests(_WithSession):
    """`vāpayati` is a causative of `vap` and of `vā`, and the current tables lack it."""

    def test_the_first_root_cut_outside_every_verb_root(self):
        self.assertEqual(len([entry for entry in self.roots("vāpayati") if is_verbal_entry(entry)]), 1)

    def test_every_root_inside_it(self):
        """It is also the locative of the participle `vāpayat`, which comes first."""
        with every_verb_root():
            entries = self.roots("vāpayati")
        self.assertEqual(entries[0][0], "vāpayat")
        self.assertEqual(sorted(entry[0] for entry in entries if is_verbal_entry(entry)), ["vap", "vā"])

    def test_one_entry_per_reading(self):
        """Two homonym stems `vāpayat` give the same reading once."""
        keys = [(entry[0], entry[1], repr(entry[2])) for entry in self.lookup.readings("vāpayati")]
        self.assertEqual(len(keys), len(set(keys)))

    def test_one_memo_serves_both_settings(self):
        """A memo filled under one setting answers the other as a fresh one would."""
        for word in ("vāpayati", "bhuvaḥ"):
            with self.subTest(word=word):
                filled_outside, filled_inside = {}, {}
                _direct_roots(word, self.session, filled_outside)
                with every_verb_root():
                    _direct_roots(word, self.session, filled_inside)
                    inside = repr(_direct_roots(word, self.session, filled_inside))
                    self.assertEqual(repr(_direct_roots(word, self.session, filled_outside)), inside)
                outside = repr(_direct_roots(word, self.session, filled_outside))
                self.assertEqual(repr(_direct_roots(word, self.session, filled_inside)), outside)
                self.assertNotEqual(inside, outside)

    def test_the_hit_classes_are_read_inside_every_verb_root_only(self):
        self.assertEqual(self.lemmas("bhuvaḥ"), ["bhuva"])
        with every_verb_root():
            self.assertEqual(self.lemmas("bhuvaḥ"), ["bhuva", "bhū"])
            self.assertIn("tatas", self.lemmas("tataḥ"))

    def test_a_one_letter_root_absolutive_is_a_verb(self):
        entry = ["i", type_map["ind_abs"], None, ["itvā"], "itvā"]
        self.assertTrue(is_one_letter_root(entry))


@NEEDS_TABLES
class QueryPlanTests(_WithSession):
    def plan(self, query):
        values = {"first": "gataḥ", "second": "gataḥ", "form": "yogataḥ"}
        rows = self.session.execute(text("EXPLAIN QUERY PLAN " + query.text), values)
        return " ".join(row[-1] for row in rows)

    def test_the_lookups_search_the_primary_key(self):
        for name in ("_READINGS", "_HIT_READINGS", "_COMPOUND_INITIAL", "_TASIL_BASES"):
            with self.subTest(query=name):
                plan = self.plan(getattr(HeritageLookup, name))
                self.assertIn("USING PRIMARY KEY", plan)
                self.assertNotIn("SCAN", plan)

    def test_no_hit_row_is_a_preverb(self):
        """The builder leaves `api` out of the hit classes; no preverb is a hit row."""
        forms = {row[0] for row in self.session.execute(text("SELECT form FROM heritage_hit_readings"))}
        self.assertFalse(forms & set(SANSKRIT_PREFIXES))


class ToyTablesLookupTests(unittest.TestCase):
    """The lookup on toy Heritage tables built in a temporary directory: needs no real database.

    These are the behaviours the tests above pin on the real build, so that a
    run without it still checks them (`tests/heritage_fixtures.py`).
    """

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        lexicon = ToyLexicon.create(root / "lexicon.sqlite")
        source, sha256 = write_heritage_source(root)
        (root / "overrides.tsv").write_text(OVERRIDES, encoding="utf-8")
        (root / "exclusions.tsv").write_text("lemma\tnote\n", encoding="utf-8")
        database = root / "built.sqlite"
        HeritageMorphologyBuilder(HeritageBuildConfiguration({
            "source": {"path": str(source), "sha256": sha256, "url": "u", "dictionary_version": "toy",
                       "licence": "LGPLLR", "copyright": "c"},
            "source_database": str(lexicon), "database": str(database),
            "lemma_overrides": str(root / "overrides.tsv"), "link_exclusions": str(root / "exclusions.tsv"),
            "reports": str(root / "reports"),
        }, root=root)).build()
        cls.engine = create_engine(f"sqlite:///{database}")

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()
        cls.directory.cleanup()

    def setUp(self):
        self.session = Session(self.engine)
        self.addCleanup(self.session.close)

    def lemmas(self, word, **options):
        return [entry[0] for entry in root_any_word(word, session=self.session, _memo={}, **options) or []]

    def test_a_miss_reads_heritage_in_lemma_mode_and_a_verb_form_everywhere(self):
        with every_verb_root():
            self.assertEqual(self.lemmas("gacchan"), ["gacchat"])
        self.assertEqual(self.lemmas("gacchan"), [])
        self.assertEqual(self.lemmas("gatvā"), ["gam"])

    def test_the_retries_try_the_current_tables_first(self):
        """`japas` -> `japaś` -> `japak` -> `japat` is a Huet participle; the retry `japaḥ` is the table's."""
        with every_verb_root(), HeritageLookup.tracing() as trace:
            entries = root_any_word("japas", session=self.session, _memo={})
        self.assertEqual([(entry[0], entry[1]) for entry in entries], [("japa", type_map["m_a"])])
        self.assertFalse([answer for answer in trace.as_list() if not answer["hit"]])

    def test_the_anusvara_spelling_of_the_tables_comes_before_huet(self):
        """Huet writes `ahaṅkāraḥ`; the tables have `ahaṃkāraḥ`, which the cascade's retry reaches.

        The cascade says so with `anusvara_retry` on its whole-word call: that
        retry is the only step that reads an anusvāra spelling.
        """
        with every_verb_root(), HeritageLookup.tracing() as trace:
            self.assertEqual(self.lemmas("ahaṅkāraḥ", anusvara_retry=True), [])
            self.assertEqual(self.lemmas("ahaṅkāras", anusvara_retry=True), [])
        self.assertFalse(trace)
        self.assertEqual(self.lemmas("ahaṃkāraḥ"), ["ahaṃkāra"])

    def test_a_split_token_reads_huet_since_no_step_tries_the_anusvara(self):
        """Without the cascade's retry nothing reads `ahaṃkāraḥ`: Huet answers, under the tables' name."""
        with every_verb_root():
            entries = root_any_word("ahaṅkāraḥ", session=self.session, _memo={})
        self.assertEqual([entry[0] for entry in entries], ["ahaṃkāra"])
        self.assertNotEqual(entries[0][1], type_map["m_a"])

    def test_the_held_reading_does_not_depend_on_who_asked_first(self):
        for first_flag in (False, True):
            with self.subTest(first_asked_with_the_retry=first_flag):
                memo = {}
                with every_verb_root():
                    root_any_word("ahaṅkāraḥ", session=self.session, _memo=memo, anusvara_retry=first_flag)
                    held = root_any_word("ahaṅkāraḥ", session=self.session, _memo=memo, anusvara_retry=True)
                    read = root_any_word("ahaṅkāraḥ", session=self.session, _memo=memo)
                self.assertIsNone(held)
                self.assertEqual([entry[0] for entry in read], ["ahaṃkāra"])

    def test_the_own_retries_still_hold_huet_back_for_a_split_token(self):
        """`saṅkaraḥ` and `japas` reach the tables through retries of `root_any_word` itself."""
        with every_verb_root():
            self.assertEqual(
                [(entry[0], entry[1]) for entry in root_any_word("saṅkaraḥ", session=self.session, _memo={})],
                [("saṃkara", type_map["m_a"])],
            )

    def test_one_memo_serves_both_settings(self):
        filled_outside, filled_inside = {}, {}
        _direct_roots("bhuvaḥ", self.session, filled_outside)
        with every_verb_root():
            _direct_roots("bhuvaḥ", self.session, filled_inside)
            inside = repr(_direct_roots("bhuvaḥ", self.session, filled_inside))
            self.assertEqual(repr(_direct_roots("bhuvaḥ", self.session, filled_outside)), inside)
        outside = repr(_direct_roots("bhuvaḥ", self.session, filled_outside))
        self.assertEqual(repr(_direct_roots("bhuvaḥ", self.session, filled_inside)), outside)
        self.assertNotEqual(inside, outside)

    def test_the_hit_classes_are_read_beside_a_hit_in_lemma_mode_only(self):
        self.assertEqual(self.lemmas("bhuvaḥ"), ["bhuva"])
        self.assertEqual(self.lemmas("tataḥ"), ["tata"])
        with every_verb_root():
            self.assertEqual(self.lemmas("bhuvaḥ"), ["bhuva", "bhū"])
            self.assertIn("tatas", self.lemmas("tataḥ"))
            self.assertEqual(self.lemmas("japaḥ"), ["japa"])

    def test_the_heritage_argument_keeps_the_hit_classes_out_too(self):
        """`heritage=False` (the scanner's cut choice) reads no Huet: no hit-class reading, none traced."""
        with every_verb_root(), HeritageLookup.tracing() as trace:
            self.assertEqual(self.lemmas("bhuvaḥ", heritage=False), ["bhuva"])
            self.assertNotIn("tatas", self.lemmas("tataḥ", heritage=False))
            self.assertNotIn("tatas", self.lemmas("tato", heritage=False))
        self.assertFalse(trace)

    def test_a_hit_a_retry_reaches_keeps_its_hit_classes(self):
        """`tato` -> `tataḥ`: the retries try the current tables first, which is not the caller keeping Huet out."""
        with every_verb_root():
            self.assertIn("tatas", self.lemmas("tato"))

    def test_vocative_only_and_ate_dative_readings_are_never_returned(self):
        lookup = HeritageLookup(self.session)
        self.assertEqual(lookup.readings("niṣyanda"), [])
        self.assertEqual(lookup.readings("gacchate"), [])
        with every_verb_root():
            self.assertEqual(self.lemmas("niṣyanda"), [])

    def test_a_participle_gains_its_root_and_a_withheld_one_none(self):
        lexicon = LemmaLexicon(self.session)
        self.assertEqual(lexicon.roots_of("gata"), ("gam",))
        self.assertEqual(lexicon.roots_of("ita"), ())
        part = LemmaPart("gataḥ", ["gata"], nominal=("gata",))
        self.assertEqual(LemmaBuilder(lexicon).with_roots([part])[0].lemmas, ["gata", "gam"])

    def test_the_tas_members(self):
        self.assertEqual(HeritageLookup(self.session).suffix_members("yogatas"), ("yoga", "tas"))


class ImportFootprintTests(unittest.TestCase):
    def test_importing_the_package_loads_no_build_tooling(self):
        """`heritageBuilder` imports what only the importer needs (on Windows, `resource` is missing)."""
        completed = subprocess.run(
            [sys.executable, "-c",
             "import sys, process_sanskrit, process_sanskrit.functions.rootAnyWord, "
             "process_sanskrit.functions.lemmaAnalysis; "
             "print('process_sanskrit.utils.heritageBuilder' in sys.modules, 'resource' in sys.modules, "
             "'process_sanskrit.utils.heritageSource' in sys.modules)"],
            capture_output=True, text=True, cwd=REPOSITORY_ROOT,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.split()[0], "False")
        ## the XML reader neither: the runtime's spelling rules are `heritageTables`'
        self.assertEqual(completed.stdout.split()[2], "False")


class WithoutHeritageTablesTests(unittest.TestCase):
    """A database without the tables gives one warning and the answers it always gave."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = ToyLexicon.create(Path(directory.name) / "lexicon.sqlite")
        engine = create_engine(f"sqlite:///{path}")
        self.addCleanup(engine.dispose)
        self.session = Session(engine)
        self.addCleanup(self.session.close)

    def test_one_warning_and_todays_answer(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = root_any_word("gacchati", session=self.session, _memo={})
            missed = root_any_word("gacchan", session=self.session, _memo={})
            again = root_any_word("gacchati", session=self.session, _memo={})
        self.assertEqual([entry[0] for entry in first], ["gam"])
        self.assertEqual(first, again)
        self.assertNotIn("gacchat", [entry[0] for entry in missed or []])
        heritage_warnings = [warning for warning in caught if "Heritage" in str(warning.message)]
        self.assertEqual(len(heritage_warnings), 1)

    def test_the_warning_names_the_remedy(self):
        """The release asset carries the tables: the warning says how to get them."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            root_any_word("gacchan", session=self.session, _memo={})
        (message,) = [str(warning.message) for warning in caught if "Heritage" in str(warning.message)]
        self.assertTrue(message.startswith("The lexicon database has no Heritage morphology tables"), message)
        self.assertIn("update-ps-database", message)
        self.assertIn("process_sanskrit.update_database()", message)
        self.assertIn("tools/build_heritage_morphology.py", message)

    def test_the_reference_reset_forgets_the_tables(self):
        from process_sanskrit.utils.dictionary_references import _reset_reference_state

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            HeritageLookup(self.session).available
        self.assertGreaterEqual(len(HeritageLookup._states), 1)
        _reset_reference_state()
        self.assertEqual(len(HeritageLookup._states), 0)

    def test_every_method_answers_nothing(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lookup = HeritageLookup(self.session)
            self.assertFalse(lookup.available)
            self.assertEqual(lookup.readings("gacchan"), [])
            self.assertEqual(lookup.beside_hit("bhuvaḥ"), [])
            self.assertEqual(lookup.compound_initial_stems("rāja"), [])
            self.assertEqual(lookup.roots_of("gata"), ())
            self.assertEqual(lookup.suffix_members("yogatas"), ())


class ParadigmPolicyTests(unittest.TestCase):
    """`HeritageParadigm` on stored rows; needs no database."""

    def test_type_codes(self):
        for paradigm, code in {
            "n.m": "hn_m", "p.prim.ppr.para.1.m": "hp_ppr_para_m", "p.prim.ppp.n": "hp_ppp_n",
            "v.prim.prs.1.pr.para": "pre-1a", "v.ca.prs.op.para": "opt-ca", "v.prim.pas.pr": "pre-p",
            "v.ca.pas.ip": "ipv-cp", "v.prim.tp.aor.5.para": "aor-a", "v.prim.tp.prf.atma": "pft-m",
            "v.prim.tp.fut2.para": "pfu-a", "v.prim.tp.cnd.para": "con-a", "u.prim.abs": "ind_abs",
            "u.ca.inf": "ind_cinf", "i.tasil": "ind_tasil", "i.ind": "ind",
        }.items():
            with self.subTest(paradigm=paradigm):
                self.assertEqual(HeritageParadigm.type_code(paradigm), code)

    def test_what_is_never_returned(self):
        self.assertFalse(HeritageParadigm.returned("niṣyanda", "n.m", "21"))
        self.assertFalse(HeritageParadigm.returned("rāja", "c.iic", ""))
        self.assertFalse(HeritageParadigm.returned("kāram", "i.none", ""))
        self.assertFalse(HeritageParadigm.returned("śocate", "p.prim.ppr.para.1.m", "9"))
        self.assertTrue(HeritageParadigm.returned("gacchan", "p.prim.ppr.para.1.m", "0"))
        self.assertTrue(HeritageParadigm.returned("devāḥ", "n.m", "2,23"))
        self.assertTrue(HeritageParadigm.returned("gamiṣyate", "p.prim.pfut.para.m", "9"))
        self.assertFalse(HeritageParadigm.returned("trāyam", "u.prim.abs", ""))
        self.assertTrue(HeritageParadigm.returned("gatvā", "u.prim.abs", ""))
        self.assertTrue(HeritageParadigm.returned("gantum", "u.prim.inf", ""))

    def test_tags_come_from_the_cells(self):
        entry = HeritageParadigm.entry("bhuvaḥ", "n.f", "2,5,12,15", "bhū", ":".join(["x"] * 24), "bhuvaḥ")
        self.assertEqual(entry[2], [("Nom", "Pl"), ("Acc", "Pl"), ("Abl", "Sg"), ("Gen", "Sg")])

    def test_the_first_root_cut(self):
        noun = ["vāpa", type_map["m_a"], [("Nom", "Sg")], ["x"] * 24, "w"]
        first = ["vap", "verb", [("Third", "Sg")], ["x"] * 9, "w"]
        second = ["vā", "verb", [("Third", "Sg")], ["x"] * 9, "w"]
        self.assertEqual(HeritageLookup.first_root([noun, first, second]), [noun, first])


if __name__ == "__main__":
    unittest.main()
