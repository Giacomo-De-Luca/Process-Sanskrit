"""Import Huet's morphology XML into `heritage_*` tables of a copy of the lexicon.

The tables are *derived* from `SL_morph.xml.gz` and the current tables of the
same database: they are rebuilt from scratch, never patched.  The build runs on
a staged sibling of the target database and is published with one atomic
rename (`utils/atomicFiles.py`), so a failed build leaves the target untouched.
Everything large is aggregated in SQL on the staged copy; Python holds one
batch of rows at a time.

* `HeritageBuildConfiguration`  the JSON settings, with paths resolved;
* `HeritageMorphologyBuilder`   the build, `misplaced_forms`;
* `LemmaReconciler`             the name each Huet stem is reported under;
* `ParticipleLinker`            the root of a participle stem, where a rule finds it;
* `HitReadings`                 the two classes lemma mode reads beside a hit.

The schema, its importer version and the check of an installed database are
`HeritageSchema`, and the reading policy `HeritageParadigm`, both in
`utils/heritageTables.py`, which the runtime reads without loading this module.

See documentation/heritage-morphology.md for the tables, the rules and the
measurements, and tools/build_heritage_morphology.py for the runner.
"""

from __future__ import annotations

import csv
import datetime
import json
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

from process_sanskrit.functions.SQLiteFind import paradigm_headword
from process_sanskrit.utils.atomicFiles import atomic_replacement
from process_sanskrit.utils.heritageSource import HeritageReading, HeritageSource
from process_sanskrit.utils.heritageTables import HeritageParadigm, HeritageSchema, HeritageSpelling
from process_sanskrit.utils.lexicalResources import SANSKRIT_PREFIXES


class HeritageBuildError(RuntimeError):
    """The import produced tables that break one of its own rules."""


class OrderedConcat:
    """`heritage_ordered_concat(value, key, separator)`: `group_concat(value, separator ORDER BY key)`.

    SQLite reads an `ORDER BY` inside an aggregate only from 3.44 (2023), and
    without one the order of `group_concat` is not defined.  This aggregate
    sorts in Python, so the build gives the same tables on any SQLite.  NULL
    values are skipped, and no value gives NULL, as `group_concat` does; the
    keys of one group are distinct where the builder uses it (a cell, a line).
    """

    NAME = "heritage_ordered_concat"

    def __init__(self):
        self.items: List[Tuple[object, str]] = []
        self.separator = ","

    def step(self, value, key, separator) -> None:
        self.separator = separator
        if value is not None:
            self.items.append((key, str(value)))

    def finalize(self) -> Optional[str]:
        if not self.items:
            return None
        return self.separator.join(value for _, value in sorted(self.items, key=lambda item: item[0]))

    @classmethod
    def register(cls, connection: sqlite3.Connection) -> None:
        connection.create_aggregate(cls.NAME, 3, cls)


class HeritageBuildConfiguration:
    """The settings of one build; relative paths are read from `root`."""

    def __init__(self, settings: dict, *, root: Union[str, Path]):
        root = Path(root)

        def path(value):
            candidate = Path(value).expanduser()
            return candidate if candidate.is_absolute() else root / candidate

        source = settings["source"]
        self.source_path = path(source["path"])
        self.sha256 = source["sha256"]
        self.source_url = source["url"]
        self.dictionary_version = source["dictionary_version"]
        self.licence = source["licence"]
        self.copyright = source["copyright"]
        self.source_database = path(settings["source_database"])
        self.database = path(settings["database"])
        self.lemma_overrides = path(settings["lemma_overrides"])
        self.link_exclusions = path(settings["link_exclusions"])
        self.reports = path(settings["reports"])

    @classmethod
    def load(cls, path: Union[str, Path], *, root: Union[str, Path]) -> "HeritageBuildConfiguration":
        with open(path, encoding="utf-8") as handle:
            settings = json.load(handle)
        if settings.get("schema_version") != 1:
            raise ValueError(f"{path}: unsupported schema_version")
        return cls(settings, root=root)

    @staticmethod
    def reviewed_rows(path: Path) -> List[Dict[str, str]]:
        """The rows of a reviewed TSV file with a header line; blank and `#` lines skipped."""
        with open(path, encoding="utf-8", newline="") as handle:
            lines = [line for line in handle if line.strip() and not line.startswith("#")]
        return list(csv.DictReader(lines, delimiter="\t"))


class LemmaReconciler:
    """Report each Huet stem under the name the current tables and Monier-Williams use.

    The nasal is a rule: Huet writes the class nasal before a stop of its class
    (`saṅkara`, `ahaṅkāra`, `kiṅkara`), where the current tables and
    Monier-Williams often write the anusvāra (`saṃkara`, `ahaṃkāra`).  The
    current tables decide first: Huet's spelling stays when it is theirs
    (`sañj`); otherwise an anusvāra spelling (`HeritageSpelling.anusvara_spellings`,
    fewest changes first) that is a lemma of the current tables, or else a
    Monier-Williams or Apte headword while Huet's spelling is none, is the
    lemma.  A different name (`ṛc` for `arc`) is renamed only by the reviewed
    override file; the candidates, computed by overlap with the forms of the
    current tables, are written to a report.
    """

    def __init__(self, connection: sqlite3.Connection, overrides: Path):
        self.connection = connection
        self.overrides = overrides

    @staticmethod
    def current_class(kind: str) -> str:
        """The kind of current lemma a Huet stem is compared with: a root, or a nominal stem."""
        return "root" if kind == "root" else "nominal"

    def reconcile(self) -> dict:
        report = {"nasal_renamed": self._nasal(), **self._apply_overrides()}
        return report

    def _current(self, lemma: str, kind: str) -> bool:
        return self.connection.execute(
            "SELECT 1 FROM heritage_current_lemmas WHERE lemma = ? AND kind = ?", (lemma, self.current_class(kind))
        ).fetchone() is not None

    def _headword(self, lemma: str) -> bool:
        return self.connection.execute(
            "SELECT 1 FROM heritage_sanskrit_headwords WHERE headword = ?", (lemma,)
        ).fetchone() is not None

    def _anusvara_lemma(self, stem: str, kind: str) -> Optional[str]:
        """The anusvāra spelling `stem` is reported under, or None to keep Huet's.

        The current tables decide first, then the dictionaries; Huet's own
        spelling wins when either has it.  `sañj` (to hang) is a root of the verb
        table as Huet spells it, and stays; `saṅkara` is in neither, while
        `saṃkara` is.
        """
        spellings = HeritageSpelling.anusvara_spellings(stem)
        if not spellings or self._current(stem, kind):
            return None
        for spelling in spellings:
            if self._current(spelling, kind):
                return spelling
        if self._headword(stem):
            return None
        return next((spelling for spelling in spellings if self._headword(spelling)), None)

    def _nasal(self) -> Dict[str, int]:
        renamed, by_start = [], Counter()
        for stem_id, stem, kind in self.connection.execute(
            "SELECT stem_id, stem, kind FROM heritage_stems WHERE lemma = stem"
        ).fetchall():
            spelling = self._anusvara_lemma(stem, kind)
            if spelling is not None:
                renamed.append((spelling, stem_id))
                by_start["saṃ-" if spelling.startswith("saṃ") else "elsewhere"] += 1
        self.connection.executemany("UPDATE heritage_stems SET lemma = ? WHERE stem_id = ?", renamed)
        return dict(by_start)

    def _apply_overrides(self) -> dict:
        applied, unmatched = 0, []
        for row in HeritageBuildConfiguration.reviewed_rows(self.overrides):
            query = "UPDATE heritage_stems SET lemma = ? WHERE stem = ? AND kind = ?"
            arguments = [row["lemma"], row["huet_stem"], row["kind"]]
            if row["homonym"] not in ("", "*"):
                query += " AND homonym = ?"
                arguments.append(int(row["homonym"]))
            changed = self.connection.execute(query, arguments).rowcount
            applied += changed
            if not changed:
                unmatched.append(row["huet_stem"])
        return {"overrides_applied": applied, "overrides_unmatched": unmatched}

    def candidates(self) -> List[Tuple]:
        """Huet stems under a name the current tables lack, with the current lemma their forms share.

        Participles and indeclinables are left out: their names are derived, not
        lexical.  One row per (stem, current lemma), the largest overlap first.
        """
        self.connection.executescript(
            """
            DROP TABLE IF EXISTS temp.heritage_unknown;
            CREATE TEMP TABLE heritage_unknown AS
              SELECT s.stem_id, s.stem, s.homonym, s.kind, s.lemma FROM heritage_stems s
              WHERE s.kind IN ('nominal', 'root')
                AND NOT EXISTS (SELECT 1 FROM heritage_current_lemmas c
                                WHERE c.lemma = s.lemma AND c.kind = (CASE s.kind WHEN 'root' THEN 'root' ELSE 'nominal' END));
            DROP TABLE IF EXISTS temp.heritage_unknown_forms;
            CREATE TEMP TABLE heritage_unknown_forms AS
              SELECT DISTINCT f.form, u.stem_id, u.kind FROM heritage_forms f JOIN heritage_unknown u USING (stem_id)
              WHERE f.paradigm NOT GLOB 'c.*';
            """
        )
        rows = self.connection.execute(
            """
            WITH current AS (
              SELECT uf.stem_id, uf.form, heritage_headword(t2.stem, t1.refs) AS lemma
              FROM heritage_unknown_forms uf
              JOIN lgtab2 t2 ON t2.key = uf.form
              JOIN lgtab1 t1 ON t1.stem = t2.stem AND t1.model = t2.model
              WHERE uf.kind = 'nominal'
              UNION
              SELECT uf.stem_id, uf.form, heritage_headword(t2.stem, t1.refs) AS lemma
              FROM heritage_unknown_forms uf
              JOIN vlgtab2 t2 ON t2.key = uf.form
              JOIN vlgtab1 t1 ON t1.stem = t2.stem AND t1.model = t2.model
              WHERE uf.kind = 'root'
            ),
            sizes AS (SELECT stem_id, COUNT(*) AS forms FROM heritage_unknown_forms GROUP BY stem_id)
            SELECT u.stem, u.homonym, u.kind, u.lemma, c.lemma, COUNT(DISTINCT c.form) AS shared, z.forms
            FROM current c JOIN heritage_unknown u USING (stem_id) JOIN sizes z USING (stem_id)
            GROUP BY u.stem_id, c.lemma
            HAVING shared >= 2
            ORDER BY shared DESC, u.stem
            """
        ).fetchall()
        return rows


class ParticipleLinker:
    """The root of a participle stem, found through a form Huet files under the root.

    Huet names no root for a participle.  Each rule builds a form of the same
    root from the stem and looks for it under a root, in the same conjugation:

    | Participle                         | Rule                                 |
    |------------------------------------|--------------------------------------|
    | present, future active (`-at`)     | stem + `i`, or stem - `t` + `nti`    |
    | present, future middle             | stem - `amāna`/`āna` + `ate` or `e`  |
    | present passive (`-yamāna`)        | stem - `amāna` + `ate`               |
    | past passive (`-ta`, `-dha` ...)   | stem - `a` + `vā`, an absolutive     |
    | past active (`-tavat`)             | stem - `avat` + `vā`, an absolutive  |
    | gerundive in `-tavya`              | stem - `avya` + `um`, an infinitive  |

    Gerundives in `-ya` and `-anīya`, perfect participles, participles in `-na`
    and the rest have no rule and keep no root: none is invented.
    """

    MIDDLE_SUFFIXES = ("amāna", "amāṇa", "āna", "āṇa")
    PASSIVE_SUFFIXES = ("amāna", "amāṇa")
    PAST_PASSIVE_ENDINGS = ("ta", "ṭa", "dha", "ḍha")
    WITHHELD = "withheld:indeclinable"
    EXCLUDED = "excluded"

    def __init__(self, connection: sqlite3.Connection, exclusions: Path):
        self.connection = connection
        self.exclusions = exclusions

    @classmethod
    def candidates(cls, stem: str, participle: str, voice: Optional[str]) -> Iterable[Tuple[str, str, str]]:
        """(rule, form, what the form must be: `v`, `abs` or `inf`) for one participle stem."""
        if participle in ("ppr", "pfut") and voice == "para" and stem.endswith("at"):
            yield "ppr-i", stem + "i", "v"
            yield "ppr-nti", stem[:-1] + "nti", "v"
        elif participle in ("ppr", "pfut") and voice == "atma":
            for suffix in cls.MIDDLE_SUFFIXES:
                if stem.endswith(suffix):
                    base = stem[: -len(suffix)]
                    yield "middle-ate", base + "ate", "v"
                    yield "middle-e", base + "e", "v"
                    break
        elif participle == "pprp":
            for suffix in cls.PASSIVE_SUFFIXES:
                if stem.endswith(suffix):
                    yield "pprp-ate", stem[: -len(suffix)] + "ate", "v"
                    break
        elif participle == "ppp" and stem.endswith(cls.PAST_PASSIVE_ENDINGS):
            yield "ppp-tvā", stem[:-1] + "vā", "abs"
        elif participle == "ppa" and stem.endswith("tavat"):
            yield "ppa-tvā", stem[:-4] + "vā", "abs"
        elif participle == "pfutp" and voice == "tav" and stem.endswith("tavya"):
            yield "tavya-tum", stem[:-4] + "um", "inf"

    @staticmethod
    def _kind(paradigm: str) -> Tuple[str, str, Optional[str]]:
        """(conjugation, participle, voice) of a participle paradigm `p.prim.ppr.para.1.m`."""
        return HeritageParadigm.participle_parts(paradigm)[:3]

    def _roots(self, form: str, conjugation: str, wanted: str) -> List[str]:
        pattern = f"v.{conjugation}.*" if wanted == "v" else f"u.{conjugation}.{wanted}"
        return [
            lemma
            for (lemma,) in self.connection.execute(
                "SELECT DISTINCT s.lemma FROM heritage_forms f JOIN heritage_stems s USING (stem_id) "
                "WHERE f.form = ? AND s.kind = 'root' AND f.paradigm GLOB ? ORDER BY s.lemma",
                (HeritageSpelling.pausa(form), pattern),
            )
        ]

    def link(self) -> dict:
        kinds: Dict[int, Tuple[str, List[Tuple[str, str, Optional[str]]]]] = {}
        for stem_id, stem, paradigm in self.connection.execute(
            "SELECT s.stem_id, s.stem, p.paradigm FROM heritage_stems s JOIN heritage_paradigms p USING (stem_id) "
            "WHERE s.kind = 'participle' ORDER BY s.stem_id, p.paradigm"
        ):
            entry = kinds.setdefault(stem_id, (stem, []))
            kind = self._kind(paradigm)
            if kind not in entry[1]:
                entry[1].append(kind)

        links, rules, linked, unlinked = [], Counter(), Counter(), defaultdict(list)
        several = []
        for stem_id, (stem, stem_kinds) in kinds.items():
            found = None
            for conjugation, participle, voice in stem_kinds:
                for rule, form, wanted in self.candidates(stem, participle, voice):
                    roots = self._roots(form, conjugation, wanted)
                    if roots:
                        found = (",".join(roots), rule)
                        break
                if found:
                    break
            label = ".".join(["p", stem_kinds[0][0], stem_kinds[0][1]] + ([stem_kinds[0][2]] if stem_kinds[0][2] else []))
            if found:
                links.append((found[0], found[1], stem_id))
                rules[found[1]] += 1
                linked[label] += 1
                if "," in found[0]:
                    several.append((stem, found[0]))
            else:
                unlinked[label].append(stem)
        self.connection.executemany("UPDATE heritage_stems SET root_lemma = ?, link_rule = ? WHERE stem_id = ?", links)

        excluded = [row["lemma"] for row in HeritageBuildConfiguration.reviewed_rows(self.exclusions)]
        self.connection.executemany(
            f"UPDATE heritage_stems SET root_lemma = NULL, link_rule = '{self.EXCLUDED}' "
            "WHERE kind = 'participle' AND lemma = ?",
            [(lemma,) for lemma in excluded],
        )
        return {
            "participle_stems": len(kinds),
            "linked": sum(rules.values()),
            "by_rule": dict(rules.most_common()),
            "linked_by_kind": dict(sorted(linked.items())),
            "unlinked_by_kind": {label: len(stems) for label, stems in sorted(unlinked.items())},
            "unlinked_examples": {label: stems[:15] for label, stems in sorted(unlinked.items())},
            "several_roots": several,
            "excluded": excluded,
        }

    def withhold(self, indeclinable_forms: Set[str]) -> List[str]:
        """No root for a participle whose masculine nominative is a lexical indeclinable.

        `tataḥ` is `tatas`, not `tan`; `itaḥ` is `itas`, not `i`.  The forms are
        every lexical indeclinable of Huet whose lemma is a headword
        (`HitReadings.lexical_indeclinable_forms`), whether or not the current
        tables make it a hit: `itaḥ` is also a verb dual, which keeps it out of
        the hit class but not out of this rule.
        """
        withheld = []
        for stem_id, lemma, data in self.connection.execute(
            "SELECT s.stem_id, s.lemma, p.data FROM heritage_stems s JOIN heritage_paradigms p USING (stem_id) "
            "WHERE s.kind = 'participle' AND s.root_lemma IS NOT NULL AND p.paradigm GLOB 'p.*.m'"
        ).fetchall():
            nominatives = data.split(":")[0].split("/")
            if indeclinable_forms.intersection(nominatives):
                withheld.append((stem_id, lemma))
        self.connection.executemany(
            f"UPDATE heritage_stems SET root_lemma = NULL, link_rule = '{self.WITHHELD}' WHERE stem_id = ?",
            [(stem_id,) for stem_id, _ in withheld],
        )
        return sorted({lemma for _, lemma in withheld})


class HitReadings:
    """The two classes lemma mode reads beside an existing reading.

    * `lexeme`: a nominal stem (no participle) that is a Monier-Williams or
      Apte headword, which the current tables do not decline at all -- no
      paradigm reports it as its lemma and no row has it as its stem, with
      or without the component hyphen (`vi-tṛṣṇā`) -- read
      for its forms that are nominal hits under another lemma (`bhuvaḥ` is
      `bhuva` and gains `bhū`).  The owner's choice of 2026-11-30: the
      stem rule leaves out the variant stems the tables decline under another
      headword (`japā`, `bhāvanā`), and the nominal rule the forms only the
      verb table has (`apaśyat`).  The headword test reads a stem the nasal
      rule renamed as Huet spells it: the rename changes the spelling a lemma
      is reported under, not what the class holds.  Read under the new name,
      `kiñcana` passed as `kiṃcana`, and gold (`kāñcana`) gained it; a
      reviewed override's name is read as it is (`pratyañc`);
    * `indeclinable`: a form that is a hit under a nominal lemma and that Huet
      has as a lexical indeclinable whose own lemma is a headword (`tataḥ` is
      `tata` and gains `tatas`).  A form the verb table also has stays the verb
      (`balataḥ`), and so does a form whose current readings already give it.
    """

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    def build(self) -> dict:
        self.connection.executescript(
            """
            DROP TABLE IF EXISTS temp.heritage_lexemes;
            CREATE TEMP TABLE heritage_lexemes AS
              SELECT s.stem_id, s.lemma FROM heritage_stems s
              WHERE s.kind = 'nominal'
                AND EXISTS (SELECT 1 FROM heritage_sanskrit_headwords h
                            WHERE h.headword = CASE WHEN heritage_nasal_rename(s.stem, s.lemma) THEN s.stem
                                                    ELSE s.lemma END)
                AND NOT EXISTS (SELECT 1 FROM heritage_current_lemmas c WHERE c.lemma = s.lemma AND c.kind = 'nominal')
                AND NOT EXISTS (SELECT 1 FROM heritage_current_stems c WHERE c.stem = s.lemma);
            DROP TABLE IF EXISTS temp.heritage_hit_candidates;
            CREATE TEMP TABLE heritage_hit_candidates (form TEXT NOT NULL, stem_id INTEGER NOT NULL, class TEXT NOT NULL,
                                                       PRIMARY KEY (form, stem_id)) WITHOUT ROWID;
            INSERT OR IGNORE INTO heritage_hit_candidates (form, stem_id, class)
              SELECT f.form, f.stem_id, 'lexeme' FROM heritage_forms f JOIN heritage_lexemes l USING (stem_id)
              WHERE f.paradigm GLOB 'n.*' AND NOT heritage_vocative_only(f.cells)
                AND EXISTS (SELECT 1 FROM lgtab2 WHERE key = f.form);
            INSERT OR IGNORE INTO heritage_hit_candidates (form, stem_id, class)
              SELECT f.form, f.stem_id, 'indeclinable' FROM heritage_forms f JOIN heritage_stems s USING (stem_id)
              WHERE f.paradigm IN ('i.ind', 'i.tasil', 'i.prep')
                AND EXISTS (SELECT 1 FROM heritage_sanskrit_headwords h
                            WHERE h.headword = heritage_reported(f.form, f.paradigm, s.lemma))
                AND EXISTS (SELECT 1 FROM lgtab2 WHERE key = f.form)
                AND NOT EXISTS (SELECT 1 FROM vlgtab2 WHERE key = f.form)
                AND NOT EXISTS (SELECT 1 FROM lgtab2 t2 JOIN lgtab1 t1 ON t1.stem = t2.stem AND t1.model = t2.model
                                WHERE t2.key = f.form
                                  AND heritage_headword(t2.stem, t1.refs) = heritage_reported(f.form, f.paradigm, s.lemma));
            """
        )
        ## A preverb is never a hit row.  The definition reaches `api` -- the forms
        ## table files it under `apya` and `ap`, Huet as the particle -- but
        ## `root_any_word` answers `api` before any table is read.  The preverbs
        ## the definition reaches are reported and left out (pinned by
        ## tests/test_heritage_builder.py and tests/test_heritage_lookup.py).
        marks = ",".join("?" * len(SANSKRIT_PREFIXES))
        excluded = sorted({
            form for (form,) in self.connection.execute(
                f"SELECT form FROM heritage_hit_candidates WHERE form IN ({marks})", list(SANSKRIT_PREFIXES))
        })
        self.connection.execute(
            f"INSERT INTO heritage_hit_readings SELECT form, stem_id, class FROM heritage_hit_candidates "
            f"WHERE form NOT IN ({marks})", list(SANSKRIT_PREFIXES),
        )
        counts = dict(self.connection.execute(
            "SELECT class, COUNT(*) FROM heritage_hit_readings GROUP BY class"
        ).fetchall())
        lexemes = self.connection.execute(
            "SELECT COUNT(DISTINCT s.lemma) FROM heritage_hit_readings h JOIN heritage_stems s USING (stem_id) "
            "WHERE h.class = 'lexeme'"
        ).fetchone()[0]
        return {"lexeme_forms": counts.get("lexeme", 0), "lexemes": lexemes,
                "indeclinable_forms": counts.get("indeclinable", 0), "excluded_preverbs": excluded}

    def listing(self, hit_class: str) -> List[Tuple[str, str, str, str]]:
        """(lemma, form, paradigm, the current lemmas of the form) for one class."""
        return self.connection.execute(
            """
            SELECT heritage_reported(h.form, f.paradigm, s.lemma), h.form, f.paradigm,
                   (SELECT group_concat(DISTINCT heritage_headword(t2.stem, t1.refs))
                    FROM lgtab2 t2 JOIN lgtab1 t1 ON t1.stem = t2.stem AND t1.model = t2.model WHERE t2.key = h.form)
            FROM heritage_hit_readings h JOIN heritage_stems s USING (stem_id)
            JOIN heritage_forms f ON f.form = h.form AND f.stem_id = h.stem_id
            WHERE h.class = ? AND f.paradigm NOT GLOB 'c.*'
            ORDER BY 1, 2
            """,
            (hit_class,),
        ).fetchall()

    def lexical_indeclinable_forms(self) -> Set[str]:
        """Every form Huet has as a lexical indeclinable whose own lemma is a headword."""
        return {form for (form,) in self.connection.execute(
            f"""
            SELECT DISTINCT f.form FROM heritage_forms f JOIN heritage_stems s USING (stem_id)
            WHERE f.paradigm IN ({",".join("?" * len(HeritageParadigm.LEXICAL_INDECLINABLES))})
              AND EXISTS (SELECT 1 FROM heritage_sanskrit_headwords h
                          WHERE h.headword = heritage_reported(f.form, f.paradigm, s.lemma))
            """, HeritageParadigm.LEXICAL_INDECLINABLES)}


class HeritageMorphologyBuilder:
    """Build the `heritage_*` tables into a staged copy of the lexicon and publish it."""

    STEM_KINDS = {"na": "nominal", "iic": "nominal", "iiv": "nominal", "pa": "participle",
                  "v": "root", "vu": "root", "uf": "indeclinable"}
    #: the lookup order of the kinds: nominal before verbal, finite before invariable
    KIND_ORDER = {"na": 0, "pa": 1, "v": 2, "vu": 3, "uf": 4, "iic": 5, "iiv": 6}
    LINE_SPAN = 2_000_000
    NOT_THE_FORM = 40_000_000
    BATCH = 20_000

    def __init__(self, configuration: HeritageBuildConfiguration):
        self.configuration = configuration

    @staticmethod
    def misplaced_forms(connection: sqlite3.Connection) -> List[Tuple[str, int, str, str]]:
        """Every (form, stem_id, paradigm, cell) whose paradigm does not hold the form in that cell."""
        misplaced = []
        for form, stem_id, paradigm, cells, data in connection.execute(
            "SELECT f.form, f.stem_id, f.paradigm, f.cells, p.data FROM heritage_forms f "
            "LEFT JOIN heritage_paradigms p ON p.stem_id = f.stem_id AND p.paradigm = f.paradigm WHERE f.cells != ''"
        ):
            table = data.split(":") if data is not None else []
            for cell in cells.split(","):
                index = int(cell)
                if index >= len(table) or form not in table[index].split("/"):
                    misplaced.append((form, stem_id, paradigm, cell))
        return misplaced

    ## --- the build -------------------------------------------------------------

    def build(self) -> dict:
        """Build into a staged copy, check it, publish it, then write the reports."""
        configuration = self.configuration
        started = time.perf_counter()
        source = HeritageSource(configuration.source_path, configuration.sha256)
        source.verify()
        configuration.database.parent.mkdir(parents=True, exist_ok=True)
        size_before = configuration.source_database.stat().st_size
        with atomic_replacement(configuration.database, suffix=".heritage") as staged:
            shutil.copy2(configuration.source_database, staged)
            connection = sqlite3.connect(staged)
            try:
                report, files = self._build(connection, source)
                connection.commit()
                integrity = connection.execute("PRAGMA quick_check").fetchone()
                if integrity != ("ok",):
                    raise HeritageBuildError(f"the staged database failed PRAGMA quick_check: {integrity}")
            finally:
                connection.close()
        report["database"] = str(configuration.database)
        report["database_bytes_before"] = size_before
        report["database_bytes_after"] = configuration.database.stat().st_size
        report["seconds"] = round(time.perf_counter() - started, 1)
        report["peak_memory_bytes"] = self._peak_memory()
        configuration.reports.mkdir(parents=True, exist_ok=True)
        files["import-report.json"] = json.dumps(report, ensure_ascii=False, indent=1) + "\n"
        for name, content in files.items():
            (configuration.reports / name).write_text(content, encoding="utf-8")
        return report

    @staticmethod
    def _peak_memory() -> Optional[int]:
        """Peak resident memory of this process in bytes; None where `resource` is missing (Windows)."""
        if sys.platform == "win32":
            return None
        import resource

        ## ru_maxrss is bytes on macOS and kibibytes on Linux
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return maxrss if sys.platform == "darwin" else maxrss * 1024

    def _build(self, connection: sqlite3.Connection, source: HeritageSource) -> Tuple[dict, Dict[str, str]]:
        phases = {}

        def phase(name, began):
            phases[name] = round(time.perf_counter() - began, 1)
            return time.perf_counter()

        self._functions(connection)
        connection.executescript(
            "PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA temp_store = FILE; PRAGMA cache_size = -65536;"
        )
        for table in HeritageSchema.TABLES:
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.executescript(HeritageSchema.DDL)

        began = time.perf_counter()
        dropped = self._import(connection, source)
        began = phase("import", began)
        self._aggregate(connection)
        began = phase("aggregate", began)
        self._reference_tables(connection)
        reconciler = LemmaReconciler(connection, self.configuration.lemma_overrides)
        names = reconciler.reconcile()
        candidates = reconciler.candidates()
        connection.execute(
            f"UPDATE heritage_forms SET rank = rank + {self.NOT_THE_FORM} WHERE NOT heritage_same(form, paradigm, "
            "(SELECT lemma FROM heritage_stems s WHERE s.stem_id = heritage_forms.stem_id))"
        )
        began = phase("lemmas", began)
        linker = ParticipleLinker(connection, self.configuration.link_exclusions)
        links = linker.link()
        hits = HitReadings(connection)
        hit_counts = hits.build()
        links["withheld"] = linker.withhold(hits.lexical_indeclinable_forms())
        began = phase("links_and_hits", began)
        misplaced = self.misplaced_forms(connection)
        if misplaced:
            raise HeritageBuildError(f"{len(misplaced)} forms are not in the cell they name, e.g. {misplaced[:5]}")
        phase("checks", began)

        counts = {
            "stems_by_kind": dict(connection.execute("SELECT kind, COUNT(*) FROM heritage_stems GROUP BY kind")),
            "forms_rows": connection.execute("SELECT COUNT(*) FROM heritage_forms").fetchone()[0],
            "distinct_forms": connection.execute("SELECT COUNT(DISTINCT form) FROM heritage_forms").fetchone()[0],
            "paradigms": connection.execute("SELECT COUNT(*) FROM heritage_paradigms").fetchone()[0],
        }
        report = {
            "source": str(source.path),
            "sha256": self.configuration.sha256,
            "importer_version": HeritageSchema.IMPORTER_VERSION,
            "lines": source.report.lines,
            "preverb_lines": source.report.preverbs,
            "readings": dict(source.report.readings),
            "skipped_hiatus": source.report.skipped_hiatus,
            "dropped_ta_rows": dropped,
            **counts,
            "lemmas": names,
            "lemma_candidates": len(candidates),
            "links": {key: value for key, value in links.items() if key != "unlinked_examples"},
            "hits": hit_counts,
            "phases_seconds": phases,
        }
        self._metadata(connection, report)
        files = {
            "lemma-candidates.tsv": self._tsv(
                ("huet_stem", "homonym", "kind", "lemma", "current_lemma", "shared_forms", "forms"), candidates
            ),
            "participle-links.json": json.dumps(links, ensure_ascii=False, indent=1) + "\n",
            "hit-lexemes.tsv": self._tsv(("lemma", "form", "paradigm", "current_lemmas"), hits.listing("lexeme")),
            "hit-indeclinables.tsv": self._tsv(
                ("lemma", "form", "paradigm", "current_lemmas"), hits.listing("indeclinable")
            ),
        }
        return report, files

    @staticmethod
    def _tsv(header, rows) -> str:
        lines = ["\t".join(header)]
        lines.extend("\t".join("" if value is None else str(value) for value in row) for row in rows)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _functions(connection: sqlite3.Connection) -> None:
        OrderedConcat.register(connection)
        connection.create_function("heritage_headword", 2, paradigm_headword, deterministic=True)
        connection.create_function("heritage_vocative_only", 1, HeritageParadigm.vocative_only, deterministic=True)
        connection.create_function("heritage_reported", 3, HeritageParadigm.reported_lemma, deterministic=True)
        connection.create_function(
            "heritage_nasal_rename", 2,
            lambda stem, lemma: lemma in HeritageSpelling.anusvara_spellings(stem),
            deterministic=True,
        )
        connection.create_function(
            "heritage_same", 3,
            lambda form, paradigm, lemma: HeritageSpelling.pausa(HeritageParadigm.reported_lemma(form, paradigm, lemma))
            == form,
            deterministic=True,
        )

    @staticmethod
    def _spurious_ta(reading: HeritageReading) -> bool:
        """The masculine nominative Huet gives an `X-tā` stem in `-tas` (`svabhāvatas`)."""
        return (
            reading.kind == "na" and reading.case == "nom" and reading.number == "sg" and reading.gender == "mas"
            and reading.stem.endswith("tA") and reading.form == reading.stem[:-1] + "as"
        )

    def _import(self, connection: sqlite3.Connection, source: HeritageSource) -> int:
        connection.execute(
            "CREATE TEMP TABLE heritage_import (line INTEGER NOT NULL, form TEXT NOT NULL, stem TEXT NOT NULL, "
            "homonym INTEGER NOT NULL, kind TEXT NOT NULL, paradigm TEXT NOT NULL, cell INTEGER, origin INTEGER NOT NULL)"
        )
        iast = lru_cache(maxsize=200_000)(HeritageSource.iast)
        insert = "INSERT INTO heritage_import VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        rows, dropped = [], 0
        for reading in source.readings():
            if self._spurious_ta(reading):
                dropped += 1
                continue
            origin = self.KIND_ORDER[reading.kind] * 2 + (reading.conjugation not in (None, "prim"))
            rows.append((
                reading.line, HeritageSpelling.pausa(HeritageSource.iast(reading.form)), iast(reading.stem),
                reading.homonym, self.STEM_KINDS[reading.kind], reading.paradigm, reading.cell, origin,
            ))
            if len(rows) >= self.BATCH:
                connection.executemany(insert, rows)
                rows.clear()
        connection.executemany(insert, rows)
        return dropped

    def _aggregate(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            f"""
            INSERT INTO heritage_stems (stem, homonym, kind, lemma)
              SELECT stem, homonym, kind, stem FROM heritage_import GROUP BY stem, homonym, kind ORDER BY stem, homonym, kind;
            CREATE TEMP TABLE heritage_cells AS
              SELECT i.form AS form, s.stem_id AS stem_id, i.paradigm AS paradigm, i.cell AS cell,
                     MIN(i.line) AS line, MIN(i.origin) AS origin
              FROM heritage_import i JOIN heritage_stems s ON s.stem = i.stem AND s.homonym = i.homonym AND s.kind = i.kind
              GROUP BY i.form, s.stem_id, i.paradigm, i.cell;
            DROP TABLE temp.heritage_import;
            INSERT INTO heritage_forms (form, stem_id, paradigm, cells, rank)
              SELECT form, stem_id, paradigm, coalesce({OrderedConcat.NAME}(cell, cell, ','), ''),
                     MIN(origin) * {self.LINE_SPAN} + MIN(line)
              FROM heritage_cells GROUP BY form, stem_id, paradigm;
            """
        )
        sizes = {"n": 24, "p": 24, "v": 9}
        rows = connection.execute(
            f"""
            SELECT stem_id, paradigm, cell, {OrderedConcat.NAME}(form, line, '/')
            FROM (SELECT stem_id, paradigm, cell, form, MIN(line) AS line FROM heritage_cells
                  WHERE cell IS NOT NULL GROUP BY stem_id, paradigm, cell, form)
            GROUP BY stem_id, paradigm, cell ORDER BY stem_id, paradigm, cell
            """
        )
        writer = connection.cursor()
        batch: List[Tuple[int, str, str]] = []
        key, table = None, None
        for stem_id, paradigm, cell, forms in rows:
            if (stem_id, paradigm) != key:
                if key is not None:
                    batch.append((key[0], key[1], ":".join(table)))
                key, table = (stem_id, paradigm), [""] * sizes[paradigm[0]]
            table[cell] = forms
            if len(batch) >= self.BATCH:
                writer.executemany("INSERT INTO heritage_paradigms VALUES (?, ?, ?)", batch)
                batch.clear()
        if key is not None:
            batch.append((key[0], key[1], ":".join(table)))
        writer.executemany("INSERT INTO heritage_paradigms VALUES (?, ?, ?)", batch)
        connection.execute("DROP TABLE temp.heritage_cells")

    @staticmethod
    def _reference_tables(connection: sqlite3.Connection) -> None:
        """The current lemmas, the current nominal stems (without the component hyphen most
        carry: `vi-tṛṣṇā`) and the Monier-Williams / Apte headwords, as temporary tables."""
        dictionaries = [
            name for name in ("mw", "ap90")
            if connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
        ]
        headwords = " UNION ".join(f"SELECT keys_iast FROM {name} WHERE keys_iast IS NOT NULL" for name in dictionaries)
        connection.executescript(
            f"""
            CREATE TEMP TABLE heritage_current_lemmas (lemma TEXT NOT NULL, kind TEXT NOT NULL,
                                                       PRIMARY KEY (lemma, kind)) WITHOUT ROWID;
            INSERT OR IGNORE INTO heritage_current_lemmas SELECT heritage_headword(stem, refs), 'nominal' FROM lgtab1;
            INSERT OR IGNORE INTO heritage_current_lemmas SELECT heritage_headword(stem, refs), 'root' FROM vlgtab1;
            CREATE TEMP TABLE heritage_current_stems (stem TEXT PRIMARY KEY) WITHOUT ROWID;
            INSERT OR IGNORE INTO heritage_current_stems SELECT replace(stem, '-', '') FROM lgtab1;
            CREATE TEMP TABLE heritage_sanskrit_headwords (headword TEXT PRIMARY KEY) WITHOUT ROWID;
            {f"INSERT OR IGNORE INTO heritage_sanskrit_headwords {headwords};" if headwords else ""}
            """
        )

    def _metadata(self, connection: sqlite3.Connection, report: dict) -> None:
        configuration = self.configuration
        rows = {
            "source_url": configuration.source_url,
            "dictionary_version": configuration.dictionary_version,
            "sha256": configuration.sha256,
            "licence": configuration.licence,
            "copyright": configuration.copyright,
            "import_date": datetime.date.today().isoformat(),
            "importer_version": str(HeritageSchema.IMPORTER_VERSION),
            "counts": json.dumps({key: report[key] for key in ("lines", "distinct_forms", "forms_rows", "paradigms",
                                                                "skipped_hiatus", "dropped_ta_rows")}),
        }
        connection.executemany("INSERT INTO heritage_metadata VALUES (?, ?)", rows.items())


__all__ = [
    "HeritageBuildConfiguration",
    "HeritageBuildError",
    "HeritageMorphologyBuilder",
    "HitReadings",
    "LemmaReconciler",
    "OrderedConcat",
    "ParticipleLinker",
]
