"""The `heritage_*` tables as the runtime reads them: their version, their state, their readings.

The importer (`utils/heritageBuilder.py`) writes the tables; the lookup
(`functions/heritageLookup.py`) and the updater (`setup/updateDB.py`) read
them.  What both sides must agree on lives here, and nothing here loads build
tooling, so `import process_sanskrit` stays as light as it was:

* `HeritageSpelling`  how a form is spelled in the tables (pausa, the class
  nasal) and the keys a word is looked up under;
* `HeritageSchema`    the tables, their DDL, the importer version that makes
  them current, and the one check of an installed database's state;
* `HeritageParadigm`  a stored reading as the five-field entry every consumer
  reads, and the policy of which stored readings are never returned.

See documentation/heritage-morphology.md.
"""

from __future__ import annotations

import sqlite3
from itertools import combinations
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

from process_sanskrit.utils.loadResources import type_map
from process_sanskrit.utils.paradigm import NOMINAL_CASES, VERBAL_PERSONS, cell_index, cell_tag


class HeritageSpelling:
    """How Huet's forms are spelled in the tables, and how a word is looked up there.

    Forms are stored in IAST, in pausa: Huet writes a final `s` or `r` as such,
    the texts and the other tables write the visarga (`japas` -> `japaḥ`).
    Huet writes the class nasal before a stop (`saṅkara`, `sañjñā`), where a
    text may write the anusvāra (`saṃkara`): a word is looked up in its own
    spelling and, when it has an anusvāra before a stop, in the class nasal.
    """

    PAUSA_FINALS = ("s", "r")
    VISARGA = "ḥ"
    ANUSVARA = "ṃ"
    ## the nasal of each stop's class, keyed by the stop's first letter
    CLASS_NASALS = {
        **dict.fromkeys("kg", "ṅ"),
        **dict.fromkeys("cj", "ñ"),
        **dict.fromkeys("ṭḍ", "ṇ"),
        **dict.fromkeys("td", "n"),
        **dict.fromkeys("pb", "m"),
    }

    @classmethod
    def pausa(cls, word: str) -> str:
        """`word` with a final `s` or `r` written as the visarga."""
        if word and word[-1] in cls.PAUSA_FINALS:
            return word[:-1] + cls.VISARGA
        return word

    @classmethod
    def before_pausa(cls, word: str) -> Tuple[str, ...]:
        """The spellings a final visarga of `word` stands for, `s` first (`yogataḥ` -> `yogatas`, `yogatar`).

        The inverse of `pausa`; () for a word that does not end in the visarga.
        """
        if not word.endswith(cls.VISARGA) or len(word) < 2:
            return ()
        return tuple(word[:-1] + final for final in cls.PAUSA_FINALS)

    @classmethod
    def class_nasal(cls, word: str) -> str:
        """`word` with each anusvāra before a stop written as the stop's class nasal."""
        if cls.ANUSVARA not in word:
            return word
        letters = list(word)
        for index, letter in enumerate(letters[:-1]):
            if letter == cls.ANUSVARA and letters[index + 1] in cls.CLASS_NASALS:
                letters[index] = cls.CLASS_NASALS[letters[index + 1]]
        return "".join(letters)

    @classmethod
    def anusvara_spellings(cls, word: str) -> Tuple[str, ...]:
        """`word` with some of its class nasals before a stop written as the anusvāra.

        The current tables and Monier-Williams write `ahaṃkāra`, `saṃkara`,
        `kiṃkara`, Huet `ahaṅkāra`, `saṅkara`, `kiṅkara`; inside a word they
        mostly keep the class nasal (`saṃkrānti`, not `saṃkrāṃti`).  So every
        choice of positions is a spelling, the fewest changes first, then from
        the left; the word itself is not among them.
        """
        positions = [
            index for index, letter in enumerate(word[:-1])
            if cls.CLASS_NASALS.get(word[index + 1]) == letter
        ]
        spellings = []
        for size in range(1, len(positions) + 1):
            for chosen in combinations(positions, size):
                letters = list(word)
                for index in chosen:
                    letters[index] = cls.ANUSVARA
                spellings.append("".join(letters))
        return tuple(spellings)

    @classmethod
    def keys(cls, word: str) -> Tuple[str, ...]:
        """The spellings `word` is looked up under in the Heritage tables, its own first.

        A final anusvāra is Huet's final `m` (`anāśayaṃ` -> `anāśayam`), as the
        nominal lookup of the current tables also reads it.
        """
        pausa = cls.pausa(word)
        if pausa.endswith(cls.ANUSVARA):
            pausa = pausa[:-1] + "m"
        return tuple(dict.fromkeys((pausa, cls.class_nasal(pausa))))


class HeritageSchema:
    """The five tables, and whether a database has them in the version the library reads."""

    #: bump when the tables or their rules change: an installed database whose
    #: tables carry another version is stale (`status`), and the updater says so.
    #: 2: the lexeme hit class reads a nasal-renamed stem's headword in Huet's
    #: spelling (`kiṃcana` is no lexeme; documentation/heritage-morphology.md)
    IMPORTER_VERSION = 2
    TABLES = ("heritage_metadata", "heritage_stems", "heritage_forms", "heritage_paradigms", "heritage_hit_readings")
    ABSENT, STALE, CURRENT = "absent", "stale", "current"

    DDL = """
    CREATE TABLE heritage_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE heritage_stems (
      stem_id INTEGER PRIMARY KEY,
      stem TEXT NOT NULL,
      homonym INTEGER NOT NULL,
      kind TEXT NOT NULL,
      lemma TEXT NOT NULL,
      root_lemma TEXT,
      link_rule TEXT,
      UNIQUE (stem, homonym, kind));
    CREATE TABLE heritage_forms (
      form TEXT NOT NULL,
      stem_id INTEGER NOT NULL,
      paradigm TEXT NOT NULL,
      cells TEXT NOT NULL,
      rank INTEGER NOT NULL,
      PRIMARY KEY (form, stem_id, paradigm)) WITHOUT ROWID;
    CREATE TABLE heritage_paradigms (
      stem_id INTEGER NOT NULL,
      paradigm TEXT NOT NULL,
      data TEXT NOT NULL,
      PRIMARY KEY (stem_id, paradigm)) WITHOUT ROWID;
    CREATE TABLE heritage_hit_readings (
      form TEXT NOT NULL,
      stem_id INTEGER NOT NULL,
      class TEXT NOT NULL,
      PRIMARY KEY (form, stem_id)) WITHOUT ROWID;
    """

    _TABLE_QUERY = "SELECT name FROM sqlite_master WHERE type = 'table' AND name GLOB 'heritage_*'"
    _VERSION_QUERY = "SELECT value FROM heritage_metadata WHERE key = 'importer_version'"

    @classmethod
    def status(cls, rows: Callable[[str], Sequence[tuple]]) -> Tuple[str, Optional[str]]:
        """`(ABSENT | STALE | CURRENT, the importer version found)`; `rows(sql)` runs a query.

        Absent: no `heritage_*` table.  Stale: some of the tables, or all of
        them under another importer version.  A database that cannot be read is
        absent.
        """
        try:
            present = {row[0] for row in rows(cls._TABLE_QUERY)}
            if not present:
                return cls.ABSENT, None
            if not set(cls.TABLES) <= present:
                return cls.STALE, None
            found = rows(cls._VERSION_QUERY)
        except Exception:  # sqlite3 and SQLAlchemy errors alike: an unreadable database
            return cls.ABSENT, None
        version = found[0][0] if found else None
        return (cls.CURRENT if version == str(cls.IMPORTER_VERSION) else cls.STALE), version

    @classmethod
    def describe(cls, status: str, version: Optional[str]) -> str:
        """What `status` says of a database, to follow its name: `has no Heritage morphology tables`.

        The one wording of the runtime warning and the updater's messages.
        """
        if status == cls.CURRENT:
            return f"has current Heritage morphology tables (importer version {cls.IMPORTER_VERSION})"
        if status == cls.ABSENT:
            return "has no Heritage morphology tables"
        if version is None:
            return "has incomplete Heritage morphology tables"
        return f"has Heritage tables of importer version {version!r}, not {str(cls.IMPORTER_VERSION)!r}"

    @classmethod
    def status_of_connection(cls, connection: sqlite3.Connection) -> Tuple[str, Optional[str]]:
        return cls.status(lambda sql: connection.execute(sql).fetchall())

    @classmethod
    def status_of_file(cls, path: Union[str, Path]) -> Tuple[str, Optional[str]]:
        """`status` of a database file, read without changing it."""
        try:
            connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        except sqlite3.Error:
            return cls.ABSENT, None
        try:
            return cls.status_of_connection(connection)
        finally:
            connection.close()

    @classmethod
    def is_current(cls, connection: sqlite3.Connection) -> bool:
        return cls.status_of_connection(connection)[0] == cls.CURRENT

    @classmethod
    def is_current_file(cls, path: Union[str, Path]) -> bool:
        return cls.status_of_file(path)[0] == cls.CURRENT


class HeritageParadigm:
    """A stored Heritage reading as the entry every consumer reads, and what is withheld.

    | Kind          | `entry[0]`            | Type code                         | `entry[2]`   | `entry[3]`  |
    |---------------|-----------------------|-----------------------------------|--------------|-------------|
    | nominal       | the lemma             | `hn_m`, `hn_n`, `hn_f`, `hn_x`    | from `cells` | 24 cells    |
    | participle    | the participle stem   | `hp_<kind>[_<voice>]_<gender>`    | from `cells` | 24 cells    |
    | finite verb   | the root              | the existing code (`pre-1a`), else a new one | from `cells` | 9 cells |
    | absolutive, infinitive | the root     | `ind_abs`, `ind_inf`, `ind_cabs`, `ind_cinf`, ... | None | `[form]` |
    | indeclinable  | the indeclinable      | `ind`                             | None         | `[lemma]`   |
    | adverb in -tas| the form (`yogatas`)  | `ind_tasil`                       | None         | `[lemma]`   |

    Tags come from the cells the reading names, not from matching the form
    against the table, so a cell with alternatives is tagged correctly.
    """

    GENDER_NAMES = {"m": "masculine", "n": "neuter", "f": "feminine", "x": "genderless"}
    PARTICIPLE_NAMES = {
        "ppr": "present participle", "pfut": "future participle", "ppft": "perfect participle",
        "ppp": "past passive participle", "ppa": "past active participle",
        "pprp": "present passive participle", "pfutp": "gerundive",
    }
    PARTICIPLE_VOICES = {"para": "active voice (parasmaipada)", "atma": "middle voice (ātmanepada)",
                         "tav": "in -tavya", "gya": "in -ya", "iya": "in -anīya"}
    MOOD_CODES = {"pr": "pre", "ip": "ipv", "op": "opt", "im": "ipf"}
    MOOD_NAMES = {"pre": "present tense", "ipv": "imperative mood", "opt": "optative mood", "ipf": "imperfect tense"}
    TENSE_CODES = {"fut": "fut", "fut2": "pfu", "prf": "pft", "ben": "ben", "aor": "aor", "inj": "inj",
                   "cnd": "con", "subj": "sub"}
    TENSE_NAMES = {"fut": "future tense", "pfu": "periphrastic future", "pft": "perfect tense",
                   "ben": "benedictive mood", "aor": "aorist tense", "inj": "injunctive mood",
                   "con": "conditional tense", "sub": "subjunctive mood"}
    CONJUGATION_LETTERS = {"prim": "", "ca": "c", "des": "d", "int": "i"}
    VOICE_LETTERS = {"para": "a", "atma": "m", "pass": "p", None: "p"}
    VOICE_NAMES = {"a": "active voice (parasmaipada)", "m": "middle voice (ātmanepada)", "p": "passive voice"}
    INVARIABLE_CODES = {("prim", "abs"): "ind_abs", ("prim", "inf"): "ind_inf",
                        ("ca", "abs"): "ind_cabs", ("ca", "inf"): "ind_cinf",
                        ("des", "abs"): "ind_dabs", ("des", "inf"): "ind_dinf",
                        ("int", "abs"): "ind_iabs", ("int", "inf"): "ind_iinf"}
    INDECLINABLE = "ind"
    TASIL = "ind_tasil"
    TASIL_PARADIGM = "i.tasil"
    LEXICAL_INDECLINABLES = ("i.ind", "i.tasil", "i.prep")
    ABSOLUTIVE = ".abs"
    AM_ENDING = "am"
    VOCATIVE = "Voc"
    ## the dative singular, cell 9 of a nominal table read across
    DATIVE_SINGULAR = str(cell_index("Dat", "Sg"))

    @staticmethod
    def participle_parts(paradigm: str) -> Tuple[str, str, Optional[str], Optional[str], str]:
        """`(conjugation, participle, voice, class, gender)` of `p.prim.ppr.para.1.m`."""
        parts = paradigm.split(".")
        middle = parts[3:-1]
        voice = middle[0] if middle and not middle[0].isdigit() else None
        gana = next((piece for piece in middle if piece.isdigit()), None)
        return parts[1], parts[2], voice, gana, parts[-1]

    @classmethod
    def reported_lemma(cls, form: str, paradigm: str, lemma: str) -> str:
        """The lemma a reading is reported under: an adverb in `-tas` is its own (`yogatas`)."""
        if paradigm == cls.TASIL_PARADIGM and form.endswith(HeritageSpelling.VISARGA):
            return form[:-1] + "s"
        return lemma

    @classmethod
    def vocative_only(cls, cells: str) -> bool:
        """True when every cell a reading names is a vocative (the last row of a nominal table)."""
        indexes = [int(cell) for cell in cells.split(",") if cell]
        return bool(indexes) and all(cell_tag(index)[0] == cls.VOCATIVE for index in indexes)

    @classmethod
    def type_code(cls, paradigm: str) -> str:
        """The `type_map` code of a stored paradigm (`v.prim.prs.1.pr.para` -> `pre-1a`)."""
        parts = paradigm.split(".")
        family = parts[0]
        if family == "n":
            return f"hn_{parts[1]}"
        if family == "p":
            _, kind, voice, _, gender = cls.participle_parts(paradigm)
            return "_".join(["hp", kind] + ([voice] if voice else []) + [gender])
        if family == "v":
            conjugation, system = parts[1], parts[2]
            letter = cls.CONJUGATION_LETTERS[conjugation]
            if system == "prs":
                gana = parts[3] if parts[3].isdigit() else None
                mood = parts[4] if gana else parts[3]
                voice = parts[-1]
                prefix = gana if conjugation == "prim" and gana else letter
                return f"{cls.MOOD_CODES[mood]}-{prefix}{cls.VOICE_LETTERS[voice]}"
            if system == "pas":
                return f"{cls.MOOD_CODES[parts[3]]}-{letter}p"
            tense, voice = parts[3], parts[-1]
            return f"{cls.TENSE_CODES[tense]}-{letter}{cls.VOICE_LETTERS[voice]}"
        if family == "u":
            return cls.INVARIABLE_CODES[(parts[1], parts[2])]
        if paradigm == cls.TASIL_PARADIGM:
            return cls.TASIL
        return cls.INDECLINABLE

    @classmethod
    def label(cls, code: str) -> str:
        """The description of a code this class makes, for `resources/type_map.tsv`."""
        if code in type_map:
            return type_map[code]
        if code.startswith("hn_"):
            return f"{cls.GENDER_NAMES[code[3:]]} noun/adjective"
        if code.startswith("hp_"):
            pieces = code.split("_")[1:]
            kind, gender = pieces[0], pieces[-1]
            voice = pieces[1] if len(pieces) == 3 else None
            name = f"{cls.GENDER_NAMES[gender]} {cls.PARTICIPLE_NAMES[kind]}"
            return f"{name}, {cls.PARTICIPLE_VOICES[voice]}" if voice else name
        if code == cls.TASIL:
            return "adverb in -tas (tasil)"
        if code.startswith("ind_"):
            conjugation = {"d": "desiderative", "i": "intensive"}[code[4]]
            return f"{conjugation} {'absolutive (gerund)' if code.endswith('abs') else 'infinitive'}"
        tense, rest = code.split("-")
        voice = rest[-1]
        modifier = rest[:-1]
        name = cls.MOOD_NAMES.get(tense) or cls.TENSE_NAMES[tense]
        if modifier.isdigit():
            return f"verb, {name}, class {modifier} (denominative), {cls.VOICE_NAMES[voice]}"
        conjugation = {"": None, "c": "causative", "d": "desiderative", "i": "intensive"}[modifier]
        of = f" of {conjugation} verb" if conjugation else ""
        return f"verb, {name}{of}, {cls.VOICE_NAMES[voice]}"

    @classmethod
    def returned(cls, form: str, paradigm: str, cells: str) -> bool:
        """False for the stored readings that are never returned.

        Compound-initial forms (read by `compound_initial_stems` instead), an
        empty indeclinable, a reading that is only a vocative (a bare stem:
        `niṣyanda`), the dative in `-ate` of a present participle (`śocate`,
        `nandate`: the verb's own middle form, which Huet files only under the
        participle), and the absolutive in `-am` (`trāyam`, `bhāvam`: 56 forms,
        49 of them also accusatives of the current tables; after a stripped
        `a`, `trāyam` took `atrāyaṃ` apart as `a` + `trā`).
        """
        if paradigm[0] == "c" or paradigm == "i.none":
            return False
        if paradigm[0] == "u" and paradigm.endswith(cls.ABSOLUTIVE) and form.endswith(cls.AM_ENDING):
            return False
        if cls.vocative_only(cells):
            return False
        if paradigm.startswith("p.") and cls.participle_parts(paradigm)[1] == "ppr" and form.endswith("ate") \
                and cells == cls.DATIVE_SINGULAR:
            return False
        return True

    @classmethod
    def entry(cls, form: str, paradigm: str, cells: str, lemma: str, data: Optional[str], surface: str) -> list:
        """The five-field entry of one stored reading, its type already mapped through `type_map`."""
        code = cls.type_code(paradigm)
        label = type_map.get(code, code)
        family = paradigm[0]
        if family in ("n", "p", "v"):
            rows = VERBAL_PERSONS if family == "v" else NOMINAL_CASES
            indexes = [int(cell) for cell in cells.split(",") if cell]
            tags = [cell_tag(index, rows) for index in indexes] or None
            return [lemma, label, tags, (data or "").split(":"), surface]
        if family == "u":
            return [lemma, label, None, [form], surface]
        reported = cls.reported_lemma(form, paradigm, lemma)
        return [reported, label, None, [reported], surface]


__all__ = ["HeritageParadigm", "HeritageSchema", "HeritageSpelling"]
