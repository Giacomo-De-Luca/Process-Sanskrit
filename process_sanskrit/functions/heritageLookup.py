"""Huet's morphology, read where the current forms tables miss a word.

The `heritage_*` tables (built by `utils/heritageBuilder.py`) hold Gérard
Huet's generated morphology: participles, irregular stems, adverbs in `-tas`,
absolutives and infinitives the current tables lack.  `_direct_roots`
(`functions/rootAnyWord.py`) reads them through `HeritageLookup` when both
current lookups return nothing, and, in lemma mode only, reads the two hit
classes beside a word they answer.

* `HeritageLookup`    the queries, and what is loaded once per database engine.

`HeritageParadigm`, the one place a stored reading becomes the five-field entry
`[lemma, type, tags, forms, surface]` and the policy of which stored readings
are never returned, lives in `utils/heritageTables.py` with the schema, so the
importer shares it without the runtime loading the importer.

A database without current Heritage tables gives one warning and the answers it
always gave.  See documentation/heritage-morphology.md.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, List, Optional, Tuple

from sqlalchemy import text

from process_sanskrit.utils.analysisTrace import HeritageTrace
from process_sanskrit.utils.engineCache import EngineCache
from process_sanskrit.utils.heritageTables import HeritageParadigm, HeritageSchema, HeritageSpelling
from process_sanskrit.utils.loadResources import type_map
from process_sanskrit.utils.paradigm import VERBAL_INVARIABLE_TYPES, is_verbal_entry, is_verbal_paradigm

## The trace of what the Heritage tables answered, for measurement only.  It is
## an observer: nothing reads it to decide an answer, and the memo never sees it.
_TRACE: ContextVar[Optional[HeritageTrace]] = ContextVar("heritage_trace", default=None)


class _EngineState:
    """What one database engine's Heritage tables give, loaded once."""

    def __init__(self, available: bool, roots: Dict[str, Tuple[str, ...]], hit_forms: frozenset):
        self.available = available
        self.roots = roots
        self.hit_forms = hit_forms
        self.suffix_members: Dict[str, Tuple[str, ...]] = {}


class HeritageLookup:
    """The Heritage tables of the session's database: readings on a miss, and beside a hit."""

    _READINGS = text(
        """
        SELECT f.form, f.paradigm, f.cells, s.lemma, p.data
        FROM heritage_forms AS f
        JOIN heritage_stems AS s ON s.stem_id = f.stem_id
        LEFT JOIN heritage_paradigms AS p ON p.stem_id = f.stem_id AND p.paradigm = f.paradigm
        WHERE f.form IN (:first, :second)
        ORDER BY f.rank
        """
    )
    _HIT_READINGS = text(
        """
        SELECT f.form, f.paradigm, f.cells, s.lemma, p.data
        FROM heritage_hit_readings AS h
        JOIN heritage_forms AS f ON f.form = h.form AND f.stem_id = h.stem_id
        JOIN heritage_stems AS s ON s.stem_id = f.stem_id
        LEFT JOIN heritage_paradigms AS p ON p.stem_id = f.stem_id AND p.paradigm = f.paradigm
        WHERE h.form IN (:first, :second)
        ORDER BY f.rank
        """
    )
    _COMPOUND_INITIAL = text(
        """
        SELECT s.lemma FROM heritage_forms AS f JOIN heritage_stems AS s ON s.stem_id = f.stem_id
        WHERE f.form IN (:first, :second) AND f.paradigm = 'c.iic'
        ORDER BY f.rank
        """
    )
    _TASIL_BASES = text(
        """
        SELECT s.lemma FROM heritage_forms AS f JOIN heritage_stems AS s ON s.stem_id = f.stem_id
        WHERE f.form = :form AND f.paradigm = 'i.tasil'
        ORDER BY f.rank
        """
    )

    _states = EngineCache()

    def __init__(self, session):
        self.session = session

    ## --- what one engine's tables give ----------------------------------------

    def _state(self) -> _EngineState:
        return self._states.table(self.session, self._load)

    def _load(self) -> _EngineState:
        status, version = HeritageSchema.status(lambda sql: self.session.execute(text(sql)).fetchall())
        if status != HeritageSchema.CURRENT:
            message = (
                f"The lexicon database {HeritageSchema.describe(status, version)}; participles, absolutives and "
                "the other forms they add are not read. Run `update-ps-database` (or "
                "`process_sanskrit.update_database()`) to install the packaged database with them; a database "
                "configured through PROCESS_SANSKRIT_DB_PATH gets them from tools/build_heritage_morphology.py. "
                "See documentation/heritage-morphology.md."
            )
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            return _EngineState(False, {}, frozenset())
        roots: Dict[str, Dict[str, None]] = {}
        for lemma, linked in self.session.execute(
            text("SELECT lemma, root_lemma FROM heritage_stems WHERE kind = 'participle' AND root_lemma IS NOT NULL "
                 "ORDER BY stem_id")
        ):
            for root in linked.split(","):
                roots.setdefault(lemma, {})[root] = None
        hit_forms = frozenset(row[0] for row in self.session.execute(
            text("SELECT DISTINCT form FROM heritage_hit_readings")))
        return _EngineState(True, {lemma: tuple(found) for lemma, found in roots.items()}, hit_forms)

    @property
    def available(self) -> bool:
        return self._state().available

    ## --- readings ----------------------------------------------------------------

    @staticmethod
    def _keys(word: str) -> Dict[str, str]:
        keys = HeritageSpelling.keys(word)
        return {"first": keys[0], "second": keys[-1]}

    def _entries(self, query, word: str) -> List[list]:
        """The returned readings, once each: one entry per root of a verb form, as
        `SQLite_find_verb` gives, and one per reading of a stem that homonyms share."""
        found, seen = [], set()
        for form, paradigm, cells, lemma, data in self.session.execute(query, self._keys(word)):
            if not HeritageParadigm.returned(form, paradigm, cells):
                continue
            entry = HeritageParadigm.entry(form, paradigm, cells, lemma, data, word)
            key = (entry[0],) if paradigm[0] in ("v", "u") else (entry[0], entry[1], repr(entry[2]))
            if key in seen:
                continue
            seen.add(key)
            found.append(entry)
        return found

    def readings(self, word: str) -> List[list]:
        """Every returned Heritage reading of `word`, looked up in pausa spelling; [] if none.

        The reading whose lemma is the form itself first, then nominal before
        verbal, finite before invariable, primary before secondary conjugation:
        the order the importer stored as `rank`.
        """
        if not word or not self.available:
            return []
        return self._entries(self._READINGS, word)

    def beside_hit(self, word: str) -> List[list]:
        """The readings of the two hit classes for `word`, which the current tables answer; [] if none."""
        if not word or not self.available:
            return []
        if not set(HeritageSpelling.keys(word)) & self._state().hit_forms:
            return []
        return self._entries(self._HIT_READINGS, word)

    def compound_initial_stems(self, form: str) -> List[str]:
        """The stems a compound-initial form stands for (`rāja` -> `rājan`, `mahā` -> `mahat`)."""
        if not form or not self.available:
            return []
        lemmas = [row[0] for row in self.session.execute(self._COMPOUND_INITIAL, self._keys(form))]
        return list(dict.fromkeys(lemmas))

    def roots_of(self, lemma: str) -> Tuple[str, ...]:
        """The roots of a linked participle stem (`gata` -> `gam`); () for any other lemma."""
        roots = self._state().roots.get(lemma, ())
        if roots:
            self._observe_link(lemma, "root")
        return roots

    def suffix_members(self, lemma: str) -> Tuple[str, ...]:
        """The base and `tas` of an adverb in `-tas` Huet derives (`yogatas` -> `yoga`, `tas`); ()."""
        state = self._state()
        if not state.available or not lemma.endswith("tas") or len(lemma) <= 3:
            return ()
        if lemma not in state.suffix_members:
            bases = [row[0] for row in self.session.execute(
                self._TASIL_BASES, {"form": HeritageSpelling.pausa(lemma)})]
            ## `dharmatas` is filed under `dharma` and `dharman`: the base the
            ## adverb is spelled from first
            regular = [base for base in bases if base + "tas" == lemma]
            base = (regular or bases or [None])[0]
            state.suffix_members[lemma] = (base, "tas") if base else ()
        if state.suffix_members[lemma]:
            self._observe_link(lemma, "tas-members")
        return state.suffix_members[lemma]

    ## --- the first-root cut, and the trace ----------------------------------------

    @classmethod
    def for_older_modes(cls, entries: List[list]) -> List[list]:
        """The readings `roots`, `parts` and detailed output read: verb forms and indeclinables.

        Nominal and participle readings are lemma mode's only.  Measured on the
        snapshot, they cost the older modes words they had right: a participle
        stem took the place of the root a split had found (`gacchantī` was
        `gam`, `cintayan` `cint`), and a coincidental neuter after a stripped
        `a` dropped the negation (`aśuddhi` -> `śuddhi`), which lemma mode keeps
        as the headword it is.  The verbal readings are cut to the first root.
        """
        kept = [entry for entry in entries if is_verbal_entry(entry) or entry[1] in _INDECLINABLE_LABELS]
        return cls.first_root(kept)

    @staticmethod
    def is_verb_or_participle(entry: list) -> bool:
        """True for a Heritage reading of a verb form (finite, absolutive, infinitive) or a participle.

        Any other reading -- a noun, an indeclinable, an adverb in `-tas` -- is
        a word of its own, which the augment after a preverb in `-ā` does not
        beat (`root_any_word`; lemma-mode.md, rule 11).
        """
        return is_verbal_entry(entry) or entry[1] in _PARTICIPLE_LABELS

    @staticmethod
    def first_root(entries: List[list]) -> List[list]:
        """`entries` with the verbal ones cut to the first root, as the older modes read them."""
        first = next((entry[0] for entry in entries if is_verbal_entry(entry)), None)
        return [entry for entry in entries if not is_verbal_entry(entry) or entry[0] == first]

    @staticmethod
    def observe(word: str, entries: List[list], *, hit: bool = False) -> None:
        trace = _TRACE.get()
        if trace is not None:
            trace.record(word, [HeritageLookup.trace_kind(entry) for entry in entries], hit=hit)

    @staticmethod
    def _observe_link(lemma: str, kind: str) -> None:
        """Record that lemma mode read a link of the tables for `lemma` (its root, its members)."""
        trace = _TRACE.get()
        if trace is not None:
            trace.record(lemma, [kind])

    @staticmethod
    def trace_kind(entry: list) -> str:
        label = entry[1]
        if label == type_map.get(HeritageParadigm.TASIL):
            return "tasil"
        if label == type_map.get(HeritageParadigm.INDECLINABLE):
            return "ind"
        if label in VERBAL_INVARIABLE_TYPES:
            return "vu"
        if isinstance(entry[3], list) and is_verbal_paradigm(entry[3]):
            return "v"
        return "pa" if label in _PARTICIPLE_LABELS else "na"

    @classmethod
    @contextmanager
    def tracing(cls) -> Iterator[HeritageTrace]:
        """Within the block, record which words the Heritage tables answered."""
        trace = HeritageTrace()
        token = _TRACE.set(trace)
        try:
            yield trace
        finally:
            _TRACE.reset(token)

    @classmethod
    def reset(cls) -> None:
        """Forget every engine's tables; the next lookup reads them again."""
        cls._states.clear()


_PARTICIPLE_LABELS = frozenset(label for code, label in type_map.items() if code.startswith("hp_"))
_INDECLINABLE_LABELS = frozenset(
    type_map.get(code, code) for code in (HeritageParadigm.INDECLINABLE, HeritageParadigm.TASIL)
)


__all__ = ["HeritageLookup", "HeritageParadigm"]
