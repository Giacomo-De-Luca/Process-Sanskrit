"""Paradigms rebuilt from the endings of a stored exemplar row.

Two derivers rebuild a word the forms tables do not list, from a stem they do:
the productive `-tā`/`-tva` abstract nouns (`taddhitaDerivation.py`) and the
masculine strong forms of an `-an` stem the tables decline as a neuter only
(`anStemDerivation.py`).  Neither hardcodes an ending.  Each reads the endings
off one stored row of the kind it builds, its exemplar, so the forms it
generates are by construction the forms the database would store.  What they
share is here: reading an exemplar row once per lexicon, the two ending lists,
and the derived form they return.

Both run in the single-word cascade only after every other lookup has missed
(`WordCascade.resolve`), so that an attested word never reaches them.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from process_sanskrit.functions.SQLiteFind import SQLite_paradigm
from process_sanskrit.utils.loadResources import type_map


@dataclass(frozen=True)
class EndingSet:
    """The two ending lists read off one exemplar row.

    `endings` is the full paradigm in stored order, used to *generate* a table.
    `licensing` is the subset allowed to *identify* a derived form, longest
    first.  They are kept together because they must never disagree about
    which lexicon they came from.
    """

    endings: List[str]
    licensing: Tuple[str, ...]


@dataclass(frozen=True)
class DerivedForm:
    """A form reconstructed from its base."""

    lemma: str
    base: str
    suffix: str
    model: str
    tags: Optional[List[Tuple[str, str]]]
    forms: List[str]
    surface: str

    @property
    def members(self) -> Tuple[str, ...]:
        """The base and the suffix the derivative is built from (`pratiprasava`, `tva`).

        Lemma mode gives them as the members of a derivative no dictionary
        lists; a form with no suffix of its own (`mahātmā` of `mahātman`) has
        none.
        """
        return (self.base, self.suffix) if self.suffix else ()

    def as_entry(self) -> list:
        """Render as the 5-slot row root_any_word yields for an attested word.

        Downstream code must not be able to tell a reconstructed analysis from a
        stored one, so the shape has to match exactly: stem, model, case/number
        tags, full paradigm, the surface form looked up.  The model is mapped
        through type_map here because that is what root_any_word does to
        SQLite_find_name's raw model code before anyone downstream sees it.
        """
        return [
            self.lemma,
            type_map.get(self.model, self.model),
            self.tags,
            list(self.forms),
            self.surface,
        ]


class ExemplarDeriver:
    """Reads the endings of an exemplar row, once per lexicon and key.

    A subclass names, per key, the exemplar row and the base its forms are
    cut after (`_exemplar`), what its endings must look like (`_fits`), the
    endings that may identify a derived form (`_licensing`), and how to name
    the paradigm in an error (`_name`).
    """

    def __init__(self):
        ## Keyed on (lexicon identity, key), not on the key alone: an
        ## externally provisioned database can be pointed at a different path
        ## mid-process, and a stale ending list would then be reused instead
        ## of raising the deliberately fatal error below.
        ##
        ## The two ending lists live in ONE record rather than two parallel
        ## dicts: they must never disagree, and reading them separately would
        ## mean resolving the lexicon identity twice, which can change
        ## underneath a caller mid-lookup and miss on the second read.
        self._paradigms: Dict[Tuple[str, str], EndingSet] = {}

    def clear_cache(self) -> None:
        """Drop the memoised exemplar paradigms."""
        self._paradigms.clear()

    ## -- what a subclass says ----------------------------------------------------

    def _exemplar(self, key: str) -> Tuple[str, str, str]:
        """`(stem, model, base)`: the exemplar row of `key` and the base its forms start with."""
        raise NotImplementedError

    def _fits(self, key: str, endings: Sequence[str]) -> bool:
        """True when the exemplar's endings have the shape `key` expects."""
        return True

    def _licensing(self, key: str, endings: Sequence[str]) -> Tuple[str, ...]:
        """The endings that may identify a derived form, longest first."""
        raise NotImplementedError

    def _name(self, key: str) -> str:
        """The paradigm as an error message names it (`-tā`)."""
        return key

    ## -- reading the exemplar ----------------------------------------------------

    def _ending_set(self, key: str, session=None) -> EndingSet:
        """Everything read off one exemplar row, resolved in a single lookup."""
        stem, model, base = self._exemplar(key)
        cache_key = (self._lexicon_identity(), key)

        cached = self._paradigms.get(cache_key)
        if cached is not None:
            return cached

        forms = SQLite_paradigm(stem, model, session=session)
        if not forms:
            ## Silently skipping the derivation would look like "this word has no
            ## analysis", which is indistinguishable from the bug a deriver fixes.
            ## A missing exemplar means the database is not the one this code
            ## was built against, and that should be said out loud.
            raise RuntimeError(
                f"cannot build the {self._name(key)} paradigm: the database has no row for "
                f"stem {stem!r} / model {model!r}. "
                "The installed database is older than this code; "
                "re-run `update-ps-database`."
            )

        endings = [form[len(base):] for form in forms]
        if not (all(form.startswith(base) for form in forms) and self._fits(key, endings)):
            raise RuntimeError(
                f"the exemplar row {stem!r} / {model!r} does not "
                f"inflect as {self._name(key)} does on the base {base!r}; "
                "the database layout has changed."
            )

        ending_set = EndingSet(endings=endings, licensing=self._licensing(key, endings))
        self._paradigms[cache_key] = ending_set
        return ending_set

    def _lexicon_identity(self) -> str:
        """Which lexicon the cached endings were read from.

        Deliberately the configured path, and NOT analysisCache.lexicon_fingerprint():
        that helper is @lru_cache'd on its `db_path` argument, so called the way we
        would call it (with no argument) it freezes at its first answer and never
        notices a swap -- which makes it useless as a cache key here.  get_db_path()
        reflects the currently configured database on every call.
        """
        from process_sanskrit.utils.databaseSetup import get_db_path

        try:
            return get_db_path()
        except OSError:
            ## the identity only keys the cache; a path that cannot be resolved
            ## must not take down a derivation the session can perfectly well answer
            return "unknown"


__all__ = ["DerivedForm", "EndingSet", "ExemplarDeriver"]
