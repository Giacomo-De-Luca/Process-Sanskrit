"""The masculine strong forms of an `-an` stem the forms table declines as a neuter only.

`mahātmā` "the great-souled one" is among the commonest words of epic
narrative, and the forms table has `mahātman` with the neuter paradigm `n_an`
only: `mahātma`, `mahātmanī`, `mahātmāni`.  The masculine strong forms --
`mahātmā`, `mahātmānam`, `mahātmānau`, `mahātmānaḥ` -- are no rows, Huet does
not have them either, and the scanner then cut the word into `maha` + `atma`
(documentation/known-errors.md, section 1).  767 `-an` stems are in that
state.

A masculine and a neuter `-an` stem share every cell but the strong ones: the
nominative, the accusative singular and dual, and the vocative dual and
plural.  So a word that ends in a masculine strong ending is read as that
stem, when

* the endings are those of the masculine exemplar `ātman` / `m_an`, read off
  its row as `TaddhitaDeriver` reads its own (`ExemplarDeriver`);
* the forms table has the stem as `n_an` and not as `m_an`;
* the stored neuter's oblique cells (instrumental to locative) are the stem
  plus the exemplar's endings, cell for cell.  That keeps out the stems whose
  masculine is not built like `ātman`'s: a syncopating stem (`nāman`,
  `nāmnā`; `yuvan`, `yuvnā`) and one with a retroflex `ṇ` (`brahman`,
  `brahmaṇā`).

The derived form has no suffix of its own, so it has no members
(`DerivedForm.members`): lemma mode reads the stem's members as for any word.
It runs in the single-word cascade after the `-tā`/`-tva` deriver, when every
other lookup has missed (`WordCascade.resolve`), so an attested word never
reaches it.
"""

from typing import Optional, Sequence, Tuple

from process_sanskrit.functions.SQLiteFind import SQLite_find_name
from process_sanskrit.functions.exemplarDerivation import DerivedForm, ExemplarDeriver
from process_sanskrit.utils.paradigm import NOMINAL_CASES, NUMBERS, cell_index, tags_for


class AnStemDeriver(ExemplarDeriver):
    """Reads a masculine strong form of a neuter-only `-an` stem (`mahātmā` -> `mahātman`)."""

    KEY = "an"
    EXEMPLAR = "ātman"
    MODEL = "m_an"
    NEUTER = "n_an"
    ## the cells where a masculine -an stem differs from the neuter
    STRONG_CELLS: Tuple[int, ...] = tuple(
        cell_index(case, number)
        for case, numbers in (("Nom", NUMBERS), ("Acc", ("Sg", "Du")), ("Voc", ("Du", "Pl")))
        for number in numbers
    )
    ## the cells both genders share: instrumental to locative
    OBLIQUE_CELLS: Tuple[int, ...] = tuple(
        cell_index(case, number) for case in NOMINAL_CASES[2:7] for number in NUMBERS
    )
    ## the cell the stem is found by in the forms table
    LOOKUP_CELL = cell_index("Inst", "Sg")

    ## -- the exemplar, as ExemplarDeriver reads it ------------------------------

    def _exemplar(self, key: str) -> Tuple[str, str, str]:
        ## `ātman` without its `an`: the endings carry the stem's vowel (`ā`, `anā`)
        return self.EXEMPLAR, self.MODEL, self.EXEMPLAR[: -len(self.KEY)]

    def _fits(self, key: str, endings: Sequence[str]) -> bool:
        ## a strong cell lengthens the stem's vowel (`ātmā`, `ātmānam`)
        return all(endings[index].startswith("ā") for index in self.STRONG_CELLS)

    def _licensing(self, key: str, endings: Sequence[str]) -> Tuple[str, ...]:
        return tuple(sorted({endings[index] for index in self.STRONG_CELLS}, key=len, reverse=True))

    def _name(self, key: str) -> str:
        return "masculine -an"

    ## -- derivation -----------------------------------------------------------

    def derive(self, word: str, session=None) -> Optional[DerivedForm]:
        """`word` as a masculine strong form of a neuter-only `-an` stem, or None.

        Call only after the ordinary lookups have missed; see the module
        docstring.
        """
        if not word:
            return None
        ending_set = self._ending_set(self.KEY, session=session)
        for ending in ending_set.licensing:
            if not word.endswith(ending):
                continue
            base = word[: -len(ending)]
            if not base:
                return None
            forms = [base + each for each in ending_set.endings]
            stem = self._neuter_stem(forms, session)
            if stem is None:
                return None
            return DerivedForm(
                lemma=stem,
                base=stem,
                suffix="",
                model=self.MODEL,
                tags=tags_for(forms, word, rows=NOMINAL_CASES),
                forms=forms,
                surface=word,
            )
        return None

    def _neuter_stem(self, forms, session) -> Optional[str]:
        """The neuter-only `-an` stem whose oblique cells are `forms`', or None.

        Found through a form both genders share (the instrumental singular),
        which the forms table indexes; a stem stored hyphenated (`a-bhṛtyātman`)
        is found the same way.  A stem that also has a masculine row is not
        one: its strong forms are rows, and a word that reaches here is none.
        """
        readings = SQLite_find_name(forms[self.LOOKUP_CELL], session=session) or []
        masculine = {reading[0] for reading in readings if reading[1] == self.MODEL}
        for lemma, model, _tags, cells, _surface in readings:
            if model != self.NEUTER or lemma in masculine:
                continue
            if all(cells[index] == forms[index] for index in self.OBLIQUE_CELLS):
                return lemma
        return None


## The exemplar endings are structural facts about the lexicon, so one shared
## instance memoises them for the whole process, keyed on the lexicon's identity.
an_stem_deriver = AnStemDeriver()


__all__ = ["AnStemDeriver", "an_stem_deriver"]
