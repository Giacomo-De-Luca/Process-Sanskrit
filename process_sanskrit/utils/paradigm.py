"""Reading a stored paradigm.

Every inflection table in the database is a flat, colon-separated list of forms
laid out as *rows x numbers*, read across: index // 3 picks the row, index % 3
picks the number.  Nominal tables have eight rows (the cases), verbal tables have
three (the persons); nothing else about the layout differs.

The same "find every cell this surface form fills, then name those cells" step is
needed by the nominal lookup, the verbal lookup and the taddhita deriver, so it
lives here once rather than three times.
"""

from typing import List, Optional, Sequence, Tuple

from process_sanskrit.utils.loadResources import type_map

## the eight cases of a nominal paradigm, in stored order
NOMINAL_CASES: Tuple[str, ...] = (
    "Nom",
    "Acc",
    "Inst",
    "Dat",
    "Abl",
    "Gen",
    "Loc",
    "Voc",
)

## CSL stores 3sg/3du/3pl, 2sg/2du/2pl, then 1sg/1du/1pl.
VERBAL_PERSONS: Tuple[str, ...] = ("Third", "Second", "First")

## every table is three columns wide, whatever its rows are
NUMBERS: Tuple[str, ...] = ("Sg", "Du", "Pl")


def cell_index(
    row: str,
    number: str,
    rows: Sequence[str] = NOMINAL_CASES,
    numbers: Sequence[str] = NUMBERS,
) -> int:
    """The index of the cell (`row`, `number`) in a table read across (`Dat`, `Sg` -> 9).

    `rows` and `numbers` name the rows and columns in stored order: the
    cases or the persons, and the numbers, under these names or another
    source's (Huet's `nom` ... `voc`, `sg` ... `pl`).
    """
    return rows.index(row) * len(numbers) + numbers.index(number)


def cell_tag(index: int, rows: Sequence[str] = NOMINAL_CASES) -> Tuple[str, str]:
    """The (row, number) cell `index` names: the inverse of `cell_index` (9 -> `Dat`, `Sg`)."""
    row, number = divmod(index, len(NUMBERS))
    return rows[row], NUMBERS[number]


def tags_for(
    forms: Sequence[str],
    surface: str,
    rows: Sequence[str] = NOMINAL_CASES,
) -> Optional[List[Tuple[str, str]]]:
    """Name every cell of `forms` that `surface` fills.

    One surface form routinely fills several cells -- an ā-stem's *-te* is both
    the Voc. Sg. and all three duals -- so this returns a list, and None (not an
    empty list) when the form does not occur in the table at all, which is what
    the callers have always distinguished on.
    """
    tags = [cell_tag(index, rows) for index, form in enumerate(forms) if form == surface]
    return tags or None


def is_verbal_paradigm(forms: Optional[Sequence[str]]) -> bool:
    """True when `forms` is a verbal table: three persons by three numbers.

    The layout is the one thing that tells the two kinds of table apart without
    reading a label.  A nominal table has eight rows, and an indeclinable stores
    its single form, so neither can be mistaken for the nine cells here.
    """
    return forms is not None and len(forms) == len(VERBAL_PERSONS) * len(NUMBERS)


## The absolutives and infinitives the Heritage tables give (`gatvā`, `gantum`)
## are forms of a verb with no table of their own: one form, filed under the
## root.  They are told apart by their type label, which `_direct_roots` maps
## through `type_map` and which survives `_freeze`/`_thaw` and the persistent
## cache, where a marker on the list would not.
VERBAL_INVARIABLE_CODES: Tuple[str, ...] = (
    "ind_abs", "ind_inf", "ind_cabs", "ind_cinf", "ind_dabs", "ind_dinf", "ind_iabs", "ind_iinf",
)
VERBAL_INVARIABLE_TYPES = frozenset(type_map.get(code, code) for code in VERBAL_INVARIABLE_CODES)


def is_verbal_entry(entry) -> bool:
    """True for a morphology entry of a verb: a verbal table, or an absolutive or infinitive.

    `entry` is a morphology entry, `[lemma, type, tags, forms, surface]`, before
    or after the dictionary lookup has extended it.  An unresolved token -- a
    string, or the three-field entry built from one -- carries no table and is
    never verbal.  Its three users are the one-letter filter
    (`is_one_letter_root`), `SUPPLETIVE_ROOTS` and `LemmaBuilder._rejoined`: a
    verb is never re-joined with its preverb, and `ā` + `gatya` is a verb.
    """
    return isinstance(entry, list) and len(entry) > 4 and (
        is_verbal_paradigm(entry[3]) or entry[1] in VERBAL_INVARIABLE_TYPES
    )


## The tenses that carry the augment `a-` (`agacchat`, `asthāt`, `akariṣyat`):
## the imperfect, the aorist and the conditional, in every voice and of every
## derived conjugation, as `_direct_roots` maps their codes through `type_map`.
AUGMENTED_TENSES: Tuple[str, ...] = ("ipf", "aor", "con")
AUGMENTED_TYPES = frozenset(
    label for code, label in type_map.items() if code.split("-")[0] in AUGMENTED_TENSES
)


def is_finite_verb(entry) -> bool:
    """True for a morphology entry read from a verbal table: a finite form, not an absolutive."""
    return isinstance(entry, list) and len(entry) > 4 and is_verbal_paradigm(entry[3])


def is_augmented_verb(entry) -> bool:
    """True for a finite verb in a tense with the augment (imperfect, aorist, conditional).

    `ā` + `agacchat` is written `āgacchat`: the augment is hidden after a
    preverb in `-ā`, and `root_any_word` accepts `a` + the remainder only as
    one of these (documentation/prefix-segmentation.md, "The augment").
    """
    return is_finite_verb(entry) and entry[1] in AUGMENTED_TYPES


def is_one_letter_root(entry) -> bool:
    """True for a verbal analysis whose root is a single letter (`i`, `ṛ`).

    `process()` drops one-letter lemmas on its split path as scanner noise, and
    these two roots are the exception it has to make: without it `tatra eti`
    loses its verb.  The forms table also files `i` and `ṛ` as nouns (the letter
    names), which *are* noise, so the test is the verbal table rather than the
    lemma.
    """
    return is_verbal_entry(entry) and len(entry[0]) == 1


__all__ = [
    "AUGMENTED_TENSES",
    "AUGMENTED_TYPES",
    "NOMINAL_CASES",
    "VERBAL_INVARIABLE_CODES",
    "VERBAL_INVARIABLE_TYPES",
    "NUMBERS",
    "VERBAL_PERSONS",
    "cell_index",
    "cell_tag",
    "is_augmented_verb",
    "is_finite_verb",
    "is_one_letter_root",
    "is_verbal_entry",
    "is_verbal_paradigm",
    "tags_for",
]
