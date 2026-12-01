"""Gérard Huet's morphology XML, read one line at a time.

The Sanskrit Heritage platform publishes its generated morphology as
`SL_morph.xml.gz` (SLP1): one `<f form="...">` line per form and generating
stem, holding every reading of that form under that stem, then the stem
(`<s stem="kf#1"/>`, homonym index after `#`).  © Gérard Huet, LGPLLR; see
documentation/heritage-morphology.md for the source, its licence and the import.

The DTD published beside the file is older than the data (`fut2` and the `gn`
attribute of `aor` and `inj` are not declared), so nothing is validated
against it.  The reader pins the inventory observed in the release it was
written for and raises `HeritageInventoryError` on anything else: a new element
must be looked at before it is imported.

* `HeritageReading`         one reading of one form, with its paradigm and cell;
* `HeritageSource`          the file: checksum, line kinds, readings;
* `HeritageSourceReport`    what a pass over the file counted.

How the forms are spelled once in the tables (pausa, the class nasal, the
lookup keys) is `HeritageSpelling`, in `utils/heritageTables.py`: the runtime
reads it, and `import process_sanskrit` does not load this module.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

from indic_transliteration import sanscript

from process_sanskrit.utils.paradigm import cell_index


class HeritageInventoryError(ValueError):
    """The file holds an element, attribute or line the reader was not written for."""


class HeritageChecksumError(ValueError):
    """The file is not the release the import is pinned to."""


@dataclass(frozen=True)
class HeritageReading:
    """One reading of one form under one stem, as the file gives it.

    `form` and `stem` are SLP1, `stem` without its homonym index, which is
    `homonym` (0 when the file gives none).  `kind` is the element the reading
    is filed under: `na` nominal, `pa` participle, `v` finite verb, `vu`
    infinitive or absolutive, `uf` indeclinable, `iic`/`iiv` compound-initial.
    """

    line: int
    form: str
    stem: str
    homonym: int
    kind: str
    case: Optional[str] = None
    number: Optional[str] = None
    gender: Optional[str] = None
    person: Optional[str] = None
    conjugation: Optional[str] = None
    system: Optional[str] = None
    gana: Optional[int] = None
    mood: Optional[str] = None
    tense: Optional[str] = None
    voice: Optional[str] = None
    participle: Optional[str] = None
    invariable: Optional[str] = None

    ## cell order of the stored tables (utils/paradigm.py): eight cases, then
    ## three persons in the order CSL stores them, by three numbers, read across
    CASES = ("nom", "acc", "ins", "dat", "abl", "gen", "loc", "voc")
    PERSONS = ("trd", "snd", "fst")
    NUMBERS = ("sg", "du", "pl")
    GENDERS = {"mas": "m", "neu": "n", "fem": "f", "dei": "x"}

    @property
    def paradigm(self) -> str:
        """The table the reading belongs to: `n.m`, `p.prim.ppr.para.1.m`, `v.ca.prs.op.para`, `u.prim.abs`."""
        if self.kind == "na":
            return f"n.{self.GENDERS[self.gender]}"
        if self.kind == "pa":
            parts = ["p", self.conjugation, self.participle]
            if self.voice:
                parts.append(self.voice)
            if self.gana is not None:
                parts.append(str(self.gana))
            parts.append(self.GENDERS[self.gender])
            return ".".join(parts)
        if self.kind == "v":
            parts = ["v", self.conjugation, self.system]
            if self.system == "tp":
                parts.append(self.tense)
                if self.gana is not None:
                    parts.append(str(self.gana))
            else:
                if self.gana is not None:
                    parts.append(str(self.gana))
                parts.append(self.mood)
            if self.voice:
                parts.append(self.voice)
            return ".".join(parts)
        if self.kind == "vu":
            return f"u.{self.conjugation}.{self.invariable}"
        if self.kind == "uf":
            return f"i.{self.invariable or 'none'}"
        return f"c.{self.kind}"

    @property
    def cell(self) -> Optional[int]:
        """The index of the reading's cell in its table; None for an invariable form."""
        if self.kind in ("na", "pa"):
            return cell_index(self.case, self.number, rows=self.CASES, numbers=self.NUMBERS)
        if self.kind == "v":
            return cell_index(self.person, self.number, rows=self.PERSONS, numbers=self.NUMBERS)
        return None


@dataclass
class HeritageSourceReport:
    """What one pass over the file counted."""

    lines: int = 0
    preverbs: int = 0
    header_lines: int = 0
    skipped_hiatus: int = 0
    readings: Counter = field(default_factory=Counter)


_Node = Tuple[str, dict, list]


class HeritageSource:
    """The XML file: its checksum, its line kinds, and the readings it holds."""

    LINE = re.compile(r'<f form="([^"<>]+)">(.*)<s stem="([^"<>]+)"/></f>')
    PREVERB = re.compile(r'<pv form="[^"<>]+"/>')
    HEADER = ("<?xml ", "<!DOCTYPE forms ", "<!-- Header", "<meta ")
    TAG = re.compile(r'<(/?)([a-z0-9]+)((?: [a-z]+="[^"]*")*)\s*(/?)>')
    ATTRIBUTE = re.compile(r' ([a-z]+)="([^"]*)"')

    ## the inventory of the 2026-09-30 release
    KINDS = ("na", "pa", "v", "vu", "uf", "iic", "iiv")
    CONJUGATIONS = frozenset({"prim", "ca", "des", "int"})
    MOODS = frozenset({"pr", "ip", "op", "im"})
    TENSES = frozenset({"fut", "fut2", "prf", "ben", "aor", "inj", "cnd", "subj"})
    CLASSED = frozenset({"prs", "ppr", "aor", "inj"})
    VOICES = frozenset({"para", "atma"})
    TENSE_VOICES = frozenset({"para", "atma", "pass"})
    PARTICIPLES_WITH_VOICE = frozenset({"ppr", "pfut", "ppft"})
    BARE_PARTICIPLES = frozenset({"ppp", "ppa", "pprp"})
    GERUNDIVES = frozenset({"tav", "gya", "iya"})
    INVARIABLES = frozenset({"inf", "abs"})
    INDECLINABLES = frozenset({"tasil", "ind", "prep"})
    GANAS = frozenset(range(1, 12))
    HIATUS = "_"

    def __init__(self, path: Union[str, Path], sha256: Optional[str] = None):
        self.path = Path(path)
        self.sha256 = sha256
        self.report = HeritageSourceReport()
        #: the SHA-256 `verify` found, once it has run: the file is hashed once
        self.verified: Optional[str] = None

    @staticmethod
    def iast(slp1: str) -> str:
        """A form or stem of the file, SLP1, in the IAST of the tables (`gacCan` -> `gacchan`)."""
        return sanscript.transliterate(slp1, sanscript.SLP1, sanscript.IAST)

    def verify(self) -> str:
        """The file's SHA-256; raises `HeritageChecksumError` when it is not the pinned one."""
        digest = hashlib.sha256()
        with open(self.path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        found = digest.hexdigest()
        if self.sha256 is not None and found != self.sha256:
            raise HeritageChecksumError(
                f"{self.path} has SHA-256 {found}, not the pinned {self.sha256}"
            )
        self.verified = found
        return found

    def readings(self) -> Iterator[HeritageReading]:
        """Every reading of every `<f>` line, in file order, the checksum checked first.

        A source `verify` has already checked (the build does, before it
        copies the database) is not hashed again.
        """
        if self.verified is None:
            self.verify()
        self.report = HeritageSourceReport()
        in_forms = False
        closed = False
        with gzip.open(self.path, "rt", encoding="utf-8") as handle:
            for number, raw in enumerate(handle, start=1):
                line = raw.rstrip("\n")
                if not line:
                    continue
                if closed:
                    raise HeritageInventoryError(f"line {number}: text after </forms>")
                if not in_forms:
                    if line == "<forms>":
                        in_forms = True
                    elif line.startswith(self.HEADER):
                        self.report.header_lines += 1
                    else:
                        raise HeritageInventoryError(f"line {number}: unexpected header {line[:60]!r}")
                    continue
                if line == "</forms>":
                    closed = True
                    continue
                if self.PREVERB.fullmatch(line):
                    self.report.preverbs += 1
                    continue
                match = self.LINE.fullmatch(line)
                if match is None:
                    raise HeritageInventoryError(f"line {number}: unexpected line {line[:60]!r}")
                self.report.lines += 1
                form, body, stem = match.groups()
                if self.HIATUS in form:
                    self.report.skipped_hiatus += 1
                    continue
                name, _, homonym = stem.partition("#")
                for node in self._nodes(body, number):
                    reading = self._reading(node, number, form, name, int(homonym) if homonym else 0)
                    self.report.readings[reading.kind] += 1
                    yield reading
        if not closed:
            raise HeritageInventoryError(f"{self.path}: no closing </forms>")

    def _nodes(self, body: str, number: int) -> List[_Node]:
        """The top-level elements of a line's body, as (name, attributes, children)."""
        roots: List[_Node] = []
        stack: List[_Node] = []
        position = 0
        for tag in self.TAG.finditer(body):
            if tag.start() != position:
                raise HeritageInventoryError(f"line {number}: text between elements")
            position = tag.end()
            closing, name, attributes, self_closing = tag.groups()
            if closing:
                if not stack or stack[-1][0] != name or attributes:
                    raise HeritageInventoryError(f"line {number}: unbalanced </{name}>")
                stack.pop()
                continue
            node = (name, dict(self.ATTRIBUTE.findall(attributes)), [])
            (stack[-1][2] if stack else roots).append(node)
            if not self_closing:
                stack.append(node)
        if stack or position != len(body):
            raise HeritageInventoryError(f"line {number}: unbalanced elements")
        return roots

    ## --- one reading, checked against the inventory -------------------------

    def _fail(self, number: int, what: str):
        raise HeritageInventoryError(f"line {number}: {what}")

    def _leaf(self, node: _Node, allowed, number: int, *, attributes=()) -> str:
        name, attrs, children = node
        if name not in allowed or children:
            self._fail(number, f"unexpected <{name}>")
        if set(attrs) - set(attributes):
            self._fail(number, f"unexpected attribute on <{name}>: {sorted(attrs)}")
        return name

    def _children(self, node: _Node, names: Tuple[str, ...], number: int) -> List[_Node]:
        name, attrs, children = node
        if attrs or tuple(child[0] for child in children) != names:
            self._fail(number, f"<{name}> holds {[child[0] for child in children]}, not {list(names)}")
        return children

    def _gana(self, node: _Node, number: int) -> Optional[int]:
        name, attrs, _ = node
        if "gn" not in attrs:
            return None
        if name not in self.CLASSED or not attrs["gn"].isdigit() or int(attrs["gn"]) not in self.GANAS:
            self._fail(number, f"unexpected gn={attrs['gn']!r} on <{name}>")
        return int(attrs["gn"])

    def _single(self, node: _Node, number: int) -> _Node:
        name, attrs, children = node
        if attrs or len(children) != 1:
            self._fail(number, f"<{name}> must hold one element")
        return children[0]

    def _cell(self, node: _Node, number: int) -> dict:
        case, count, gender = (child[0] for child in node[2]) if len(node[2]) == 3 else (None,) * 3
        if node[1] or case not in HeritageReading.CASES or count not in HeritageReading.NUMBERS \
                or gender not in HeritageReading.GENDERS or any(child[2] or child[1] for child in node[2]):
            self._fail(number, "a nominal reading must be case, number, gender")
        return {"case": case, "number": count, "gender": gender}

    def _conjugation(self, node: _Node, number: int) -> str:
        return self._leaf(self._single(node, number), self.CONJUGATIONS, number)

    def _reading(self, node: _Node, number: int, form: str, stem: str, homonym: int) -> HeritageReading:
        kind = node[0]
        base = {"line": number, "form": form, "stem": stem, "homonym": homonym, "kind": kind}
        if kind == "na":
            return HeritageReading(**base, **self._cell(node, number))
        if kind == "pa":
            nominal, derivation = self._children(node, ("na", "kr"), number)
            conjugation, participle_group = self._children(derivation, ("cj", "no"), number)
            participle = self._single(participle_group, number)
            name, _, inner = participle
            if name in self.PARTICIPLES_WITH_VOICE:
                voice = self._leaf(self._single((name, {}, inner), number), self.VOICES, number)
            elif name == "pfutp":
                voice = self._leaf(self._single((name, {}, inner), number), self.GERUNDIVES, number)
            elif name in self.BARE_PARTICIPLES:
                self._leaf(participle, self.BARE_PARTICIPLES, number)
                voice = None
            else:
                self._fail(number, f"unexpected participle <{name}>")
            if set(participle[1]) - {"gn"}:
                self._fail(number, f"unexpected attribute on <{name}>")
            return HeritageReading(
                **base, **self._cell(nominal, number),
                conjugation=self._conjugation(conjugation, number),
                participle=name, voice=voice, gana=self._gana(participle, number),
            )
        if kind == "v":
            conjugation, system_group, person_number = self._children(node, ("cj", "sys", "np"), number)
            system = self._single(system_group, number)
            name = system[0]
            fields = {"system": name}
            if name == "prs":
                if set(system[1]) - {"gn"} or len(system[2]) != 2 or system[2][0][0] != "md":
                    self._fail(number, "<prs> must hold a mood and a voice")
                mood, voice = system[2]
                fields.update(mood=self._leaf(self._single(mood, number), self.MOODS, number),
                              voice=self._leaf(voice, self.VOICES, number), gana=self._gana(system, number))
            elif name == "pas":
                (mood,) = self._children(system, ("md",), number)
                fields["mood"] = self._leaf(self._single(mood, number), self.MOODS, number)
            elif name == "tp":
                if system[1] or len(system[2]) != 2:
                    self._fail(number, "<tp> must hold a tense and a voice")
                tense, voice = system[2]
                fields.update(tense=self._leaf(tense, self.TENSES, number, attributes=("gn",)),
                              voice=self._leaf(voice, self.TENSE_VOICES, number), gana=self._gana(tense, number))
            else:
                self._fail(number, f"unexpected system <{name}>")
            if len(person_number[2]) != 2 or person_number[1]:
                self._fail(number, "<np> must hold a number and a person")
            count = self._leaf(person_number[2][0], HeritageReading.NUMBERS, number)
            person = self._leaf(person_number[2][1], HeritageReading.PERSONS, number)
            return HeritageReading(**base, conjugation=self._conjugation(conjugation, number),
                                   number=count, person=person, **fields)
        if kind == "vu":
            conjugation, invariable = self._children(node, ("cj", "iv"), number)
            return HeritageReading(
                **base, conjugation=self._conjugation(conjugation, number),
                invariable=self._leaf(self._single(invariable, number), self.INVARIABLES, number),
            )
        if kind == "uf":
            if node[1] or len(node[2]) > 1:
                self._fail(number, "<uf> holds at most one element")
            invariable = self._leaf(node[2][0], self.INDECLINABLES, number) if node[2] else None
            return HeritageReading(**base, invariable=invariable)
        if kind in ("iic", "iiv"):
            self._leaf(node, (kind,), number)
            return HeritageReading(**base)
        self._fail(number, f"unexpected reading <{kind}>")


__all__ = [
    "HeritageChecksumError",
    "HeritageInventoryError",
    "HeritageReading",
    "HeritageSource",
    "HeritageSourceReport",
]
