"""Snapshots of `process()` in four modes over a fixed input list, and their diff.

Settings live in benchmarks/analysis-snapshot.json.  Run from the repository
root, naming a run or a diff of that file:

    uv run python scripts/analysis_snapshot.py baseline
    uv run python scripts/analysis_snapshot.py diff-lookup

A run selects its database through PROCESS_SANSKRIT_DB_PATH and keeps the
analysis cache under build/ before the library is imported, calls `process()`
with `cached=False`, and records, per input and mode, what the result was and
which spellings the Heritage morphology answered (`HeritageLookup.tracing`).
A diff splits the changed results into those the Heritage tables answered and
those they did not; the second half must be empty.  See
documentation/heritage-morphology.md, "Measurements".

The classes:

* `SnapshotConfiguration`  the JSON file, validated;
* `SnapshotInputs`         the input list, each input once with its sources;
* `CaseFile`               the lemma-search cases and the rule for `reached`;
* `SegmentationScore`      the held-out gold segments a result's pieces match;
* `ModeProjection`         what a snapshot keeps of one mode's result;
* `AnalysisSnapshot`       takes one snapshot;
* `SnapshotDiff`           compares two.
"""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class SnapshotConfiguration:
    """benchmarks/analysis-snapshot.json, with the paths resolved from the repository root."""

    PATH = ROOT / "benchmarks" / "analysis-snapshot.json"
    MODES = ("roots", "parts", "detailed", "lemmas")

    def __init__(self, data: dict):
        if data.get("schema_version") != 1:
            raise ValueError("unsupported analysis-snapshot schema")
        unknown = set(data["modes"]) - set(self.MODES)
        if unknown:
            raise ValueError(f"unknown modes: {sorted(unknown)}")
        self.data = data
        self.inputs = data["inputs"]
        self.modes = list(data["modes"])
        self.cache_path = ROOT / data["cache_path"]
        self.runs = data["runs"]
        self.diffs = data["diffs"]
        self.examples_per_class = int(data.get("examples_per_class", 12))
        clash = set(self.runs) & set(self.diffs)
        if clash:
            raise ValueError(f"names used for both a run and a diff: {sorted(clash)}")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "SnapshotConfiguration":
        with open(path or cls.PATH, encoding="utf-8") as handle:
            return cls(json.load(handle))

    def path(self, relative: str) -> Path:
        return ROOT / relative

    def run_output(self, name: str) -> Path:
        return self.path(self.runs[name]["output"])


class SnapshotInputs:
    """Every input of the snapshot once, in first-seen order, with the sources it came from."""

    def __init__(self, configuration: SnapshotConfiguration):
        self.configuration = configuration
        self._sources: Dict[str, List[str]] = {}

    def collect(self) -> List[Tuple[str, List[str]]]:
        spec = self.configuration.inputs
        lines = self._yoga_sutra(spec["yoga_sutra"])
        self._add("yoga_sutra_lines", lines)
        self._add("yoga_sutra_words", [word for line in lines for word in line.split()])
        self._add("verbs", spec["verbs"])
        self._add("held_out", self._held_out(spec["held_out"]))
        self._add("benchmark_compounds", self._compounds(spec["benchmark_compounds"]))
        self._add("cases", CaseFile(self.configuration.path(spec["cases"])).words())
        return list(self._sources.items())

    def _add(self, source: str, texts: Iterable[str]) -> None:
        for text in texts:
            text = text.strip()
            if not text:
                continue
            sources = self._sources.setdefault(text, [])
            if source not in sources:
                sources.append(source)

    @staticmethod
    def _yoga_sutra(spec: dict) -> List[str]:
        module = importlib.import_module(spec["module"])
        return [line.strip() for line in getattr(module, spec["attribute"]) if line.strip()]

    @staticmethod
    def _held_out_items(spec: dict) -> List[dict]:
        items = []
        for path in spec["paths"]:
            shown = subprocess.run(
                ["git", "show", f"{spec['git_ref']}:{path}"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            ).stdout
            items.extend(json.loads(shown)["items"])
        return items

    @classmethod
    def _held_out(cls, spec: dict) -> List[str]:
        return [item[spec["field"]] for item in cls._held_out_items(spec)]

    def held_out_gold(self) -> Dict[str, List[str]]:
        """The gold segments of each held-out token."""
        spec = self.configuration.inputs["held_out"]
        return {item[spec["field"]].strip(): item["gold"] for item in self._held_out_items(spec)}

    def _compounds(self, relative: str) -> List[str]:
        with open(self.configuration.path(relative), encoding="utf-8") as handle:
            data = json.load(handle)
        return [item["text"] for items in data["compounds"].values() for item in items]


class CaseFile:
    """benchmarks/lemma-search-cases.json and the rule its description gives for `reached`.

    `expected`: every listed lemma is among the lemmas or the members of the
    word's parts.  `acceptable`: another list that serves as well.  `absent`:
    lemmas that must not be among the lemmas.
    """

    def __init__(self, path: Path):
        with open(path, encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.groups = self.data["groups"]

    def words(self) -> List[str]:
        return [case["word"] for group in self.groups for case in group["cases"]]

    @staticmethod
    def reached(case: dict, items: List[dict]) -> bool:
        lemmas = {lemma for item in items for part in item["parts"] for lemma in part["lemmas"]}
        found = lemmas | {member for item in items for part in item["parts"] for member in part.get("members", [])}
        if any(lemma in lemmas for lemma in case.get("absent", [])):
            return False
        wanted = [case["expected"]] + case.get("acceptable", [])
        return any(set(lemma_set) <= found for lemma_set in wanted)

    def score(self, lemma_results: Dict[str, list]) -> Dict[str, dict]:
        """`reached` per group for the lemma-mode results of the case words."""
        scored = {}
        for group in self.groups:
            cases = {}
            for case in group["cases"]:
                items = lemma_results.get(case["word"])
                cases[case["word"]] = bool(items) and isinstance(items, list) and self.reached(case, items)
            scored[group["id"]] = {
                "reached": sum(cases.values()),
                "of": len(cases),
                "floor_after_huet": group.get("floor_after_huet"),
                "cases": cases,
            }
        return scored


class ModeProjection:
    """What a snapshot keeps of a result: the analysis, without the dictionary payloads."""

    @staticmethod
    def project(mode: str, result):
        if mode == "detailed":
            return [ModeProjection._entry(entry) for entry in result]
        return json.loads(json.dumps(result, ensure_ascii=False))

    @staticmethod
    def _entry(entry):
        if isinstance(entry, list) and len(entry) > 4:
            return json.loads(json.dumps([entry[0], entry[1], entry[2], entry[4]], ensure_ascii=False))
        if isinstance(entry, list):
            return [entry[0]]
        return entry

    @staticmethod
    def pieces(mode: str, projected) -> int:
        """How many pieces a result has, for the fewer/more count of the diff."""
        if mode == "lemmas":
            return sum(len(item["parts"]) for item in projected)
        if isinstance(projected, (list, dict)):
            return len(projected)
        return 0


class SegmentationScore:
    """How many gold segments of the held-out tokens a result's pieces match, before and after.

    The gold is surface segments (`bala` + `utkaṭaḥ`), so the pieces compared
    are surfaces too: the `form` of each lemma-mode part, and the matched
    surface (`entry[4]`) of each run of detailed entries.  Spellings are
    compared with a final `m`/`ṃ` and a final `s`/`r`/`ḥ` folded.
    """

    @staticmethod
    def normal(surface: str) -> str:
        if surface.endswith("ṃ"):
            surface = surface[:-1] + "m"
        if surface[-1:] in ("s", "r"):
            surface = surface[:-1] + "ḥ"
        return surface

    @classmethod
    def pieces(cls, mode: str, projected) -> List[str]:
        if not isinstance(projected, list):
            return []
        if mode == "lemmas":
            return [cls.normal(part["form"]) for item in projected for part in item["parts"]]
        surfaces = []
        for entry in projected:
            surface = entry[3] if isinstance(entry, list) and len(entry) == 4 else (entry[0] if isinstance(entry, list) else entry)
            if not surfaces or surfaces[-1] != surface:
                surfaces.append(surface)
        return [cls.normal(surface) for surface in surfaces if isinstance(surface, str)]

    @classmethod
    def score(cls, mode: str, records: List[dict], gold: Dict[str, List[str]]) -> dict:
        matched = produced = expected = exact = 0
        for record in records:
            segments = gold.get(record["input"])
            if segments is None:
                continue
            found = Counter(cls.pieces(mode, record["modes"].get(mode)))
            wanted = Counter(cls.normal(segment) for segment in segments)
            hits = sum((found & wanted).values())
            matched += hits
            produced += sum(found.values())
            expected += sum(wanted.values())
            exact += found == wanted
        return {
            "precision": round(matched / produced, 4) if produced else 0.0,
            "recall": round(matched / expected, 4) if expected else 0.0,
            "exact_tokens": exact,
            "pieces": produced,
            "gold_segments": expected,
        }


class AnalysisSnapshot:
    """One run of the configuration: every input in every mode, written to the run's output."""

    def __init__(self, configuration: SnapshotConfiguration, name: str):
        self.configuration = configuration
        self.name = name
        self.run = configuration.runs[name]

    def _prepare_environment(self) -> Optional[Path]:
        if "process_sanskrit" in sys.modules:
            raise RuntimeError("the library must not be imported before the snapshot selects its database")
        database = self.run.get("database")
        if database:
            os.environ["PROCESS_SANSKRIT_DB_PATH"] = str(self.configuration.path(database))
        else:
            os.environ.pop("PROCESS_SANSKRIT_DB_PATH", None)
        self.configuration.cache_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["PROCESS_SANSKRIT_CACHE_PATH"] = str(self.configuration.cache_path)
        return self.configuration.path(database) if database else None

    def take(self) -> Path:
        self._prepare_environment()
        from process_sanskrit import process
        from process_sanskrit.functions.lemmaAnalysis import LemmaLexicon, PieceLemmas
        from process_sanskrit.functions.process import preprocess
        from process_sanskrit.functions.wordCascade import WordCascade
        from process_sanskrit.utils.databaseSetup import get_db_path, session_scope

        try:
            from process_sanskrit.functions.heritageLookup import HeritageLookup
        except ImportError:
            HeritageLookup = None

        inputs = SnapshotInputs(self.configuration).collect()
        timing: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        records = []
        started = time.perf_counter()
        for index, (text, sources) in enumerate(inputs):
            record = {"input": text, "sources": sources, "modes": {}, "heritage": {}}
            with session_scope() as session:
                record["stage"] = self._stage(text, preprocess, WordCascade, session)
            for mode in self.configuration.modes:
                ## each input on its own: the per-engine answers lemma mode keeps
                ## are emptied, so that whatever Huet answered for it is traced here
                PieceLemmas.reset()
                LemmaLexicon._members.clear()
                answers = []
                call_started = time.perf_counter()
                try:
                    if HeritageLookup is not None:
                        with HeritageLookup.tracing() as trace:
                            result = process(text, mode=mode, cached=False)
                        answers = trace.as_list()
                    else:
                        result = process(text, mode=mode, cached=False)
                    record["modes"][mode] = ModeProjection.project(mode, result)
                except Exception as error:  # a failure is a result of its own
                    record["modes"][mode] = {"error": repr(error)}
                elapsed = time.perf_counter() - call_started
                for source in sources:
                    timing[source][mode] += elapsed
                record["heritage"][mode] = answers
            records.append(record)
            if (index + 1) % 250 == 0:
                print(f"{index + 1}/{len(inputs)} inputs, {time.perf_counter() - started:.0f} s", flush=True)

        output = self.configuration.run_output(self.name)
        output.parent.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "run": self.name,
            "note": self.run.get("note"),
            "database": str(get_db_path()),
            "heritage_lookup": HeritageLookup is not None,
            "inputs": len(records),
            "seconds": round(time.perf_counter() - started, 1),
            "timing": {source: {mode: round(value, 2) for mode, value in modes.items()} for source, modes in timing.items()},
            "records": records,
        }
        output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"{len(records)} inputs in {snapshot['seconds']} s -> {output}")
        return output

    @staticmethod
    def _stage(text, preprocess, cascade_class, session) -> str:
        """The single-word cascade stage of a one-word input, or `text` for several words."""
        cleaned = preprocess(text)
        if not cleaned or " " in cleaned or any(mark in cleaned for mark in "-+*_%"):
            return "text"
        cascade = cascade_class(session=session, memo={})
        words = cascade.read_double_j(cleaned).split()
        if len(words) != 1:
            return "text"
        stage = cascade.resolve(words[0]).stage
        return "split" if stage == "unresolved" else stage


class SnapshotDiff:
    """Two snapshots compared, by mode, with every change accounted for."""

    def __init__(self, configuration: SnapshotConfiguration, name: str):
        self.configuration = configuration
        self.name = name
        self.spec = configuration.diffs[name]

    def _load(self, run: str) -> dict:
        with open(self.configuration.run_output(run), encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _verb_roots(database: str) -> set:
        """Every root the verb table files a paradigm under."""
        from process_sanskrit.functions.SQLiteFind import paradigm_headword

        connection = sqlite3.connect(f"{Path(database).as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            return {paradigm_headword(stem, refs) for stem, refs in connection.execute("SELECT stem, refs FROM vlgtab1")}
        finally:
            connection.close()

    @staticmethod
    def _kinds(answers: list) -> str:
        kinds = sorted({kind for answer in answers for kind in answer["kinds"]})
        return "+".join(kinds) or "none"

    @staticmethod
    def _word_spellings(text: str) -> set:
        """The word and every spelling its own retries try: final sandhi, pausa, the
        `variableSandhi` and `-āv` variants, the other `sam-` spelling, the anusvāra."""
        from process_sanskrit.utils.heritageTables import HeritageSpelling
        from process_sanskrit.utils.lexicalResources import (
            FINAL_AU_SPELLING, other_sam_spelling, read_final_sandhi, variableSandhi,
        )

        spellings = {text, read_final_sandhi(text), HeritageSpelling.pausa(text), other_sam_spelling(text)}
        spellings.update(text[:-1] + sound for sound in variableSandhi.get(text[-1:], ()))
        written, sound = FINAL_AU_SPELLING
        if text.endswith(written):
            spellings.add(text[: -len(written)] + sound)
        for spelling in list(spellings):
            if spelling:
                spellings.update(HeritageSpelling.anusvara_spellings(spelling))
                spellings.add(spelling.replace("ṅ", "ṃ"))
        spellings.discard(None)
        return spellings

    @classmethod
    def _retry_answer(cls, text: str, answers: list) -> Optional[str]:
        """A spelling Huet answered at the level of the word: the word itself, one of its own
        retry spellings, or a deeper variant of them (the same but for the last two letters).

        Asked of a word the current tables resolved before, such an answer came ahead of
        the retry that resolved it (`ahaṅkāraḥ`, `japas`).  A stripped remainder is no retry.
        """
        family = cls._word_spellings(text)
        for answer in answers:
            spelling = answer["word"]
            if answer.get("hit") or (spelling != text and text.endswith(spelling)):
                continue
            ## a root link or `-tas` members is a lemma read in lemma mode, not a reading of the word
            if set(answer["kinds"]) <= {"root", "tas-members"}:
                continue
            if spelling in family or (len(text) > 2 and spelling[: len(text) - 2] == text[: len(text) - 2]):
                return spelling
        return None

    @staticmethod
    def _lemma_roots(items, roots: set) -> set:
        return {lemma for item in items or [] if isinstance(item, dict) for part in item["parts"] for lemma in part["lemmas"] if lemma in roots}

    @staticmethod
    def _flat_roots(projected, roots: set) -> set:
        found = set()
        for value in projected if isinstance(projected, list) else []:
            for lemma in value if isinstance(value, list) else [value]:
                if isinstance(lemma, str) and lemma in roots:
                    found.add(lemma)
        return found

    def compare(self) -> Path:
        before, after = self._load(self.spec["before"]), self._load(self.spec["after"])
        after_by_input = {record["input"]: record for record in after["records"]}
        roots = self._verb_roots(before["database"])
        limit = self.configuration.examples_per_class
        modes = self.configuration.modes

        changed = Counter()
        with_huet: Dict[str, Counter] = {mode: Counter() for mode in modes}
        with_huet_examples: Dict[str, Dict[str, list]] = {mode: defaultdict(list) for mode in modes}
        without_huet: Dict[str, list] = {mode: [] for mode in modes}
        pieces: Dict[str, Counter] = {mode: Counter() for mode in modes}
        retries: List[dict] = []
        lost_roots: List[dict] = []
        missing = []

        for record in before["records"]:
            text = record["input"]
            other = after_by_input.get(text)
            if other is None:
                missing.append(text)
                continue
            for mode in modes:
                old, new = record["modes"].get(mode), other["modes"].get(mode)
                if old == new:
                    continue
                changed[mode] += 1
                answers = other["heritage"].get(mode, [])
                example = {"input": text, "stage_before": record["stage"], "stage_after": other["stage"], "before": old, "after": new}
                if answers:
                    key = f"{record['stage']} / {self._kinds(answers)}"
                    with_huet[mode][key] += 1
                    if len(with_huet_examples[mode][key]) < limit:
                        with_huet_examples[mode][key].append(dict(example, heritage=answers))
                    retry = self._retry_answer(text, answers)
                    if retry and record["stage"] == "morphology":
                        retries.append(dict(example, mode=mode, retry=retry))
                else:
                    without_huet[mode].append(example)
                if isinstance(old, (list, dict)) and isinstance(new, (list, dict)):
                    old_pieces, new_pieces = ModeProjection.pieces(mode, old), ModeProjection.pieces(mode, new)
                    pieces[mode]["fewer" if new_pieces < old_pieces else "more" if new_pieces > old_pieces else "same"] += 1
                if mode in ("lemmas", "roots"):
                    reader = self._lemma_roots if mode == "lemmas" else self._flat_roots
                    lost = reader(old, roots) - reader(new, roots)
                    if lost:
                        lost_roots.append(dict(example, mode=mode, lost=sorted(lost), heritage=answers))

        cases = CaseFile(self.configuration.path(self.configuration.inputs["cases"]))
        case_scores = {
            label: cases.score({record["input"]: record["modes"].get("lemmas") for record in snapshot["records"]})
            for label, snapshot in (("before", before), ("after", after))
        }
        gold = SnapshotInputs(self.configuration).held_out_gold()
        segmentation = {
            mode: {label: SegmentationScore.score(mode, snapshot["records"], gold)
                   for label, snapshot in (("before", before), ("after", after))}
            for mode in ("lemmas", "detailed") if mode in modes
        }
        report = {
            "segmentation_held_out": segmentation,
            "before": {key: before[key] for key in ("run", "database", "inputs", "seconds", "timing")},
            "after": {key: after[key] for key in ("run", "database", "inputs", "seconds", "timing")},
            "missing_inputs": missing,
            "changed": dict(changed),
            "changed_with_heritage": {mode: dict(counter.most_common()) for mode, counter in with_huet.items()},
            "changed_with_heritage_examples": {mode: dict(examples) for mode, examples in with_huet_examples.items()},
            "changed_without_heritage": without_huet,
            "pieces": {mode: dict(counter) for mode, counter in pieces.items()},
            "retry_preempted_candidates": retries,
            "lost_verb_roots": lost_roots,
            "cases": {
                group: {
                    "before": case_scores["before"][group]["reached"],
                    "after": case_scores["after"][group]["reached"],
                    "of": case_scores["after"][group]["of"],
                    "floor_after_huet": case_scores["after"][group]["floor_after_huet"],
                    "gained": [word for word, ok in case_scores["after"][group]["cases"].items() if ok and not case_scores["before"][group]["cases"][word]],
                    "lost": [word for word, ok in case_scores["after"][group]["cases"].items() if not ok and case_scores["before"][group]["cases"][word]],
                }
                for group in case_scores["after"]
            },
        }
        output = self.configuration.path(self.spec["report"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        self.configuration.path(self.spec["summary"]).write_text(self._summary(report), encoding="utf-8")
        print(self._summary(report))
        return output

    @staticmethod
    def _summary(report: dict) -> str:
        lines = [f"# {report['before']['run']} -> {report['after']['run']}", ""]
        lines.append(f"Inputs: {report['before']['inputs']} before, {report['after']['inputs']} after; missing {len(report['missing_inputs'])}.")
        lines.append(f"Seconds: {report['before']['seconds']} before, {report['after']['seconds']} after.")
        lines.append("")
        lines.append("| Mode | Changed | With Heritage | Without Heritage | Fewer / same / more pieces |")
        lines.append("|---|---:|---:|---:|---|")
        for mode, count in report["changed"].items():
            with_count = sum(report["changed_with_heritage"][mode].values())
            pieces = report["pieces"][mode]
            lines.append(
                f"| {mode} | {count} | {with_count} | {len(report['changed_without_heritage'][mode])} | "
                f"{pieces.get('fewer', 0)} / {pieces.get('same', 0)} / {pieces.get('more', 0)} |"
            )
        lines.append("")
        for mode, classes in report["changed_with_heritage"].items():
            if classes:
                lines.append(f"## {mode}: changed with Heritage, by stage before / reading kind")
                lines.extend(f"- {key}: {count}" for key, count in classes.items())
                lines.append("")
        lines.append("Held-out segmentation (gold surface segments matched):")
        for mode, scores in report["segmentation_held_out"].items():
            lines.append(
                f"- {mode}: precision {scores['before']['precision']} -> {scores['after']['precision']}, "
                f"recall {scores['before']['recall']} -> {scores['after']['recall']}, "
                f"exact tokens {scores['before']['exact_tokens']} -> {scores['after']['exact_tokens']}"
            )
        lines.append("")
        candidates = report["retry_preempted_candidates"]
        lines.append(
            f"Huet ahead of a retry, words the current tables resolved before: {len({c['input'] for c in candidates})} "
            f"({', '.join(sorted({c['input'] for c in candidates})[:20])})"
        )
        lines.append(f"Lost verb roots: {len(report['lost_verb_roots'])}")
        lines.append("")
        lines.append("| Case group | Before | After | Of | Floor |")
        lines.append("|---|---:|---:|---:|---:|")
        for group, scores in report["cases"].items():
            lines.append(f"| {group} | {scores['before']} | {scores['after']} | {scores['of']} | {scores['floor_after_huet'] or ''} |")
        lines.append("")
        before_lines = report["before"]["timing"].get("yoga_sutra_lines", {})
        after_lines = report["after"]["timing"].get("yoga_sutra_lines", {})
        lines.append("Timing (seconds, Yoga Sutra lines): " + ", ".join(
            f"{mode} {before_lines.get(mode, 0)} -> {after_lines.get(mode, 0)}" for mode in before_lines
        ))
        return "\n".join(lines) + "\n"


def main(arguments: List[str]) -> None:
    configuration = SnapshotConfiguration.load()
    if len(arguments) != 1 or arguments[0] not in {**configuration.runs, **configuration.diffs}:
        names = ", ".join(sorted({**configuration.runs, **configuration.diffs}))
        raise SystemExit(f"usage: uv run python scripts/analysis_snapshot.py <name>; names: {names}")
    name = arguments[0]
    if name in configuration.runs:
        AnalysisSnapshot(configuration, name).take()
    else:
        SnapshotDiff(configuration, name).compare()


if __name__ == "__main__":
    main(sys.argv[1:])
