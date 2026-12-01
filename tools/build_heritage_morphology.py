"""Import Huet's morphology XML into the `heritage_*` tables of a copy of the lexicon.

Settings live in tools/heritage_morphology.json: the source file and its pinned
SHA-256, the database to copy and the one to publish, the reviewed override and
exclusion files, and the report directory.  Run from the repository root:

    uv run python tools/build_heritage_morphology.py

The build runs on a staged sibling of the target and is published with one
atomic rename; a failed build leaves the target untouched.  It reads the XML
once (about 1.3 million lines) and needs roughly twice the database size in
free disk while it runs.  See documentation/heritage-morphology.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from process_sanskrit.utils.heritageBuilder import (  # noqa: E402
    HeritageBuildConfiguration,
    HeritageMorphologyBuilder,
)

CONFIGURATION = ROOT / "tools" / "heritage_morphology.json"


def main() -> None:
    configuration = HeritageBuildConfiguration.load(CONFIGURATION, root=ROOT)
    report = HeritageMorphologyBuilder(configuration).build()
    summary = {
        key: report[key]
        for key in ("database", "lines", "distinct_forms", "forms_rows", "paradigms", "skipped_hiatus",
                    "dropped_ta_rows", "hits", "seconds", "database_bytes_before", "database_bytes_after",
                    "peak_memory_bytes")
    }
    summary["linked_participles"] = f"{report['links']['linked']} of {report['links']['participle_stems']}"
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"Reports: {configuration.reports}")


if __name__ == "__main__":
    main()
