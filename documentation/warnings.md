# Warnings and logging

Importing `process_sanskrit` installs no warning filter. A warning the library
raises reaches the caller under the caller's own filters.

## Before

`process_sanskrit/__init__.py` called

```python
warnings.filterwarnings('ignore', category=UserWarning, module='sqlalchemy')
warnings.filterwarnings('ignore')
```

The second line silenced every warning in the caller's process from the
moment it imported the package: the library's own, other libraries', and the
caller's. It came from the time of `sanskrit_parser` (commit 75f63ea, "removed
warnings from sanskrit_parser"), whose `Parser.split` warns "No splits found.
Please check the input to ensure there are no typos." on every input it cannot
cut, and the pipeline hands it many such pieces. With the filter, the
`RuntimeWarning` for a database without current Heritage tables
([heritage-morphology.md](heritage-morphology.md), rule 7) reached nobody.

## Now

- **No filter.** Both lines are gone. No SQLAlchemy warning was seen without
  the first one, in the full test suite or in the `ch` measurements of
  [initial-ch.md](initial-ch.md) (about 1,700 `process()` calls in `roots`
  and lemma mode, many of them on the split path).
- **The pipeline calls the splitter quietly.** `Parser._split_or_none`
  (`splitter/api.py`) is `Parser.split` without the no-split warning, and
  `analyze_sandhi` (`functions/sandhiSplitter.py`) uses it, since it handles
  `None` itself. `Parser.split` keeps the warning, `Parser.NO_SPLIT_WARNING`,
  for a direct user of the facade: its constructor and `split()` signatures
  and its warning are pinned in `tests/test_splitter_backends.py`.
- **Logging is unchanged.** The splitter's logger (`process_sanskrit.splitter`)
  and SQLAlchemy's are set to `CRITICAL` at import, because the splitter logs
  every sandhi rule it tries at `DEBUG`. The root logger is not touched.

A caller who does not want the Heritage warning filters it in their own code:

```python
import warnings
warnings.filterwarnings("ignore", message="The lexicon database has no Heritage",
                        category=RuntimeWarning)
```

`suppress_all_output()` still redirects stdout and stderr, which also hides a
warning printed inside the block.

Pinned by `tests/test_package_warnings.py`: a fresh interpreter that imports
the package still shows a warning, the quiet call returns `None` without one,
the public call warns, both return the same splits, and `analyze_sandhi` on an
uncuttable input raises none.

## Known wart

The Heritage warning is reported at `utils/engineCache.py:47` (its
`stacklevel=2` points at the cache that loads the tables), not at the caller's
line. The message itself is complete.
