# Database setup: `update-ps-database` and `process_sanskrit.update_database()`

The lexicon (`SQliteDB.sqlite`, 150 MB compressed, 583 MB on disk) is not part
of the wheel. It is installed by an explicit step that exists in two equivalent
forms, both backed by `process_sanskrit/setup/updateDB.py`:

```bash
update-ps-database                      # shell; exits 1 on failure
```

```python
import process_sanskrit
process_sanskrit.update_database()      # returns the Path of the ready database
```

The console script is `main()`, a thin wrapper that prints a
`DatabaseUpdateError` to stderr and exits 1; everything else lives in
`update_database()`, and `main()` is the only place in the module that turns a
failure into console output.

## What `update_database()` does

| `PROCESS_SANSKRIT_DB_PATH` | Behaviour |
| --- | --- |
| unset | Downloads the release asset into the installed package's `resources/` if `SQliteDB.sqlite` is missing, then verifies the derived `word_list` index and rebuilds it only if stale. An installed database without current Heritage morphology tables is replaced only when the release asset is known to carry them (`RELEASE_HERITAGE_IMPORTER_VERSION`); the replacement is downloaded into staging and renamed only if it does carry them, otherwise the installed file is kept and the call raises. Since `v1.0.3` the asset carries them (`RELEASE_HERITAGE_IMPORTER_VERSION = 2`; up to `v1.0.2` it carried none), so an install without them, or with an older importer version, is replaced by one download, and a later run downloads nothing. While the asset carries none, or tables of another importer version, nothing is downloaded, the index check runs as before and a notice says which: "carries none", or "carries Heritage tables of importer version N, not M". An installed, up-to-date database returns at once, so repeating the call is cheap. |
| set to an existing file | Never downloads. **Always** rebuilds that file's `word_list` index on a sibling copy and atomically swaps it in (see `database-location.md`). That is a full copy of the lexicon every time, so run it once when the database is provisioned, not on every start-up. Heritage tables of another importer version raise `DatabaseUpdateError` with the remedy (rebuild them with `tools/build_heritage_morphology.py`, or unset the variable), checked **before** the index rebuild, so a refused file is not copied; a database without any is accepted with a notice, and the library reads it as it always did. |
| set to a missing file | Raises `DatabaseUpdateError`. There is no fallback to the packaged database. |

"Current" Heritage tables are the five `heritage_*` tables with the importer
version the library reads (`HeritageSchema.IMPORTER_VERSION`,
`utils/heritageTables.py`, the one check of an installed database's state);
see [heritage-morphology.md](heritage-morphology.md). They are built from
Huet's XML by the release process, never on a user's machine, so a packaged
database can only get them from a release asset that carries them.
`RELEASE_HERITAGE_IMPORTER_VERSION`, beside `RELEASE_TAG` in
`setup/updateDB.py`, records which importer version that asset carries, `None`
while it carries none. A fresh install and an existing one follow the same
rule: the download is checked for the tables exactly when the constant says
the asset carries them, and an existing install is replaced only then. So no
run downloads the same asset again, and a second run after a replacement
downloads nothing.

The path comes from `resourcePaths.get_database_path()`, the same resolver the
query engine and the dictionary-reference layer use, and the release asset name
is derived from `resourcePaths.DATABASE_FILENAME`, so the updater cannot
install to one place, or under one name, while queries read another.

### Errors

Every failure raises `process_sanskrit.DatabaseUpdateError` (a `RuntimeError`)
whose message quotes the underlying error and whose `__cause__` is that error:
a `requests` exception for a failed request, `OSError`/`EOFError` for a bad
archive or a full disk, `sqlite3.Error` for a file that is not a lexicon or a
rebuild that failed `PRAGMA quick_check`. The helpers `download_and_unzip` and
`ensure_word_list_index` raise the same type rather than printing and returning
a flag, so a caller that silenced stdout still learns what went wrong. The
updater never raises `DatabaseNotFoundError`; that one belongs to the query
path.

Progress and status are printed to stdout, as they are for the shell command.
Wrap the call in `process_sanskrit.suppress_all_output()` to silence it.

## No partial files, ever

Every file the updater produces is staged next to its destination and published
with a single `os.replace`, so a reader sees either the previous file or the
complete new one. The helpers live in `process_sanskrit/utils/atomicFiles.py`:

- `scratch_file(directory, prefix=, suffix=)` yields a `mkstemp` sibling and
  removes it in `finally`, so a `KeyboardInterrupt` during the unpack leaves
  nothing behind either.
- `atomic_replacement(destination, suffix=)` yields a scratch file that, if the
  block completes, takes the destination's mode and owner, is fsynced, renamed
  onto the destination, and has the directory entry fsynced. Every handle on
  the staging file must be closed before the block ends, or the rename fails on
  Windows.

Both the download and the index rebuild use `atomic_replacement`. Staging names
during a run, all in the destination's directory:

- `.SQliteDB.sqlite.gz.<random>.part` — the archive as it streams in
- `.SQliteDB.sqlite.<random>.downloading` — the decompressed database
- `.SQliteDB.sqlite.<random>.updating` — the copy being re-indexed

Two further guards close the gaps the rename alone cannot:

- **Short reads are rejected.** A body shorter than the announced
  `Content-Length` is a failure even when it decompresses cleanly. urllib3 1.x
  does not enforce the header, and a stream cut at a gzip member boundary would
  otherwise install silently. The check is skipped when the response carries a
  `Content-Encoding`, because the header then counts wire bytes while
  `iter_content` yields decoded ones; a gzipping proxy must not turn a complete
  download into an error.
- **File mode is deliberate.** `mkstemp` creates 0600 files. A replacement
  keeps the mode (and, when permitted, the owner) the file already had; a
  brand-new download gets the umask default, so a lexicon downloaded as root
  during an image build stays readable by the unprivileged runtime user.

### Leftovers from older releases

Releases before this one decompressed straight onto the final path. A run
interrupted mid-unpack left a truncated `SQliteDB.sqlite` that the "already
installed" check then accepted forever, and the next run failed inside the
index check with a confusing SQLite error. The updater cannot tell such a file
from a healthy one without a full integrity scan, so it does not try; instead
the error raised on the packaged path keeps the SQLite cause and adds that the
file should be deleted and the update run again.

## Why the library does not download on first use

`process()` raises `DatabaseNotFoundError` when the database is missing rather
than fetching it. This is deliberate:

- The engine is built lazily per process, and the Sanskrit Voyager backend runs
  several workers. A first-request download would have every worker fetch and
  unpack the same file at once.
- `site-packages` is often read-only (system Python, non-root containers, Nix).
  Failing once at install time, in a command run with the right permissions, is
  better than failing inside the first query.
- A caller who silences the library's output (`suppress_all_output()`, or
  their own warning filters, see [warnings.md](warnings.md)) would get a
  hidden multi-minute network stall inside a library call: the wrong default.
- CI runs the database-free suites on purpose.

NLTK and spaCy make the same choice. Every "database not found" error therefore
ends with the shared `DATABASE_SETUP_HINT` from `utils/resourcePaths.py`, which
names both the shell command and the Python function. The three "index is
stale" warnings keep their shorter `update-ps-database` wording on purpose.

## Import cost

The package root now imports `updateDB`, so `requests` is imported lazily inside
the download function. `import process_sanskrit` must not load the HTTP stack;
the `LibraryEntryPointTests` class in `tests/test_update_database.py` pins that
in a fresh interpreter.

## Tests

`tests/test_update_database.py` (database-free; runs in the CI "database-free
Python contracts" step together with `tests/test_database_path_configuration.py`):

- `AtomicDownloadTests` — fake streaming responses: success publishes only the
  final file; an existing file is not re-downloaded; a `KeyboardInterrupt` or
  `OSError` during unpack, a dropped connection, a short read, a corrupt
  archive, and a refused connection all leave the target directory empty and
  raise with the cause chained; a transfer-encoded body is not measured against
  `Content-Length`; the published file has the umask-default mode; with
  `replace=True` an existing file is replaced by a verified download, and a
  download the check refuses leaves it as it was.
- `ExternalDatabaseUpdateTests` — in-place repair of a configured lexicon:
  atomic inode swap, preserved legacy tables and file mode, no temporary
  sibling after a failed rebuild, `DatabaseUpdateError` for a missing
  configured file and, with a chained `sqlite3` cause, for an empty one, the
  CLI's exit codes, and Heritage tables: stale ones raise with the remedy
  and the version found, before the index is rebuilt; current ones are
  accepted.
- `PackagedUpdateTests` — the unconfigured flow targets the packaged
  `resources/` directory, a failed download propagates before the index check,
  a failed packaged index check keeps its cause and mentions the
  leftover-file remedy; with the release carrying the tables, a database
  without current ones (none, or older ones) takes the download path with the
  Heritage check, one with current tables does not, and a second run after a
  replacement downloads nothing; while the release carries none, nothing is
  downloaded on any run and the index is still repaired; a release with
  tables of another importer version is named as such, not as "none"; a
  fresh install follows the same rule; the release constants agree with the
  library (`test_the_release_constants_agree_with_this_library`).
- `LibraryEntryPointTests` — the function and error are exported from the
  package root, the console script points at `main`, and importing the package
  does not import `requests`.

`tests/test_database_path_configuration.py` pins that `get_engine`,
`requires_database`, and the dictionary-reference layer all name both setup
entry points when the database is missing.

## Releasing a new database

Bump `RELEASE_TAG` in `process_sanskrit/setup/updateDB.py`; see
`word-list-index.md` for what an already-downloaded database gets repaired in
place versus what needs a fresh download. To ship the Heritage tables, build
them into the file to publish (set `database` in
`tools/heritage_morphology.json` to it and run
`tools/build_heritage_morphology.py`; [heritage-morphology.md](heritage-morphology.md)),
upload it, and set `RELEASE_HERITAGE_IMPORTER_VERSION` to the importer version
it carries (`HeritageSchema.IMPORTER_VERSION`) **in the same change as
`RELEASE_TAG`**. Leave it `None` for an asset without the tables: a wrong value
makes every update of an install without them download the asset and refuse
it.

**The `v1.0.3` release (2026-12-01).** `RELEASE_TAG = "v1.0.3"` and
`RELEASE_HERITAGE_IMPORTER_VERSION = 2` were set together, before the asset
was uploaded: the asset is `build/heritage/SQliteDB.sqlite` (the packaged
database plus the tables of importer version 2), gzipped as
`SQliteDB.sqlite.gz`, in the GitHub release `v1.0.3` of the database series
(name "SQLiteDB"). Until that asset is online, `update_database()` on an
install without the tables fails with the download error and keeps the
installed file; a fresh install fails the same way.
