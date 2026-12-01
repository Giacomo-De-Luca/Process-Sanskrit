import time
from contextlib import contextmanager
from contextvars import ContextVar
from process_sanskrit.functions.SQLiteFind import SQLite_find_name, SQLite_find_verb
from process_sanskrit.functions.heritageLookup import HeritageLookup
from process_sanskrit.utils.heritageTables import HeritageSpelling
from process_sanskrit.utils.loadResources import type_map
from process_sanskrit.utils.paradigm import is_augmented_verb, is_finite_verb
from process_sanskrit.utils.lexicalResources import variableSandhi
from process_sanskrit.utils.lexicalResources import (
    FINAL_AU_SPELLING,
    PREFIX_LOOKUP_SPELLINGS,
    REJOINABLE_PREFIXES,
    SANSKRIT_PREFIXES,
    other_sam_spelling,
    velar_anusvara_spelling,
)
from dataclasses import dataclass
from typing import Optional, List
 

##given a name finds the root


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


## How many roots of a verb form the lookups report.  The verb table files 2.2%
## of its forms under several roots (`kariṣyati`: `kṝ`, `kṛ`), and
## `SQLite_find_verb` returns them all, the historical answer first.  Lemma mode
## reads them all.  `roots`, `parts` and detailed output read the first only,
## as they always have: `clean_results` re-joins a prefix with one root, so the
## others would come back as pieces of their own (`saṃkariṣyati` -> `saṃkṝ`,
## `kṛ`).  See documentation/lemma-mode.md, "Verb forms of several roots".
_EVERY_VERB_ROOT = ContextVar("every_verb_root", default=False)


@contextmanager
def every_verb_root(enabled=True):
    """Within the block, the lookups report every root of a verb form, not the first only.

    The setting belongs to the current thread or task: work handed to another
    thread does not inherit it, so hold the block where the lookups run, as
    `LemmaAnalyzer.analyze` does.
    """
    token = _EVERY_VERB_ROOT.set(enabled)
    try:
        yield
    finally:
        _EVERY_VERB_ROOT.reset(token)


def _current_readings(word, session):
    """What the current forms tables (`lgtab*`, `vlgtab*`) give for `word`, types mapped."""
    names = SQLite_find_name(word, session=session) or []
    verbs = SQLite_find_verb(word, session=session) or []
    for result in names + verbs:
        abbreviation = result[1]
        if abbreviation in type_map:
            result[1] = type_map[abbreviation]
    return names, verbs


def _retry_spellings(word):
    """The spellings of `word` a later retry of `root_any_word` itself reaches.

    The Heritage tables are looked up in pausa (`japas` -> `japaḥ`), which the
    `variableSandhi` retry reaches, and the other `sam-` spelling is a retry of
    its own.  If the current tables have either, Huet must not answer the word
    first (`tajjapas` keeps `japa`, `saṅkaraḥ` keeps `saṃkara`).  Every call
    runs these retries, so the guard holds for every caller.
    """
    spellings = (HeritageSpelling.pausa(word), other_sam_spelling(word))
    return [spelling for spelling in dict.fromkeys(spellings) if spelling and spelling != word]


def _cascade_retry_spellings(word):
    """The spellings of `word` the cascade's anusvāra retry reaches (`ahaṅkāraḥ` -> `ahaṃkāraḥ`).

    Huet writes the class nasal where the current tables often write the
    anusvāra.  The only step that reads an anusvāra spelling is the cascade's
    `ṅ` -> `ṃ` on a whole word that missed (`velar_anusvara_spelling`), so the
    guard holds for these only on that call (`anusvara_retry`).  For `ñ`, `ṇ`,
    `n`, `m` and for a split token no step reads the spelling, and holding Huet
    back for it lost the word (`dvandvān`, `kiñcit`, `ahaṅkārāt`).
    """
    spellings = (velar_anusvara_spelling(written) for written in (word, HeritageSpelling.pausa(word)))
    return [spelling for spelling in dict.fromkeys(spellings) if spelling and spelling != word]


def _answered(spellings, session, memo):
    """True when the current tables answer one of `spellings`.

    The guard does not write the memo: a word the memo holds comes back with
    list tags, a fresh lookup with tuples.
    """
    for spelling in spellings:
        if spelling in memo:
            answered = memo[spelling][0] or memo[spelling][1]
        else:
            answered = any(_current_readings(spelling, session))
        if answered:
            return True
    return False


## Stands in the memo for Heritage readings not read yet: a caller that keeps
## them out (the scanner's cut choice) does not pay for the query, and the first
## caller that wants them reads them.  What a caller is answered never depends
## on who asked first.
_NOT_READ = "not read"


def _read(word, session):
    """`(names, verbs, heritage, beside_hit)` for `word`, the Heritage readings not read yet.

    On a hit the two hit classes of lemma mode are read (from a small set held
    per engine, so a hit costs no query); on a miss the Heritage readings are
    left to `_heritage_readings`.
    """
    names, verbs = _current_readings(word, session)
    if names or verbs:
        return names, verbs, [], HeritageLookup(session).beside_hit(word)
    return [], [], _NOT_READ, []


def _heritage_readings(word, session, memo):
    """The Heritage readings of a word the current tables miss, or [].

    They are not read when the current tables have the word in a spelling a
    retry of `root_any_word` also tries (`_retry_spellings`), which every
    caller runs; what is stored therefore does not depend on who asked.  Huet
    is asked first: most misses are scanner cuts no table has, and the
    guard's lookups would be wasted on them.
    """
    readings = HeritageLookup(session).readings(word)
    if not readings or _answered(_retry_spellings(word), session, memo):
        return []
    return readings


def _direct_roots(word, session, memo, heritage=True, anusvara_retry=False, hit_classes=None):
    """Return direct database matches, memoized within one processing request.

    Nominal readings come first, then verbal ones.  When the current tables
    miss the word, the Heritage readings are returned instead, unless the
    caller passes `heritage=False`; outside `every_verb_root` only its verb
    forms and indeclinables, cut to the first root (`for_older_modes`).  The
    memo keeps everything that was read -- every root of a verb form, the
    Heritage readings once read, the hit-class readings -- so one memo serves
    every caller: `every_verb_root` decides how many roots are returned, and
    whether the hit-class readings are.  `hit_classes` (by default
    `heritage`) keeps those out as well when false: the caller's
    `heritage=False` (the scanner's cut choice) reads no Huet at all, while
    the current-tables-first pass of `root_any_word`'s retries, which also
    passes `heritage=False`, keeps the caller's (`tato` -> `tataḥ` still has
    `tatas`).  A miss returns the entries as read, a
    hit a thawed copy of what the memo holds.  `anusvara_retry` holds the
    Heritage readings back, on this call only, for a spelling the cascade's
    anusvāra retry will try (`_cascade_retry_spellings`).
    """
    if word in memo:
        names, verbs, readings, beside = (_thaw(part) for part in memo[word])
    else:
        names, verbs, readings, beside = _read(word, session)
        memo[word] = tuple(_freeze(part) for part in (names, verbs, readings, beside))
    if heritage and readings == _NOT_READ:
        readings = _heritage_readings(word, session, memo)
        memo[word] = memo[word][:2] + (_freeze(readings),) + memo[word][3:]
    if heritage and readings and anusvara_retry and _answered(_cascade_retry_spellings(word), session, memo):
        readings = []

    every = _EVERY_VERB_ROOT.get()
    if hit_classes is None:
        hit_classes = heritage
    if names or verbs:
        found = names + (verbs if every else verbs[:1])
        if every and hit_classes and beside:
            HeritageLookup.observe(word, beside, hit=True)
            found = found + beside
        return found
    if heritage and readings:
        if not every:
            readings = HeritageLookup.for_older_modes(readings)
        if readings:
            HeritageLookup.observe(word, readings)
            return readings
    return None


## the type label of an indeclinable row of the forms table (`ind`)
_INDECLINABLE = type_map.get("ind", "ind")


def _indeclinable_before_pausa(word, session, memo):
    """The indeclinable rows a final visarga of `word` stands for, or None.

    The forms table files indeclinables under their `-s` or `-r` spelling
    (`akṣaraśas`, `rathyāntar`); a text writes the visarga.  Only indeclinable
    rows are read: the vocative `amantar` of `amantṛ` is no reading of
    `amantaḥ`.  It is a retry of its own, not a `variableSandhi` entry: that
    map is shared with the compound members (`pausa_readings`).  A cut the
    prefix re-join reads by its own spelling (`duḥ`, `REJOINABLE_PREFIXES`) is
    left unresolved, or the join is lost.  The current tables only: Huet is
    read in pausa, so its readings of the word came first.
    """
    if word in REJOINABLE_PREFIXES:
        return None
    for spelling in HeritageSpelling.before_pausa(word):
        found = [
            entry
            for entry in _direct_roots(spelling, session, memo, heritage=False) or []
            if entry[1] == _INDECLINABLE
        ]
        if found:
            return found
    return None


def _stamp_whole_word(matches, word):
    """Record `word` as the surface of the entries that resolved the remainder.

    `entry[4]` is read two incompatible ways downstream.  `extract_roots` folds a
    run of entries that share it into one tuple of rival readings, so a *prefix*
    entry must keep its own surface -- stamped with the whole word, `upa` and
    `diś` read as "upa OR diś" rather than as the two words of `upadiśyate`.  But
    the `-n` lemma rule and the whole-word dictionary check both want the whole
    word an analysis came from, and they only ever look at the root entries.

    Those are the entries sharing the *last* match's surface: the remainder's own
    lookup appends them last, while a deeper decomposition (`a` + `vi` + `rati`)
    leaves its inner prefix entries a surface of their own, which puts them
    outside the group -- re-stamping those would collapse the nested split again.

    Take that surface from the entries, never from the remainder as requested:
    the lookup may have resolved through a sandhi variant or `samMap`
    (`pratisaṃvedanā` reaches its stem as `samvedanā`), and then no entry carries
    the remainder that was asked for, so keying on it would stamp nothing at all.
    """
    root = matches[-1] if matches else None
    if not isinstance(root, list) or len(root) != 5:
        return
    span = root[4]
    for match in matches:
        if isinstance(match, list) and len(match) == 5 and match[4] == span:
            match[4] = word


def _prefix_entries(prefix, session, memo, heritage=True):
    """The analysis of a stripped prefix as a word of its own; [] if it has none.

    A prefix is looked up like any other word, so a spelling that is not a word
    finds nothing: `vy` is only `vi` before a vowel.  Looked up as written it
    used to drop out of the result without a trace, and `vyavaharati` came back
    as `avahṛ`.  `PREFIX_LOOKUP_SPELLINGS` names the spelling the forms table
    files each such prefix under.
    """
    spelling = PREFIX_LOOKUP_SPELLINGS.get(prefix, prefix)
    return root_any_word(spelling, session=session, _memo=memo, heritage=heritage) or []


def _record_prefix(trace, prefix, prefix_entries, matches, remainder):
    """Tell `trace` which prefix was stripped and what it left; no-op without one.

    Must run before `_stamp_whole_word`, which overwrites the very surface being
    recorded.  The prefix is named by the surface its own entries carry -- the
    spelling the forms table files it under (`prati` for a stripped `praty`) --
    and the remainder by the surface the stem was matched as.
    """
    if trace is None:
        return
    name = prefix_entries[0][4] if prefix_entries else PREFIX_LOOKUP_SPELLINGS.get(prefix, prefix)
    stem = matches[-1] if matches else None
    matched = stem[4] if isinstance(stem, list) and len(stem) == 5 else remainder
    trace.record(name, matched)


## The preverbs in -ā (`ā`, `parā`), after which the augment of a verb is hidden:
## `ā` + `agacchat` is written `āgacchat`.
_AUGMENT_PREVERBS = tuple(prefix for prefix in SANSKRIT_PREFIXES if prefix.endswith("ā"))


def _with_prefixes(stripped, attempt, word, session, memo, trace, heritage):
    """The stripped prefixes' own entries, then `attempt`, its stem stamped with `word`.

    `stripped` is each prefix with the remainder it left, outermost first:
    `((prefix, remainder),)`, or `((outer, remainder), (inner, nested_remainder))`
    for two.  The prefixes' entries are read outermost first and recorded
    innermost first, as `PrefixTrace` expects, and before the stamp, which
    overwrites the surface they record (`_record_prefix`).
    """
    entries = [_prefix_entries(prefix, session, memo, heritage) for prefix, _ in stripped]
    for (prefix, remainder), prefix_entries in reversed(list(zip(stripped, entries))):
        _record_prefix(trace, prefix, prefix_entries, attempt, remainder)
    result = [entry for prefix_entries in entries for entry in prefix_entries] + attempt
    _stamp_whole_word(attempt, word)
    return result


def _augmented_verb(remainder, session, memo, heritage, anusvara_retry):
    """The augmented verb entries of `a` + `remainder` (`gacchat` -> `agacchat`, `gam`), or None.

    Read as a word of its own, its retries included, with no preverb
    stripped: the augment comes after every preverb.  Only an imperfect,
    aorist or conditional is kept (`is_augmented_verb`): `agata` is a word,
    and no reading of `āgata`.  A remainder that is a finite verb as written
    keeps that reading: `āyāti` is `ā` + `yāti` (`yā`), not the aorist
    passive `ayāti` of `yat`.
    """
    if not remainder:
        return None
    lookup = dict(session=session, _memo=memo, allow_prefixes=False, heritage=heritage,
                  anusvara_retry=anusvara_retry)
    if any(is_finite_verb(entry) for entry in root_any_word(remainder, **lookup) or []):
        return None
    found = [entry for entry in root_any_word("a" + remainder, **lookup) or [] if is_augmented_verb(entry)]
    return found or None


def _augmented_analysis(word, session, memo, trace, heritage, anusvara_retry):
    """`word` as preverbs, the last in -ā, before an augmented verb (`samānayat`), or None.

    Asked where Huet alone reads the whole word, before that reading is
    accepted (`root_any_word`): `ānayat` is `ā` + `anayat`, not Huet's
    causative of `an`.  Outer preverbs are stripped on the way in
    (`sam` + `ā` + `anayat`).
    """
    for prefix in SANSKRIT_PREFIXES:
        if not word.startswith(prefix) or len(word) == len(prefix):
            continue
        remainder = word[len(prefix):]
        if prefix in _AUGMENT_PREVERBS:
            attempt = _augmented_verb(remainder, session, memo, heritage, anusvara_retry)
        else:
            attempt = _augmented_analysis(remainder, session, memo, trace, heritage, anusvara_retry)
        if attempt:
            return _with_prefixes(((prefix, remainder),), attempt, word, session, memo, trace, heritage)
    return None


def _heritage_only(word, memo):
    """True when the memo holds no reading of `word` from the current tables."""
    return word in memo and not memo[word][0] and not memo[word][1]


def _augment_may_answer(word, memo, heritage):
    """False when Huet reads `word` as a noun or an indeclinable, which the augment does not beat.

    The augment wins only over a participle or verb reading of Huet
    (`ānayat`: the participle `ānayat`, the causative of `an`).  A word Huet
    reads in any other way stays whole (`āśiṣaḥ` is `āśis`, not `ā` + the
    aorist of `śās`; `āditaḥ` is `āditas`).  The memo holds every Heritage
    reading of the word, also those not returned in the older modes (a noun
    is lemma mode's), so every mode keeps the word away from the augment.
    With `heritage=False` (the scanner's cut choice) Huet is not read, and the
    augment is tried as for any other word.
    """
    if not heritage or word not in memo:
        return True
    readings = memo[word][2]
    if readings == _NOT_READ or not readings:
        return True
    return all(HeritageLookup.is_verb_or_participle(entry) for entry in _thaw(readings))


def root_any_word(
    word,
    attempted_words=None,
    timed=False,
    session=None,
    _memo=None,
    allow_prefixes=True,
    _trace=None,
    heritage=True,
    _retries_missed=False,
    anusvara_retry=False,
    _hit_classes=None,
):
    """The morphology entries of `word`, or None.

    `heritage=False` keeps the Heritage readings out of the answer (the
    fallback scanner's cut choice, documentation/heritage-morphology.md); it is
    passed down every retry, and the memo serves either setting.
    `_hit_classes` is whether the caller wants lemma mode's hit-class readings
    beside a hit (by default `heritage`): the retries below pass the caller's
    on, since their first pass keeps out only the readings of a miss.
    `_retries_missed` is set on a retry made in the second pass below: the
    first pass has already tried its own retries against the current tables,
    with the same arguments, and they missed.  `anusvara_retry` is set by the
    single-word cascade on its whole-word call, which its `ṅ` -> `ṃ` retry
    follows: within that call a Heritage reading waits for the anusvāra
    spelling (`_cascade_retry_spellings`).  It is passed down every retry and
    every stripped remainder, whose `ṃ` spelling the cascade's retry reaches
    the same way; a split token is asked without it.
    """

    if word == 'api' or word == 'āpi':
        # Preserve the established particle reading in the same five-field
        # shape as database analyses. A flat stub was treated as three entries.
        return [['api', 'indeclinable (avyaya)', None, ['api'], word]]
    
    if attempted_words is None:
        attempted_words = frozenset()
    if _memo is None:
        _memo = {}
    
    result_roots = None

    # If the word has already been attempted, return None to avoid infinite loop
    if word in attempted_words:
        return None

    # Create a new frozenset with the current word added
    attempted_words = frozenset([word]).union(attempted_words)

    if timed:
        start_time = time.time()

    if word:
        hit_classes = heritage if _hit_classes is None else _hit_classes
        result_roots = _direct_roots(word, session, _memo, heritage, anusvara_retry, hit_classes)
    else:
        return None
    
    if timed:
        print(f"SQLite_find_name({word}) took {time.time() - start_time:.6f} seconds")


    if result_roots:
        ## a whole word only Huet reads, and only as a participle or a verb form,
        ## gives way to a preverb in -ā before an augmented verb (`ānayat` is `ā`
        ## + `anayat`, not the causative of `an`); lemma mode keeps Huet's
        ## readings as more lemmas of the stem.  A word of the current tables
        ## keeps its reading (`ādatta`), and so does a noun or an indeclinable
        ## Huet reads (`āśiṣaḥ` is `āśis`; `_augment_may_answer`)
        if allow_prefixes and heritage and _heritage_only(word, _memo) and _augment_may_answer(word, _memo, heritage):
            augmented = _augmented_analysis(word, session, _memo, _trace, heritage, anusvara_retry)
            if augmented:
                return augmented + result_roots if _EVERY_VERB_ROOT.get() else augmented
        return result_roots

    ## The retries below -- the variants of the last letter, a final -āv, the
    ## other spelling of sam- -- are all tried against the current tables first,
    ## and only then again with the Heritage readings: a rare Huet form of an
    ## early retry must not answer before a later retry the current tables have
    ## (`japas` -> `japaś` -> `japak` -> `japat`, a Huet participle, before
    ## `japaḥ`).  A remainder after a stripped prefix is a word as asked, not a
    ## retry, so the first pass strips no prefix off the sam- spelling: the
    ## second does, with the Heritage readings (`saṃgacchan` -> `sam` +
    ## `gacchan`, not the retry `gaccham`).  With the Heritage readings kept out
    ## (`heritage=False`) there is one pass, as there always was.  The memo
    ## serves every pass.  documentation/heritage-morphology.md
    passes = ((False, False), (True, allow_prefixes)) if heritage else ((False, allow_prefixes),)
    if heritage and _retries_missed:
        passes = passes[1:]
    for retry_heritage, sam_prefixes in passes:
        # If no result is found, try replacements based on variableSandhi
        ## prefix stripping is deferred inside the variant subtree: a prefix split
        ## found deep in one variant must not preempt a whole-word match reachable
        ## through a later variant (e.g. utkrāntiś -> utkrāntiḥ -> utkrānti,
        ## not ut + krānti)
        if word[-1] in variableSandhi:
            for replacement in variableSandhi[word[-1]]:
                tentative = word[:-1] + replacement
                if timed:
                    start_time = time.time()
                if tentative not in attempted_words:
                    #print (f"tentative: {tentative}")
                    #print (f"attempted_words: {attempted_words}")
                    attempt = root_any_word(
                        tentative,
                        attempted_words,
                        timed,
                        session=session,
                        _memo=_memo,
                        allow_prefixes=False,
                        heritage=retry_heritage,
                        _retries_missed=retry_heritage,
                        anusvara_retry=anusvara_retry,
                        _hit_classes=hit_classes,
                    )
                    if timed:
                        print(f"root_any_word({tentative}) took {time.time() - start_time:.6f} seconds")
                    if attempt:
                        return attempt
    

        ## a final -āv is -au before a vowel: a split token `samādhāv` is `samādhau`
        ## (documentation/final-av.md); the single-word cascade reads it so already
        spelling, sound = FINAL_AU_SPELLING
        if word.endswith(spelling):
            tentative = word[:-len(spelling)] + sound
            if tentative not in attempted_words:
                attempt = root_any_word(
                    tentative,
                    attempted_words,
                    timed,
                    session=session,
                    _memo=_memo,
                    allow_prefixes=False,
                    heritage=retry_heritage,
                    _retries_missed=retry_heritage,
                    anusvara_retry=anusvara_retry,
                    _hit_classes=hit_classes,
                )
                if attempt:
                    return attempt

        # Different spellings for sam, - it is so common that it deserves its own rule
        tentative = other_sam_spelling(word)
        if tentative is not None:
            if timed:
                start_time = time.time()
            attempt = root_any_word(
                tentative,
                attempted_words,
                timed,
                session=session,
                _memo=_memo,
                allow_prefixes=sam_prefixes,
                _trace=_trace,
                heritage=retry_heritage,
                _retries_missed=retry_heritage,
                anusvara_retry=anusvara_retry,
                _hit_classes=hit_classes,
            )
            if timed:
                print(f"root_any_word({tentative}) took {time.time() - start_time:.6f} seconds")
            if attempt is not None:
                return attempt

    ## a final -ḥ for the -s or -r of an indeclinable (`akṣaraśaḥ` -> `akṣaraśas`),
    ## once every other retry has missed and before a preverb is stripped: the
    ## whole word wins (`atyuccaiḥ` -> `atyuccais`, not `ati` + `uccais`).  Not
    ## in the scanner's cut choice (`heritage=False`), which it would give new
    ## short cuts: `yadaśvaḥ` became `yada` + `śvaḥ` (`śvas`) for `yat` + `aśvaḥ`
    if heritage:
        attempt = _indeclinable_before_pausa(word, session, _memo)
        if attempt:
            return attempt

    ## Productive -tā / -tva derivatives (niṣyanda-tā) are NOT reconstructed here.
    ## They are handled in process(), after the whole-word dictionary lookup has
    ## also missed -- see functions/taddhitaDerivation.py.  Doing it at this level
    ## would let a manufactured analysis outrank an attested word: root_any_word
    ## runs before the dictionary, so vārtā would come back as vār + tā rather
    ## than as itself.

    if not allow_prefixes:
        return None

    for prefix in SANSKRIT_PREFIXES:
        if word.startswith(prefix):
            remainder = word[len(prefix):]
            ## the augment is hidden after a preverb in -ā (`ā` + `agacchat`): an
            ## augmented verb comes before the remainder as written (`gacchat`),
            ## unless Huet reads the whole word as a noun or an indeclinable,
            ## a reading not returned in the older modes (`āśiṣaḥ`)
            if prefix in _AUGMENT_PREVERBS and _augment_may_answer(word, _memo, heritage):
                augmented = _augmented_verb(remainder, session, _memo, heritage, anusvara_retry)
                if augmented:
                    return _with_prefixes(
                        ((prefix, remainder),), augmented, word, session, _memo, _trace, heritage
                    )
            attempt = root_any_word(
                remainder,
                session=session,
                _memo=_memo,
                _trace=_trace,
                heritage=heritage,
                anusvara_retry=anusvara_retry,
            )
            if attempt is not None:
                return _with_prefixes(((prefix, remainder),), attempt, word, session, _memo, _trace, heritage)
            else: 
                for nested_prefix in SANSKRIT_PREFIXES:
                    if remainder.startswith(nested_prefix):
                        nested_remainder = remainder[len(nested_prefix):]
                        nested_attempt = root_any_word(
                            nested_remainder,
                            session=session,
                            _memo=_memo,
                            heritage=heritage,
                            anusvara_retry=anusvara_retry,
                        )
                        if nested_attempt is not None:
                            stripped = ((prefix, remainder), (nested_prefix, nested_remainder))
                            return _with_prefixes(stripped, nested_attempt, word, session, _memo, _trace, heritage)
            
    return None
