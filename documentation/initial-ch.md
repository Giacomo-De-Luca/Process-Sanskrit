# An initial `ch` is `ś` after a final `t`/`d`

After a final `t` or `d`, a word-initial `ś` is written `ch`, and the final
becomes `c`: `tat śrutvā` → `tac chrutvā`, `tat śṛṇu` → `tac chṛṇu`. Editions
print the two words apart, so a reader that takes one word at a time gets
`chrutvā`, a form no table has.

## Before

`WordCascade.resolve` (`functions/wordCascade.py`) had a retry for this, but
its test was `text[0:1] == "ch"`, which compares one character with two, so it
was never true. Its replacement, `'ś' + text[1:]`, was wrong as well: it gave
`śhrutvā`. So every such word missed the forms table and reached the split
path, which returned something unrelated:

| typed | before | now |
| --- | --- | --- |
| `chrutvā` | `hrut` + `vā` | `śru` (needs the Heritage tables) |
| `chāstram` | `cha` + `tra` | `śāstra` |
| `chreyaḥ` | `re`/`ra` + `iyat` | `śreyaḥ`, `śreyas` |
| `chivaḥ` | `chi` + `va`/`yuṣmad` | `śiva` |

## Now

`read_initial_sandhi` (`utils/lexicalResources.py`, beside
`read_final_sandhi`) reads an initial `ch` as `ś` (`INITIAL_SA_SPELLING`).
The cascade tries that reading only when the word as typed resolves neither in
the forms tables nor as a whole-word dictionary headword. The order matters:
most words in `ch` are genuine (`chāyā`, `chid`, `chandas`), and 17 headwords
in `ch` that the forms tables do not decline also have a `ś` reading. Five of
them are Sanskrit headwords (the roots `chur`, `chup`, `chuṭ`, then `chatrin`
and `chāṭā`); twelve are only in the Pali (CPED) or BHS dictionaries, where `ch` for
Sanskrit `ś` is regular (`chava` = `śava`). They keep their own reading, as
any attested word outranks a reconstructed one (the same rule as the
`-tā`/`-tva` deriver, [taddhita-derivation.md](taddhita-derivation.md)).

`process()` and lemma mode share the cascade, so both changed. Lemma mode
splits running text on whitespace itself, so `tac chrutvā` gives `tat` (`tad`)
and `śrutvā` (`śru`). The part's `form` is the spelling that matched,
`śrutvā`, as with the `-āv` reading ([final-av.md](final-av.md)).

No cache bump was needed. The retry runs inside the cascade, before
`process()` takes its cache key, and a word it does not resolve goes on to the
split path exactly as before, so no stored row is computed differently.

## Measured

On 2026-11-30, on both the shipped database and the one with Heritage tables
(`build/heritage/`), in `roots` and lemma mode, comparing the old code (the
retry never runs) with the new one in the same interpreter:

- **Sandhi spellings:** 27 common words and 500 inflected forms in `ś` drawn
  from the forms tables (300 nominal, 200 verbal, fixed seed), rewritten with
  `ch`. 522 reach the retry. With the Heritage tables 520 now return their `ś`
  stem; the other two are verb-table keys with a double `aa` (`śraadhve`,
  `śraatha`), for which scheme detection guesses ITRANS, so `chraadhve`
  arrives as `crādhve`. On the shipped database
  517 change: the old tables have no absolutives, so `chrutvā` still fails.
  The 5 that do not reach the retry are also forms of a `ch` stem (`chalau`
  of `chala` and of `śala`), and keep the `ch` reading.
- **Genuine words:** the 816 headwords in `ch` of the `word_list` index and
  the 5 words in `ch` of the WSMP sentences. 339 reach the retry and 2
  change, both Pali keys written with `ṁ` (`chamāṁ`, `chamāya(ṁ)`). The input
  step turns their `ṁ` into `m̐`, so they never matched their own headword:
  `chamāṁ` went from `cha` + `mā` to `śamā`.

Pinned by `tests/test_initial_ch.py`.

## Known limits

- **The split path is not covered.** `process()` given a sentence in `roots`,
  `parts` or detailed mode still returns `tac chrutvā` → `tad` + `hrut` + `vā`.
  The tokens the splitter hands on are read by `root_any_word` and the
  compound scanner, not by the cascade. The scanner has its own copy of the
  rule, which is still broken; see [known-errors.md](known-errors.md),
  section 9.
- **Only the forms tables are tried for the `ś` reading.** A `ś` word that is
  only a dictionary headword or a compound (`chāstravid`) is not looked up as
  `ś…`, and the word goes on to the split path as typed.
- `cch` (a genuine `ch` after a short vowel, `tava cchāyā`) is not read.
