### 
#   
#   here are a list of dictionaries that are used in the sandhi module
#   variableSandhiSLP1: dictionary of sandhi variations for word-final consonants
#   sanskritFixedSandhiMapSLP1: dictionary of fixed sandhi variations for word-final consonants
#   FINAL_AU_SPELLING, read_final_sandhi: a word's last letter read as the sound it stands for
#   VOWEL_SANDHI_INITIALS: dictionary of sandhi variations for word-final vowels
#   SANDHI_VARIATIONS: dictionary of sandhi variations for word-final letters
#   SANDHI_VARIATIONS_IAST: dictionary of sandhi variations for word-final letters in IAST notation
#   SANSKRIT_PREFIXES: dictionary of common Sanskrit prefixes
#   PARTICLE_PREFIXES: the prefixes above that running text uses as particles (api)
#   PREFIX_LOOKUP_SPELLINGS: the spelling under which a stripped prefix is looked up
#   REJOINABLE_PREFIXES: the prefixes the output re-joins, with the stems it steps over
#   SUPPLETIVE_ROOTS: the root a reader looks up for a verb the table files elsewhere
#   FUSED_PARTICLES: two particles written as one word (ceti -> ca iti), for lemma mode
#   PAUSA_EXTRA_FINALS, pausa_readings: the pausa spellings a compound-initial form stands for
#   MEMBER_PARTICLES, MEMBER_SUFFIXES: pieces of a hyphenated analysis that are no compound member
#   samMap, other_sam_spelling: the two spellings of the prefix sam-
#   velar_anusvara_spelling: the cascade's one anusvāra retry (ṅ -> ṃ)
#   and the __all__ list of variables that are exported by this module
#
#  
###


variableSandhi = {
    'k': ['t', 'c', 'ś'],        # ṝrom t/c/ś in word-final position
    'ṭ': ['t', 'ś', 'ṣ'],        # ṝrom t/ś/ṣ in word-final position
    't': ['d'],                   # ṝrom d in word-final position
    'n': ['t', 'm', 'ṃ'],        # ṝrom t/m/aṃ in word-final position
    'p': ['t', 'b'],             # ṝrom t/b in word-final position
    'ḍ': ['t', 'd'],             # ṝrom t/d in word-final position
    's': ['ś', 'ṣ', 'ḥ'],        # ṝrom ś/ṣ/ḥ in word-final position
    'ś': ['k', 'ḥ'],             # ṝrom k/ḥ in word-final position
    'ṣ': ['k', 'ḥ', 't'],        # ṝrom k/ḥ/t in word-final position
    'r': ['ḥ', 's'],             # ṝrom ḥ/s in word-final position
    'o': ['aḥ', 'as', 'au'],     # ṝrom as/aḥ/au in word-final position
    'j': ['t'], 
    'ṃ': ['m'],
    'c': ['t'],
    ## vowel sandhi, to add in detail here
    'ā': ['āḥ']

}

sanskritFixedSandhiMap = {
    'y': 'i',          # 'ī' out ṛor testing # y comes ṛrom i or ī beṛore voṭels (like devī + atra → devyatra)
    'r': 'ḥ',          # r comes ṛrom visarga beṛore voiced sounds and some voṭels (like punaḥ + gacchati → punargacchati)
    #'ṅ': 'n',          # ṅ comes ṛrom n beṛore velars (k, kh, g, gh) (like tān + karoti → tāṅkaroti)
    #'ñ': 'n',          # ñ comes ṛrom n beṛore palatals (c, ch, j, jh) (like tān + carati → tāñcarati)
    #'ṇ': 'n',          # ṇ comes ṛrom n beṛore retroṛleḷes (ṭ, ṭh, ḍ, ḍh) (like tān + ṭīkate → tāṇṭīkate)
    'v': 'u',          # 'ū' out ṛor testing  # v comes ṛrom u or ū beṛore voṭels (like guru + atra → gurvatra)
    'd': 't',          # d comes ṛrom t beṛore voiced consonants (like tat + dānam → taddānam)
    'b': 'p',          # b comes ṛrom p beṛore voiced consonants (like ap + bhiḥ → abbhiḥ)
    'g': 'k',          # g comes ṛrom k beṛore voiced consonants (like vāk + devi → vāgdevi)
    'ś': 'ḥ',

}

## A final `-āv` is `-au` before a vowel (`samādhau eva` -> `samādhāv eva`).
## The map above reads a final `v` as `u`, which would make it `-āu`, a form no
## table has: no inflected form ends in `v` or in `-āu`.  See
## documentation/final-av.md.
FINAL_AU_SPELLING = ('āv', 'au')


## Finals `sanskritFixedSandhiMap` and `variableSandhi` do not read back, which a
## compound-initial spelling needs: `ṣaḍ` is `ṣaṭ`, `udaṅ` is `udak`, `tal` is `tat`.
PAUSA_EXTRA_FINALS = {
    'ḍ': ('ṭ',),
    'ṅ': ('k',),
    'l': ('t',),
}


def pausa_readings(word):
    """`word`, then the pausa spellings it may stand for at the start of a compound.

    The splitter hands lemma mode a split piece in pausa (`rajoguṇena` ->
    `rajaḥ` + `guṇena`), so a compound-initial spelling (`mano`, `taj`, `ṛg`)
    is not what lemma mode sees.  The readings are `read_final_sandhi`'s, then
    every sound `variableSandhi` and `PAUSA_EXTRA_FINALS` let the last letter
    stand for: `mano` -> `manaḥ`, `taj` -> `tat`, `ṛg` -> `ṛk`.
    """
    if not word:
        return (word,)
    readings = [word, read_final_sandhi(word)]
    for sounds in (variableSandhi.get(word[-1], ()), PAUSA_EXTRA_FINALS.get(word[-1], ())):
        readings.extend(word[:-1] + sound for sound in sounds)
    return tuple(dict.fromkeys(readings))


def read_final_sandhi(word):
    """`word` with its last letter read as the sound it stands for in pausa.

    `samādhāv` -> `samādhau`, `gurv` -> `guru`, `ity` -> `iti`, `punar` ->
    `punaḥ`; a word whose last letter the map does not name is returned as is.
    """
    spelling, sound = FINAL_AU_SPELLING
    if word.endswith(spelling):
        return word[:-len(spelling)] + sound
    if word and word[-1] in sanskritFixedSandhiMap:
        return word[:-1] + sanskritFixedSandhiMap[word[-1]]
    return word


## A word-initial `ś` is spelt `ch` after a final `t`/`d` (`tat śrutvā` ->
## `tac chrutvā`), and editions print the two words apart.  See
## documentation/initial-ch.md.
INITIAL_SA_SPELLING = ('ch', 'ś')


def read_initial_sandhi(word):
    """`word` with an initial `ch` read as the `ś` it stands for after `t`/`d`.

    `chrutvā` -> `śrutvā`, `chāstram` -> `śāstram`; a word that does not start
    with `ch` is returned as is.  Whether the `ś` reading is wanted is the
    caller's decision: most words in `ch` are genuine (`chāyā`, `chid`).
    """
    spelling, sound = INITIAL_SA_SPELLING
    if word.startswith(spelling):
        return sound + word[len(spelling):]
    return word







# Dictionary mapping final vowels to possible initial vowels in SLP1 notation
VOWEL_SANDHI_INITIALS = {
    # when a word ends in 'ā', the next word might have lost initial 'a' or 'ā'
    'ā': ['a', 'ā'],
    
    # for final 'a', check for lost initial 'i'/'ī' (e) or 'u'/'ū' (o)
    #'a': ['i', 'ī', 'u', 'ū'],
    
    # for final 'i'/'ī', the next word might have lost initial 'i'/'ī'
    #'i': ['i',],
    'ī': ['i', 'ī'],

   # 'i': ['i', 'e'],
    
    # for final 'u'/'ū', the next word might have lost initial 'u'/'ū'
    #'u': ['u', 'ū'],
    'ū': ['u', 'ū'],
    
    # for final 'e', check the lost initial 'a'/'ā'
    'e': ['i'],
    
    # for final 'o', check the lost initial 'a'/'ā'
    'o': ['u'],

}

# New dictionary for sandhi variations in final letters
SANDHI_VARIATIONS = {

    # Vowel variations
    'ā': ['a', 'ā'],
    'ī': ['i', 'ī'],
    'ū': ['u', 'ū'],
    'ch': ['ś'],

    # Visarga variations
    'ḥ': ['s', 'r', 'ḥ'],
    'o': ['a', 'ā', 'o', 'u'],
    'e': ['a', 'ā', 'e'],
    'ai': ['e', 'ai'],
    'au': ['o', 'au'],
    
    # chommon consonant variations
    'n': ['m', 'ṃ', 'n'],
    't': ['d', 't'],
    'd': ['t', 'd'],
    
    # ṅasal variations
    'ṃ': ['m', 'n', 'ṅ', 'ñ', 'ṇ'],
    
    # auther common variations
    'c': ['k', 'd'],
    'j': ['k', 'g', 'j', 'd', 't'],
    'ṣ': ['s', 'ṣ', 'ś'],
    'y': ['i', 'y'],
    'v': ['v', 'u'],

    'ch': ['t', 'ś'], # poor cases like tacchabdaḥ

'    ṅ': ['n', 'ṅ'], # poor cases like saṅgacchati

    'ṃ': ['m', 'n'],
}

SANDHI_VARIATIONS_IAST = {
    # vowel variations

'ā': ['a', 'ā'],

'ī': ['i', 'ī'],

'ū': ['u', 'ū'],

'ch': ['ś'],

# Visarga variations

'ḥ': ['s', 'r', 'ḥ'],

'o': ['a', 'ā', 'o'],

'e': ['a', 'ā', 'e'],

'ai': ['e', 'ai'],

'au': ['o', 'au'],

# chommon consonant variations

'n': ['m', 'ṃ', 'n'],

't': ['d', 't'],

'd': ['t', 'd'],

# ṅasal variations

'ṃ': ['m', 'n', 'ṅ', 'ñ', 'ṇ'],

# auther common variations

'c': ['k', 'd'],

'j': ['k', 'g', 'j', 'd', 't'],

'ṣ': ['s', 'ṣ', 'ś'],

'y': ['i', 'y'],

'v': ['v', 'u'],

'ch': ['t', 'ś'],  # For cases like tacchabdaḥ

'ṅ': ['n', 'ṅ'],   # For cases like saṅgacchati

'ṃ': ['m', 'n'], 

}


## Do NOT add `nir` here.  root_any_word strips these before process() tries the
## whole-word dictionary lookup and the -tā/-tva deriver, so a strippable `nir`
## pre-empts both: nirvikāratvāt comes back as nis + vikāratva instead of
## nirvikāratva.  The prefix `nis` is read off the splitter's `niḥ` token
## instead -- see Inflector.SPLIT_TOKEN_SPELLINGS and
## documentation/prefix-segmentation.md.
SANSKRIT_PREFIXES = [
    'sam', 'saṃ', 'anu', 'abhi', 'ati', 'adhi', 'apa', 'api', 'ava', 'ā', 'a', 'ud', 'upa', 'nis', 'parā', 'pari', 'pra', 'prati', 'praty', 'vi', 'vy', 'ut', 'ni'
]

## Prefixes above that running text nearly always uses as particles.  `api` is
## stripped and cut off like a preverb, but in `nāpyasti` it is the particle
## "also, even", a word of its own.  Lemma mode does not tie these to the part
## after them with a joined key: the 8 parts of the 1,500 held-out tokens that it
## keyed with `api+` were all the particle in the gold segmentation.
PARTICLE_PREFIXES = {'api'}

## Some of the spellings above are not words.  root_any_word builds a stripped
## prefix's own entry by looking the prefix up in the forms table, and `vy` is
## only what `vi` looks like before a vowel: looked up as written it resolves to
## nothing, and the prefix used to vanish from the analysis without a trace
## (vyavaharati -> avahṛ, a real verb and the wrong one).  Each such spelling is
## mapped here to the one the forms table files the prefix under.
##
## Every prefix above must resolve to its own entry, as written or through this
## map -- tests/test_prefix_segmentation.py checks it -- so a sandhi spelling
## added to the list needs an entry here too.  Without one it is dropped, or
## read as whatever unrelated word happens to share the spelling.
PREFIX_LOOKUP_SPELLINGS = {
    'ud': 'ut',        # the table files this prefix under its pausa form
    'vy': 'vi',
    'praty': 'prati',
}

## The prefixes worth re-joining, mapped to every stem root_any_word emits for the
## prefix *itself* -- the homographs it finds alongside the upasarga, which sit
## between the prefix and the real stem and have to be stepped over to reach it.
## They are not guesses: root_any_word("sam") -> sam, sa, sa (the avyaya plus the
## -a noun `sa` whose Acc.Sg is `sam`), root_any_word("ava") -> ava, ava, av (the
## avyaya plus the verb root `av`), root_any_word("anu") -> anu, anu (no twin).
##
## Getting `ava` wrong here is what the old [j + 1] index was papering over: it
## skipped one entry past the stem, which happened to hop the single `av` filler,
## so `avaruhya` re-joined as `avaruh` by accident.  The moment the filler was
## absent, or the stem sat last, the same +1 read the wrong word or ran off the
## end.  Absorb the fillers by name and the index needs no fudge.
## `duḥ` is the odd one out and belongs here anyway.  It is not an upasarga -- it
## is absent from SANSKRIT_PREFIXES and root_any_word("duḥ") is None -- so it is
## never *stripped*; it reaches the entry list only when the compound splitter cuts
## a word like duḥkha in two.  That gives it no homographs of its own and so an
## empty absorbed set, but the re-join it needs is the identical operation, and the
## hand-written duḥ/kha block that used to do it in cleanResults read `list_of_entries[1 + 2]`
## (a typo for `i + 2`) into an already-shortened list and raised IndexError.
## `rejoin_prefix` (functions/cleanResults.py) and `LemmaLexicon.joined_headword`
## read it; root_any_word leaves its `duḥ` unresolved.  See
## documentation/prefix-rejoin.md.  Do not "simplify" it.
REJOINABLE_PREFIXES = {
    "sam": ("sam", "sa"),
    "anu": ("anu",),
    "ava": ("ava", "av"),
    "duḥ": (),
}

## Verbs whose forms the verb table files under a root other than the one a
## reader looks them up under.  `paśyati` is the present of `dṛś`, but the table
## files that present under the root `paś`, so it reached `paś` only.  Lemma
## mode adds the root mapped here right after the one the table gives, which
## stays (`paś`, `dṛś`); see documentation/lemma-mode.md.
##
## Add an entry only after checking it against the data.  The other suppletive
## verbs checked already come back under the root a reader looks for: `uvāca`
## -> `vac`, `bravīti` -> `brū`, `avadhīt` and `jaghāna` -> `han`.
SUPPLETIVE_ROOTS = {
    'paś': 'dṛś',
}

SANSKRIT_PREFIXES_OLD = {
    'sam': 'together, completely',
    'saṃ': 'together, completely',    
    'anu': 'along, aṛter',
    'abhi': 'toṭards, into',
    'ati': 'beyond, over',
    'adhi': 'over, upon',
    'apa': 'aṭay, oṛṛ',
    'api': 'unto, close',
    'ava': 'doṭn, oṛṛ',
    'ā': 'near to, completely',
    'a': 'near to, completely',
    'ud': 'up, upṭards',
    'upa': 'toṭards, near',
    'nis': 'out, aṭay',
    'parā': 'aṭay, back',
    'pari': 'around, about',
    'pra': 'ṛorṭard, ṛorth',
    'prati': 'toṭards, back',
    'praty': 'toṭards, back',
    'vi': 'apart, aṭay',
    'vy': 'apart, aṭay',
    'ut': 'up, upṭards',  # Variant oṛ ud- beṛore certain consonants
    'ni': 'down, into'
}


# Add our new lexical resources
UPASARGAS_WEIGHTS = {
    'ā': 0.1,
    'ati': 0.2,
    'adhi': 0.2,
    'anu': 0.1,
    'apa': 0.2,
    'api': 0.1,
    'abhi': 0.2,
    'ava': 0.2,
    'ud': 0.1,
    'upa': 0.2,
    'dur': 0.2,
    'ni': 0.1,
    'nir': 0.2,
    'nis': 0.2,
    'parā': 0.2,
    'pari': 0.2,
    'pra': 0.2,
    'prati': 0.2,
    'vi': 0.1,
    'sam': 0.2,
    'su': 0.1
}

## Two particles written as one word, and the words they stand for (`ceti` is
## `ca iti`).  A closed table, not a rule: every row is a form checked against
## the dictionaries, and productive sandhi is not tried.  Words that only look
## like two particles are not here: `nātha` is a noun, `veti` a form of `vī`.
## Some rows are also rare words, which lose that reading: `vāpi` (a pond, a
## variant of `vāpī`), the Vedic `apīti` ("entering into"), the Buddhist Hybrid
## `ceti` (a shrine).  Lemma mode reads the table before the single-word
## cascade, with the last letter read as `read_final_sandhi` reads it (`cety`
## is `ceti` before a vowel); the other modes do not read it.  See
## documentation/lemma-mode.md, "Fused particles".
FUSED_PARTICLES = {
    'ceti': ('ca', 'iti'),
    'cāpi': ('ca', 'api'),
    'neti': ('na', 'iti'),
    'nāpi': ('na', 'api'),
    'naiva': ('na', 'eva'),
    'nātra': ('na', 'atra'),
    'nāsti': ('na', 'asti'),
    'vāpi': ('vā', 'api'),
    'apīti': ('api', 'iti'),
    'athāpi': ('atha', 'api'),
    'yathāpi': ('yathā', 'api'),
    'tatheti': ('tathā', 'iti'),
    'tathaiva': ('tathā', 'eva'),
    'tatrātra': ('tatra', 'atra'),
    'atraiva': ('atra', 'eva'),
    'atrātha': ('atra', 'atha'),
    'ihātra': ('iha', 'atra'),
}

INDECLINABLES = {
    'iva', 'eva', 'ca', 'vā', 'hi', 'tu', 'api',
    'iti', 'yathā', 'tathā', 'yatra', 'tatra'
}

filtered_words = ["ca", "na", "eva", "ni", "apya", "ava", "sva"]

samMap = {
        'sam': 'saṃ',
        'saṃ': 'sam',
        'saṅ': 'saṃ',
        'san': 'saṃ',
        'sañ': 'saṃ',
}


def other_sam_spelling(word):
    """`word` with its `sam-` in the other spelling `samMap` gives (`saṅkara` -> `saṃkara`), or None."""
    folded = samMap.get(word[0:3])
    return folded + word[3:] if folded is not None else None


def velar_anusvara_spelling(word):
    """`word` with every `ṅ` written as the anusvāra (`ahaṅkāraḥ` -> `ahaṃkāraḥ`), or None without one.

    The one anusvāra retry of the single-word cascade, which tries it on a whole
    word that missed (`WordCascade.resolve`); the Heritage retry guard holds a
    reading back for this spelling on that call only (`root_any_word`'s
    `anusvara_retry`).
    """
    return word.replace('ṅ', 'ṃ') if 'ṅ' in word else None


## Pieces of a hyphenated components string (Edgerton, Grassmann) that are a
## prefix or particle and no compound member: each is glued to the piece after
## it (`a-kalpya`, `su-kha`).  Runs of preverbs come from PreverbSandhi.spellings.
MEMBER_PARTICLES = frozenset({
    'a', 'an', 'su', 'sv', 'sū', 'ku', 'kā', 'sa',
    'dus', 'dur', 'duḥ', 'duṣ', 'duś', 'dū', 'nis', 'nir', 'niḥ', 'niṣ', 'niś', 'nī',
})

## ... and the suffixes, each glued to the piece before it (`daurmanasya-tā`).
MEMBER_SUFFIXES = frozenset({
    'tā', 'tva', 'tara', 'tama', 'tarā', 'tamā', 'vat', 'vatī', 'mat', 'matī',
    'maya', 'mayī', 'tas', 'tra', 'trā', 'dhā', 'śas', 'ka', 'ikā',
})


__all__ = [
    'variableSandhi', 
    'sanskritFixedSandhiMap',
    'FINAL_AU_SPELLING',
    'read_final_sandhi', 
    'VOWEL_SANDHI_INITIALS', 
    'SANDHI_VARIATIONS', 
    'SANDHI_VARIATIONS_IAST', 
    'SANSKRIT_PREFIXES',
    'PARTICLE_PREFIXES',
    'PREFIX_LOOKUP_SPELLINGS',
    'REJOINABLE_PREFIXES',
    'SUPPLETIVE_ROOTS',
    'PAUSA_EXTRA_FINALS',
    'pausa_readings',
    'MEMBER_PARTICLES',
    'MEMBER_SUFFIXES',
    'UPASARGAS_WEIGHTS',
    'FUSED_PARTICLES',
    'INDECLINABLES',
    'samMap',
    'other_sam_spelling',
    'velar_anusvara_spelling',
    'filtered_words']

