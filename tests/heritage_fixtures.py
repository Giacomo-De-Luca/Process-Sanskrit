"""A toy lexicon and a toy Heritage XML, for the tests that must not need the real database.

`ToyLexicon.create(path)` writes a database with the tables the library reads --
`lgtab1`/`lgtab2`, `vlgtab1`/`vlgtab2`, two dictionaries and the `word_list`
index -- holding a handful of words.  `HERITAGE_LINES` is an excerpt-shaped XML
whose readings exercise each rule of the importer: the participle links, the
two hit classes, the nasal spelling, the `X-tā` rows, a duplicate line and a
hiatus mark.
"""

import gzip
import hashlib
import sqlite3
import unittest
from pathlib import Path

from process_sanskrit.utils.heritageTables import HeritageSchema
from process_sanskrit.utils.resourcePaths import get_database_path
from process_sanskrit.utils.wordListBuilder import WordListBuilder


def heritage_tables_installed() -> bool:
    """True when the configured database has current Heritage tables."""
    path = get_database_path()
    return path.exists() and HeritageSchema.is_current_file(path)


## A test of what the Heritage tables add needs them; a pin of what 1.8.0 gave
## for the same word holds only without them.  Each pinned test the tables
## change is kept as the second, beside a test of the first.
NEEDS_TABLES = unittest.skipUnless(
    heritage_tables_installed(),
    "the configured database has no current Heritage tables; build them with "
    "tools/build_heritage_morphology.py and point PROCESS_SANSKRIT_DB_PATH at the result",
)
WITHOUT_TABLES = unittest.skipIf(
    heritage_tables_installed(),
    "pins the answer of a database without Heritage tables; the configured one has them",
)

NOMINAL_CELLS = 24
VERBAL_CELLS = 9


def _paradigm(cells, size):
    data = [""] * size
    for index, form in cells.items():
        data[index] = form
    return ":".join(data)


class ToyLexicon:
    """The current tables, a dictionary pair and `word_list`, for a dozen words."""

    NOMINALS = [
        ## (model, stem, refs, {cell: form})
        ("m_a", "bhuva", "1,bhuva", {0: "bhuvaḥ"}),
        ("m_a", "tata", "2,tata", {0: "tataḥ", 3: "tatam"}),
        ("m_a", "saṃkara", "3,saṃkara", {0: "saṃkaraḥ"}),
        ("m_a", "gata", "4,gata", {0: "gataḥ", 3: "gatam"}),
        ("m_a", "japa", "5,japa", {0: "japaḥ"}),
        ("m_a", "at", "6,at", {21: "ati"}),
        ## a feminine the tables decline under its -a headword: `japā` is no lexeme
        ("f_A", "japā", "5,japa", {0: "japā"}),
        ("m_a", "ahaṃkāra", "10,ahaṃkāra", {0: "ahaṃkāraḥ"}),
        ## most stems carry a component hyphen: `vitṛṣṇā` is a stem of the tables too
        ("m_a", "vi-tṛṣṇa", "13,vitṛṣṇa", {15: "vitṛṣṇasya"}),
        ("f_A", "vi-tṛṣṇā", "13,vitṛṣṇa:14,vitṛṣṇā", {0: "vitṛṣṇā"}),
        ## gold, whose vocative is also a form of Huet's `kiñcana`
        ("n_a", "kāñcana", "15,kāñcana", {0: "kāñcanam", 21: "kāñcana"}),
        ## `pratīcaḥ`, a form of Huet's `pratyac`, which the override names `pratyañc`
        ("m_a", "pratīca", "16,pratīca", {0: "pratīcaḥ"}),
    ]
    VERBS = [
        ("pre-1a", "arc", "7,arc", {0: "arcati"}),
        ("pre-1a", "gacch", "8,gam", {0: "gacchati", 2: "gacchanti"}),
        ("pre-1a", "saj", "9,sañj", {0: "sajati"}),
        ## `itaḥ` is a dual of `i`; `apaśyat` an imperfect of `paś`
        ("pre-2a", "i", "11,i", {1: "itaḥ"}),
        ("ipf-4a", "apaśy", "12,paś", {0: "apaśyat"}),
    ]
    HEADWORDS = {
        "mw": ["bhū", "tatas", "saṃkara", "gata", "yoga", "svabhāva", "tad", "arc", "gam",
               "vac", "kṛ", "tan", "japa", "ati", "bhuva", "tata", "yogatas", "saṃj",
               "japā", "apaśyat", "itas", "ahaṃkāra", "vitṛṣṇā", "kāñcana", "kiṃcana", "pratyañc"],
        "ap90": ["bhū", "kṛ"],
    }

    @classmethod
    def create(cls, path, *, nominals=None, verbs=None, headwords=None):
        connection = sqlite3.connect(path)
        try:
            for table in ("lgtab", "vlgtab"):
                connection.execute(f"CREATE TABLE {table}1 (model VARCHAR(100), stem VARCHAR(100), refs VARCHAR(100), data TEXT)")
                connection.execute(f"CREATE INDEX idx_{table}1_stem_model ON {table}1(stem, model)")
                connection.execute(f"CREATE TABLE {table}2 (key VARCHAR(100), model VARCHAR(100), stem VARCHAR(100))")
                connection.execute(f"CREATE INDEX idx_{table}2_key ON {table}2(key)")
            for table, rows, size in (("lgtab", nominals or cls.NOMINALS, NOMINAL_CELLS),
                                      ("vlgtab", verbs or cls.VERBS, VERBAL_CELLS)):
                for model, stem, refs, cells in rows:
                    connection.execute(f"INSERT INTO {table}1 VALUES (?, ?, ?, ?)",
                                       (model, stem, refs, _paradigm(cells, size)))
                    for form in dict.fromkeys(cells.values()):
                        connection.execute(f"INSERT INTO {table}2 VALUES (?, ?, ?)", (form, model, stem))
            for dictionary, words in (headwords or cls.HEADWORDS).items():
                connection.execute(
                    f'CREATE TABLE "{dictionary}" ("keys_iast" TEXT, "components" TEXT, "lnum" REAL, "cleaned_body" TEXT)'
                )
                connection.executemany(
                    f'INSERT INTO "{dictionary}" VALUES (?, ?, ?, ?)',
                    [(word, "", float(index), "body") for index, word in enumerate(words)],
                )
            connection.commit()
            WordListBuilder.build(connection)
        finally:
            connection.close()
        return Path(path)


def _participle(case, number, gender, participle, conjugation="prim"):
    return f"<pa><na><{case}/><{number}/><{gender}/></na><kr><cj><{conjugation}/></cj><no>{participle}</no></kr></pa>"


PPR_1 = '<ppr gn="1"><para/></ppr>'
PPR_8 = '<ppr gn="8"><para/></ppr>'

HERITAGE_LINES = [
    ## the root gam: a finite form, an absolutive, an infinitive
    '<f form="gacCati"><v><cj><prim/></cj><sys><prs gn="1"><md><pr/></md><para/></prs></sys><np><sg/><trd/></np></v><s stem="gam"/></f>',
    '<f form="gatvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="gam"/></f>',
    '<f form="gantum"><vu><cj><prim/></cj><iv><inf/></iv></vu><s stem="gam"/></f>',
    ## its participles: present (gacchat + i), past (gata - a + vā), gerundive (gantavya - avya + um)
    f'<f form="gacCan">{_participle("nom", "sg", "mas", PPR_1)}<s stem="gacCat"/></f>',
    f'<f form="gacCate">{_participle("dat", "sg", "mas", PPR_1)}{_participle("dat", "sg", "neu", PPR_1)}<s stem="gacCat"/></f>',
    f'<f form="gatas">{_participle("nom", "sg", "mas", "<ppp/>")}<s stem="gata"/></f>',
    f'<f form="gatam">{_participle("acc", "sg", "mas", "<ppp/>")}{_participle("nom", "sg", "neu", "<ppp/>")}<s stem="gata"/></f>',
    f'<f form="gantavyam">{_participle("nom", "sg", "neu", "<pfutp><tav/></pfutp>")}<s stem="gantavya"/></f>',
    ## vac: ukta - a + vā = uktvā
    '<f form="uktvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="vac"/></f>',
    f'<f form="uktas">{_participle("nom", "sg", "mas", "<ppp/>")}<s stem="ukta"/></f>',
    ## kṛ: kurvat - t + nti = kurvanti
    '<f form="kurvanti"><v><cj><prim/></cj><sys><prs gn="8"><md><pr/></md><para/></prs></sys><np><pl/><trd/></np></v><s stem="kf#1"/></f>',
    f'<f form="kurvan">{_participle("nom", "sg", "mas", PPR_8)}<s stem="kurvat"/></f>',
    ## a gerundive in -anīya has no rule
    f'<f form="karaRIyam">{_participle("nom", "sg", "neu", "<pfutp><iya/></pfutp>")}<s stem="karaRIya"/></f>',
    ## tan: tata links through tatvā, and is withheld: `tataḥ` is the indeclinable `tatas`
    '<f form="tatvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="tan"/></f>',
    f'<f form="tatas">{_participle("nom", "sg", "mas", "<ppp/>")}<s stem="tata"/></f>',
    '<f form="tatas"><uf><tasil/></uf><s stem="tad"/></f>',
    ## an adverb in -tas the current tables do not have, given twice
    '<f form="yogatas"><uf><tasil/></uf><s stem="yoga"/></f>',
    '<f form="yogatas"><uf><tasil/></uf><s stem="yoga"/></f>',
    ## the noun bhū, which the current tables do not decline: `bhuvaḥ` is `bhuva` there
    '<f form="Buvas"><na><abl/><sg/><fem/></na><na><gen/><sg/><fem/></na><na><nom/><pl/><fem/></na><na><acc/><pl/><fem/></na><s stem="BU#2"/></f>',
    '<f form="Buvi"><na><loc/><sg/><fem/></na><s stem="BU#2"/></f>',
    '<f form="BUs"><na><nom/><sg/><fem/></na><na><voc/><sg/><fem/></na><s stem="BU#2"/></f>',
    ## a bare stem that is only a vocative and a compound-initial form
    '<f form="nizyanda"><na><voc/><sg/><mas/></na><s stem="nizyanda"/></f>',
    '<f form="nizyanda"><iic/><s stem="nizyanda"/></f>',
    ## the spurious masculine nominative of an X-tā stem, and the real adverb
    '<f form="svaBAvatas"><na><nom/><sg/><mas/></na><s stem="svaBAvatA"/></f>',
    '<f form="svaBAvatas"><uf><tasil/></uf><s stem="svaBAva"/></f>',
    ## the class nasal Huet writes where the tables write saṃ-
    '<f form="saNkaras"><na><nom/><sg/><mas/></na><s stem="saNkara"/></f>',
    ## a root the verb table spells with the class nasal keeps it (`saṃj` is only a headword)
    '<f form="sajati"><v><cj><prim/></cj><sys><prs gn="1"><md><pr/></md><para/></prs></sys><np><sg/><trd/></np></v><s stem="saYj"/></f>',
    ## ṛc is the name Huet files arcati under; in the toy tables it is arc, and
    ## the toy override makes it so
    '<f form="arcati"><v><cj><prim/></cj><sys><prs gn="1"><md><pr/></md><para/></prs></sys><np><sg/><trd/></np></v><s stem="fc#1"/></f>',
    ## `japā` filed with masculine forms of `japa`: a variant stem, no lexeme
    '<f form="japas"><na><nom/><sg/><mas/></na><s stem="japA"/></f>',
    ## a participle `japat` the retries of `japas` reach before `japaḥ`
    f'<f form="japat">{_participle("nom", "sg", "neu", PPR_1)}<s stem="japat"/></f>',
    ## `vitṛṣṇā` filed with the masculine forms of `vitṛṣṇa`: the tables' stem `vi-tṛṣṇā`
    '<f form="vitfzRasya"><na><gen/><sg/><mas/></na><s stem="vitfzRA"/></f>',
    ## a negated participle that is also an imperfect: no lexeme either
    '<f form="apaSyat"><na><nom/><sg/><neu/></na><s stem="apaSyat"/></f>',
    ## the class nasal outside sam-
    '<f form="ahaNkAras"><na><nom/><sg/><mas/></na><s stem="ahaNkAra"/></f>',
    ## renamed `kiṃcana` by the dictionary branch of the nasal rule (`kiñcana` is no
    ## headword): no lexeme, though `kāñcana` is a hit of the tables
    '<f form="kAYcana"><na><acc/><sg/><fem/></na><s stem="kiYcana"/></f>',
    ## renamed `pratyañc` by the reviewed override: a lexeme, as before the rename rule
    '<f form="pratIcas"><na><acc/><pl/><mas/></na><s stem="pratyac"/></f>',
    ## `ita` links to `i` through `itvā` and is withheld: `itaḥ` is the indeclinable `itas`,
    ## which is no hit (the verb table has `itaḥ`) but still a lexical indeclinable
    '<f form="itvA"><vu><cj><prim/></cj><iv><abs/></iv></vu><s stem="i"/></f>',
    f'<f form="itas">{_participle("nom", "sg", "mas", "<ppp/>")}<s stem="ita"/></f>',
    '<f form="itas"><uf><ind/></uf><s stem="itas"/></f>',
    ## a hiatus mark: skipped and counted
    '<f form="go_agram"><na><nom/><sg/><neu/></na><s stem="go_agra"/></f>',
]

## an indeclinable whose form is a preverb: the importer must leave it out of the hit classes
PREFIX_HIT_LINE = '<f form="ati"><uf><ind/></uf><s stem="ati"/></f>'

OVERRIDES = (
    "huet_stem\thomonym\tkind\tlemma\tnote\n"
    "ṛc\t*\troot\tarc\tthe current table files arcati under arc\n"
    "pratyac\t*\tnominal\tpratyañc\tMonier-Williams' name\n"
)


def write_heritage_source(directory, lines=None):
    """The toy XML, gzipped, and its SHA-256."""
    path = Path(directory) / "SL_morph.xml.gz"
    header = ['<?xml version="1.0" encoding="UTF-8"?>', "<forms>"]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(header + list(lines or HERITAGE_LINES) + ["</forms>"]) + "\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()
