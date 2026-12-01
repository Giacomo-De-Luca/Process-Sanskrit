# Process-Sanskrit

Process-Sanskrit is an open-source library for automatic Sanskrit text annotation and inflected dictionary search.

The library has two main use cases: 

1. **Dictionary search:** multi dictionary lookup with grammatical annotation for words exactly as they are written in texts: in **any transliteration format, inflected, compounded and with sandhi**. 
2. **Automatic Text Annotation:** generate automatically version of Sanskrit texts without sandhi and with split compounds, with grammatical annotations and dictionary entries for each word. 

The architecture of the library is based on a cascading approach to Sanskrit text analysis, as described in our NAACL 2025 paper: [*`Accessible Sanskrit: A Cascading System for Text Analysis and Dictionary Access.`*](https://aclanthology.org/2025.alp-1.5/)

The library is one of the main components powering up the [***Sanskrit Voyager*** backend](https://www.sanskritvoyager.com/). It is used for dictionary searches, stemming, and to pre-process texts for the corpus search. 


## Demo:

The library can be employed live on the [***Sanskrit Voyager*** website](https://www.sanskritvoyager.com/).

Select a book or paste some text, click on the words and see the library in action! 

Or search some inflected and sandhi-ed words in the search bar to get the dictionary entries. 

*The following is the Quickstart guide. For a more detailed documentation and advanced features refer to the [documentation website](https://sanskritvoyager.com/docs).* 

## Installation

To install the library use the standard *pip install* command, then call ***update-ps-database*** in the terminal (or `process_sanskrit.update_database()` from Python) to setup the database.

```bash
pip install process-sanskrit
update-ps-database
```

Binary wheels for Linux (x86-64, aarch64), macOS (x86-64, arm64) and Windows
(x86-64) ship the native Rust sandhi splitter, so installing needs no Rust or
C++ toolchain. Building from source requires Rust 1.87 or newer and a C++17
compiler.

***`update-ps-database`*** downloads and setup the database with the dictionaries and the inflection tables (adjusted from [**CLS inflect**](https://github.com/sanskrit-lexicon/csl-inflect)
) in the resources folder (150 mb download, 583 mb uncompressed, released with [Creative Commons NC license](https://creativecommons.org/licenses/by-nc/4.0/)).


```python
import process_sanskrit
process_sanskrit.update_database()   # returns the path of the ready database
```


```python

## if inside jupyter or colab use:

!pip install process-sanskrit
!update-ps-database

```

*only **transliterate** works without the database!*



## Process Function:

The core of the library is the **process** function, that accepts text in Sanskrit as input and executes an entire text processing pipeline for the text.

```python
import process-sanskrit as ps 

ps.process("pratiprasave")
```

Process returns a list that contains for each word contained in the text or compounds: 


1. **Word stem**: ‘pratiprasava’
2. **Grammatical tagging**: masculine noun/adjective ending in a
3. **Case** (for nouns) **or Inflection** (for verbs): [('Loc', 'Sg')]
4. **Inflection table** for the word as a list:  ['pratiprasavaḥ', 'pratiprasavau', 'pratiprasavāḥ', 'pratiprasavam', 'pratiprasavau', 'pratiprasavān', 'pratiprasavena', 'pratiprasavābhyām', 'pratiprasavaiḥ', 'pratiprasavāya', 'pratiprasavābhyām', 'pratiprasavebhyaḥ', 'pratiprasavāt', 'pratiprasavābhyām', 'pratiprasavebhyaḥ', 'pratiprasavasya', 'pratiprasavayoḥ', 'pratiprasavānām', 'pratiprasave', 'pratiprasavayoḥ', 'pratiprasaveṣu', 'pratiprasava', 'pratiprasavau', 'pratiprasavāḥ']
5. **Original word**: 'pratiprasave’
6. **Word Components** according to the Monnier Williams: (in this case none) 'prati—prasava’
7. **Dictionary entries** in XML format. In the form of a dictionary for all the selected dictionaries: {'mw': {'pratiprasava': ['<s>prati—prasava</s> <hom>a</hom>   See under <s>prati-pra-</s> √ <hom>1.</hom> <s>sū</s>.', '<s>prati-°prasava</s> <hom>b</hom>   <lex>m.</lex> counter-order, suspension of a general prohibition in a particular case, <ls>Śaṃkarācārya  </ls>; <ls>Kātyāyana-śrauta-sūtra </ls>, <ab>Scholiast or Commentator</ab>; <ls>Manvarthamuktāvalī, KullūkaBhaṭṭa\'s commentary on Manu-smṛti </ls><info lex="m"/>', '  an exception to an exception, <ls>Taittirīya-prātiśākhya </ls>, <ab>Scholiast or Commentator</ab><info lex="inh"/>', '  return to the original state, <ls>Yoga-sūtra </ls><info lex="inh"/>']}

*Process automatically `detects transliteration scheme` and `transliterate to IAST`. If that is problematic, pre-transliterate to IAST first using the **transliterate** function.* 

*Also, ***the base version of Process is optimised for single words***, - if you have a sentence or book, split by spaces and pass each term to transliterate.* 

*In the online interface it is possible to retrive the entries for the components (in this case **'prati'** and **'prasava'**) by clicking on them. Clicking automatically sends to the dictionary entry of the components.* 


### Dictionary Selection:


The process function returns dictionary entries for the found roots. 

**By default, only the Monnier Williams dictionary is selected.** 

In the following example we search for a word that is not in the MW: 'dvandva'. The process function automatically check if any of the dictionaries has it and automatically select it. In this case the word is found in the Macdonnell dictionary. 


```python
 
import process_sanskrit as ps
print(ps.process('dvandva'))

```

**To use more dictionaries**, process accepts as optional *`arguments`* the dictionary abbreviation. In the following code example we retrieve the entries for the word *'saṃskāra'*  from the *Apte, Cappeller, Grassman, and Edgerton* dictionaries. 


```python 

import process_sanskrit as ps

print(ps.process('saṃskāra', 'ap90', 'cae', 'gra', 'bhs'))



### Available Dictionaries and Abbreviations 

Here is the list of all the currently available dictionaries with the abbreviations:

```
- 'mw': 'Monier-Williams Sanskrit-English Dictionary' ,
- 'ap90': 'Apte Practical Sanskrit-English Dictionary'
- ‘cae': 'Cappeller Sanskrit-English Dictionary'
- 'ddsa': 'Macdonell A Practical Sanskrit Dictionary'
- 'gra': 'Grassmann Wörterbuch zum Rig Veda'
- 'bhs': 'Edgerton Buddhist Hybrid Sanskrit Dictionary'
- 'cped': 'Concise Pali English Dictionary'
```

All the dictionaries are slightly modified version of the *Cologne Digital Sanskrit Dictionaries*, apart from the [The Concise Pali-English Dictionary By Buddhadatta Mahathera](https://buddhistuniversity.net/content/reference/concise-pali-dictionary). The Pali dictionary was added in to handle words that appears in the late Buddhist authors. 

```
Cologne Digital Sanskrit Dictionaries, version 2.7.286,
Cologne University, accessed on February 19, 2025,
https://www.sanskrit-lexicon.uni-koeln.de
```

### Stemming:

The process function can be used just for simple sandhi/compound split and stemming, adding the optional flag: *mode=’roots’*.

```python
import process_sanskrit as ps

print(ps.process('yamaniyamāsanaprāṇāyāmapratyāhāradhāraṇādhyānasamādhayo', mode='roots'))

## output:
## ['yama', 'niyama', 'asana', 'prāṇāyāma', 'pratyāhāra', 'dhāraṇa', 'dhyāna', 'samādhi']
```



*In case of ambiguity the process function does not select between the two (or three) possibilities, but returns all of them.*

### Lemmas for search and indexing:

With *mode='lemmas'* the same analysis comes back in a shape that can be used directly as a search-index query. There is one item per word of the input, in order. The **parts** of a word are all required; the **lemmas** of a part are alternatives.

```python
import process_sanskrit as ps

print(ps.process('yogaścittavṛttinirodhaḥ upagacchati', mode='lemmas'))

## output:
## [{'word': 'yogaścittavṛttinirodhaḥ', 'parts': [
##      {'form': 'yogaḥ',      'lemmas': ['yoga', 'yogas']},
##      {'form': 'cittavṛtti', 'lemmas': ['cittavṛtti'], 'members': ['citta', 'vṛtti']},
##      {'form': 'nirodhaḥ',   'lemmas': ['nirodha']}]},
##  {'word': 'upagacchati', 'parts': [
##      {'form': 'upa',      'lemmas': ['upa']},
##      {'form': 'gacchati', 'lemmas': ['gam', 'upagam']}]}]
```

A preverb is a part of its own, so a search for `gam` finds every preverb compound of it. The part after the preverb also carries `upagam`, the compound they make as Monier-Williams spells it, which ties the preverb to its verb. A word that cannot be analysed comes back as a part with an empty *lemmas* list, so the caller can index its surface form instead of a guess. See [documentation/lemma-mode.md](documentation/lemma-mode.md).

### Long texts:

The input is never truncated. A text longer than *max_length* (100 characters by default) is analysed word by word and the results are combined; *mode='lemmas'* always works word by word. See [documentation/long-input.md](documentation/long-input.md).


### Transliteration:

The library offers a function to transliterate texts with auto-detection for the transliteration input format. This function is a slight adaptation from [*Indic-Transliteration Detect*](https://github.com/indic-transliteration/detect.py).

```python
import process_sanskrit as ps

# Transliteration
print(ps.transliterate("patañjali", "DEVANAGARI")) ## IAST 
print(ps.transliterate("pataJjali", "DEVANAGARI")) ## HK format

## same output:
## पतञ्जलि

## In case you need to manually select the input scheme, 
## force it using the optional 'input_scheme' flag
## the scheme it's not case sensitive (slp1=SLP1): 

print(ps.transliterate('pataYjali', 'tamil', input_scheme='slp1'))

## output: பதஞ்ஜலி
```

`process` takes the same optional `input_scheme`. Auto-detection cannot tell the
ASCII schemes apart on short words, so pass the scheme when you know it:

```python
ps.process("Darma", mode="roots")                       ## read as HK: ['ḍa', 'ma']
ps.process("Darma", input_scheme="slp1", mode="roots")  ## [('dharma', 'dharman')]
```

### Dictionary Search:

The library provides the *dict_search* function to retrieve dictionary entries. 

Pass to the dict_search a list of strings to be searched on and (optionally) a list of dictionary tags. 

```python
import process_sanskrit as ps

## unlike the process function, the dict_search wants the input in IAST format. 

# example usage for Dictionary lookup
ps.dict_search(['pratiprasava', 'saṃskāra'])

# after a list of entries, optionally add dictionary tags to search in multiple dictionaries. 

# search in Edgerton Buddhist Hybrid Sanskrit Dictionary
# and Grassmann Wörterbuch zum Rig Veda:
ps.dict_search(['pratiprasava', 'saṃskāra'], 'gra', 'bhs')
```

*The library automatically handles the fact that the Apte records nominatives instead of un-inflected stems (i.E. yogaḥ instead of yoga)*. 

### ProcessBYT5

Experimental function: segments the text with the BYT5 model, then sends each
word to the process function for stemming and grammatical results. The model
needs *torch* and *transformers*, which the base package does not install, so
this one feature needs the `byt5` extra:

```bash
pip install process-sanskrit[byt5]
```

```python
from process_sanskrit.functions.processBYT5 import processBYT5

processBYT5('śrutam āgamavijñānaṃ tat sāmānyaviṣayam')
```

## Sources:

**CLS inflect** for the inflection tables: [https://github.com/sanskrit-lexicon/csl-inflect](https://github.com/sanskrit-lexicon/csl-inflect)

<!-- DRAFT: the licence wording below is the owner's to approve -->
**The Sanskrit Heritage morphology** of Gérard Huet, for the forms the inflection
tables lack (participles, irregular stems, absolutives, infinitives, adverbs in
`-tas`): the morphology of the Sanskrit Heritage Dictionary 3.84 (2026-09-30),
© Gérard Huet 1994-2026, distributed under the Lesser General Public Licence for
Linguistic Resources (LGPLLR), from
[https://sanskrit.uohyd.ac.in/SKT/xml.html](https://sanskrit.uohyd.ac.in/SKT/xml.html).
It is imported into the `heritage_*` tables of the database, which remain under
its terms. See [documentation/heritage-morphology.md](documentation/heritage-morphology.md).

The **Sanskrit Parser** library by Karthik Madathil handles part of the Sandhi Splitting: [https://github.com/kmadathil/sanskrit_parser](https://github.com/kmadathil/sanskrit_parser)

Since v1.5 a reduced, split-only copy of it is vendored under
`process_sanskrit/splitter/` (MIT licensed, and gratefully used). The sandhi
splitting behaviour is unchanged — it is verified split-for-split against the
original. See [documentation/sandhi-splitter.md](documentation/sandhi-splitter.md)
for what was kept, what was dropped, and why.

The split scorer uses a **word2vec model trained on the Digital Corpus of Sanskrit
(DCS)**, also from the Sanskrit Parser project: [http://www.sanskrit-linguistics.org/dcs/](http://www.sanskrit-linguistics.org/dcs/)

The **BYT5 model** used in the experimental version of the process function is from the [https://huggingface.co/buddhist-nlp/byt5-sanskrit](https://huggingface.co/buddhist-nlp/byt5-sanskrit) discussed in the paper: 

**One Model is All You Need: ByT5-Sanskrit, a Unified Model for Sanskrit NLP Tasks**

[Sebastian Nehrdich](https://arxiv.org/search/cs?searchtype=author&query=Nehrdich,+S), [Oliver Hellwig](https://arxiv.org/search/cs?searchtype=author&query=Hellwig,+O), [Kurt Keutzer](https://arxiv.org/search/cs?searchtype=author&query=Keutzer,+K)

[https://arxiv.org/abs/2409.13920](https://arxiv.org/abs/2409.13920)
