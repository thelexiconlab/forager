# Data

Below are descriptions of files which exist in our forager package. Primarily, the fluency list and lexical data are used in the pipeline

### Fluency Lists
The fluency list folder contains fluency data that can be used with our pipeline:
- psyrev_data.txt: the animal fluency data analysed in Hills TT, Jones MN, Todd PM (2012), "Optimal foraging in semantic memory" (the *"psych review"* dataset).
- animals_timings_Lundin_et_al_2023.csv: animal fluency data with response times (in seconds, cumulative), from Lundin et al. (2023), for the timing-based switch methods (`slope_difference` and `pei`).
- animals_sample.txt, foods_sample.txt, occupations_sample.txt: short examples for each domain.

Fluency data files are formatted as follows (see "Input File Format" in the main README):
- The first row is a header. Columns are found by name, not by position: `SID` (or `id`, `subject`, `participant`) and `entry` (or `item`, `word`, `response`) are required; `timepoint` and `time` (or `rt`, `response_time`) are optional
- Each row is one item of a fluency list
- Columns can be delimited by commas, tabs, semicolons, pipes or spaces

You are welcome to place your own fluency data in this folder, as long as they follow this format.

### Lexical Data
The lexical data folder has one folder per domain (`animals`, `foods`, `occupations`). Each holds the following files, listed in its `lexicon.json` (the manifest that forager reads, see `forager/lexicon.py`):
- lexicon.json: the file for each role, the vocabulary versions, the embedding models (with the model name, dimension and the vocabulary they were made for) and the settings of the category check.
- frequencies.csv: the vocabulary, in order, with the Zipf frequency of each word from the `wordfreq` package (two columns, no header; words that wordfreq does not know have 0.0001).
- phonological_matrix_2026-12-21.npz: the N by N phonological similarity between the vocabulary words (normalised edit distance between their pronunciations, 3 decimals), for vocabulary version 2026-12-21. phonological_matrix.npz is the one of the earlier versions, which pronounced words with another method. A matrix is symmetric, so each file holds its upper triangle as whole numbers (similarity x 1000), compressed; `forager.lexicon.read_phonological` reads it.
- gte-large_embeddings.npy: the GTE embedding (`thenlper/gte-large`, 1024 dimensions, float32) of each vocabulary word, embedded as the bare word. The semantic similarity matrix is their cosine, computed when the data load.
- USE_embeddings.npy: the Universal Sentence Encoder embedding (512 dimensions) of each vocabulary word, for `--embeddings use`. They are stored as float32 and read as the decimal values of the earlier USE files, so the similarities (rounded to 3 decimals) are exactly those of forager 2.0.
- vocab_removed_2026-12-20.csv: the words that vocabulary version 2026-12-20 removes from the first vocabulary of the files (2026-10-23), with the reason and, for misspellings and cut-off names, the vocabulary word that replaces them when data are cleaned. Version 2026-12-21 removes the same words.
- vocab_added_2026-12-21.csv (animals only): the 31 words that version 2026-12-21 adds, taken from the earlier vocabulary of the forager website. Their rows are the last rows of the other files. Their USE embeddings are those of the website's earlier data (the same model); their GTE embeddings, frequencies and phonological similarities were made like the others.
- pronunciations_2026-12-21.json, pronunciations.json (earlier versions) and category_terms.txt.gz: see "Category word lists" below.

The embeddings and frequencies are stored once, for all the words of the files. The phonological similarities are stored once for each pronunciation method. A vocabulary version lists the words it removes and the sets of added words it includes; earlier versions leave the added words out. forager drops the rows of the words a version leaves out when the data load, so every other pair of words keeps the same values in every version, and adding words does not change the results of an earlier version. A version can also map misspellings that were never vocabulary words to a vocabulary word (`spelling_fixes` in `lexicon.json`). `--vocab_version` chooses the version (default: the `default_vocab_version` of `lexicon.json`).

The `.npy` and `.npz` files are stored with Git LFS. You can make lexical data for a new category with `create_lexical_data.py` (see the main README).

### Category word lists (vocabulary expansion)
When a fluency item matches no vocabulary word, forager checks whether it belongs to the category before adding it to your local vocabulary, and the cleaning step does not "correct" items that are real English words into other vocabulary words. These checks use the following files in `lexical_data`:
- english_wordnet.txt.gz: the words of Open English WordNet 2026, one synonym group (synset) per line, words separated by `|`.
- \<domain\>/category_terms.txt.gz: known names of members of the category: the domain's word list (below) and the words under the category in WordNet (hyponyms of the synsets named in `lexicon.json`).
- \<domain\>/pronunciations_2026-12-21.json: the pronunciation of each vocabulary word, from the CMU Pronouncing Dictionary one word at a time. For the words it does not have, compounds are split into dictionary words, words without vowels are spelled out, and g2p_en predicts the rest (`pronunciation_method` "words" in `lexicon.json`).
- \<domain\>/pronunciations.json: the pronunciations of the earlier versions, made by looking up each entry without its spaces and splitting it into dictionary entries, single letters included.

In english_wordnet.txt.gz and category_terms.txt.gz, words were lowercased and normalised as forager normalises fluency items, and entries with other characters were left out. The sources and their licences:

- **Open English WordNet 2026** (plain edition, without proper names), https://en-word.net/. Copyright (c) 2019-present, The Open English WordNet Team. Licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. Only the words of each synset are kept, as described above. Open English WordNet is derived from Princeton WordNet; its license notice:

  ```
  This software and database is being provided to you, the LICENSEE, by
  the Open English Wordnet team under the Creative Commons Attribution 4.0
  International License (CC-BY 4.0).

  Open English Wordnet 2026 Copyright 2026 by the Open English Wordnet team.

  Permission to use, copy, modify and distribute this software and
  database and its documentation for any purpose and without fee or
  royalty is hereby granted, provided that you agree to comply with
  the following copyright notice and statements, including the disclaimer,
  and that the same appear on ALL copies of the software, database and
  documentation, including modifications that you make for internal
  use or for distribution.

  WordNet 3.1 Copyright 2011 by Princeton University.  All rights reserved.

  THIS SOFTWARE AND DATABASE IS PROVIDED "AS IS" AND PRINCETON
  UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
  IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PRINCETON
  UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES OF MERCHANT-
  ABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT THE USE
  OF THE LICENSED SOFTWARE, DATABASE OR DOCUMENTATION WILL NOT
  INFRINGE ANY THIRD PARTY PATENTS, COPYRIGHTS, TRADEMARKS OR
  OTHER RIGHTS.

  The name of Princeton University or Princeton may not be used in
  advertising or publicity pertaining to distribution of the software
  and/or database.  Title to copyright in this software, database and
  any associated documentation shall at all times remain with
  Princeton University and LICENSEE agrees to preserve same.
  ```
- **Animals: iNaturalist taxonomy**, English common names of the animal kingdom, from "iNaturalist Taxonomy with vernaculars" (March 2025), https://doi.org/10.5281/zenodo.14975540. CC0 1.0 (public domain dedication).
- **Foods: USDA FoodData Central** food descriptions (SR Legacy 2018-04, Foundation Foods 2026-10-29, FNDDS 2024-10-31). U.S. Department of Agriculture, Agricultural Research Service. FoodData Central, https://fdc.nal.usda.gov/. Public domain (CC0 1.0). The first part of each description is kept ("apples, raw" gives "apples"), and short two-part names are joined ("beans, green" gives "green beans").
- **Occupations: O\*NET job titles.** This product includes information from the O\*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O\*NET® is a trademark of USDOL/ETA. The forager authors have modified all or some of this information: the Job Title, Title and Short Title columns of `job_titles.csv` were merged into one list of lowercased, normalised titles. USDOL/ETA has not approved, endorsed, or tested these modifications.
- **Pronunciations: CMU Pronouncing Dictionary** (as distributed with NLTK), Copyright (C) 1993-2015 Carnegie Mellon University, https://github.com/cmusphinx/cmudict. The phonological similarity matrices are computed from the same pronunciations. In version 2026-12-21, words that are not in it were pronounced with g2p_en 2.1.0 (Kyubyong Park and Jongseok Kim, https://github.com/Kyubyong/g2p, Apache License 2.0), a model trained on it. The dictionary's license:

  ```
  Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions
  are met:

  1. Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
     The contents of this file are deemed to be source code.

  2. Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in
     the documentation and/or other materials provided with the
     distribution.

  This work was supported in part by funding from the Defense Advanced
  Research Projects Agency, the Office of Naval Research and the National
  Science Foundation of the United States of America, and by member
  companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
  the contributions of many volunteers to the expansion and improvement of
  this dictionary.

  THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
  ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
  THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
  PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
  NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
  SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
  DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
  THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
  ```

The category check also uses a zero-shot classification model, MoritzLaurer/deberta-v3-large-zeroshot-v2.0 (MIT license), which is downloaded from Hugging Face on first use and is not included here.

### Norms
The norms folder includes categorization-based norms data, used by the `norms_associative` and `norms_categorical` switch methods: the Troyer norms for animals (animals_snafu_scheme_vocab.csv), extended by Zemla & Austerweil (2018) via SNAFU, and food categories (foods_snafu_scheme_vocab.csv). This is where you can place any categorization data that you would like to perform analysis with.
