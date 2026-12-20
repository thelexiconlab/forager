# Data

Below are descriptions of files which exist in our forager package. Primarily, the fluency list and lexical data are used in the pipeline

### Fluency Lists
The fluency list folder contains existing fluency list data that can be utilized with our pipeline. We provide two initial datasets, including the *"psych review"* dataset, which is the original dataset used in analysis in Hills TT, Jones MN, Todd PM (2012). The second dataset, is a clinical dataset from a Dartmouth Study. 

Fluency Lists should be formatted as follows:
- There are no headers in the data files
- There are two columns. The first column is the Subject ID. The second column is a fluency list item
- Each row represents a singular fluency list item from a fluency list
- Columns are delimited by a tabspace ('\t')

You are welcome to place your own fluency data in this folder, as long as they follow the specified format.

### Lexical Data
The lexical data folder contains multiple forms of lexical data. 

These include the following:
- frequencies.csv : This contains frequency data for our large set of animals. These are derived from Google Books ngrams dataset.
- phonmatrix.csv : This contains an N by N sized matrix containing the phonological similarity between items in the set of animals we have in our data. 
- semantic_embeddings.csv: This contains a set of the original word2vec embeddings for the animals items, by which the similarity matrix is calculated.
- similaritymatrix.csv:  This contains an N by N sized matrix containing semantic similarity between items in the set of animals we have in our data. 

You can provide your own lexical data too, which we provide functions for. However, it should follow similar format to the outline data. 

### Category word lists (vocabulary expansion)
When a fluency item matches no vocabulary word, forager checks whether it belongs to the category before adding it to your local vocabulary, and the cleaning step does not "correct" items that are real English words into other vocabulary words. These checks use the following files in `lexical_data`:
- english_wordnet.txt.gz: the words of Open English WordNet 2026, one synonym group (synset) per line, words separated by `|`.
- \<domain\>/category_terms.txt.gz: known names of members of the category: the domain's word list (below) and the words under the category in WordNet (hyponyms of the synsets named in `lexicon.json`).
- \<domain\>/pronunciations.json: the CMU Pronouncing Dictionary pronunciation used for each vocabulary word.

In both files, words were lowercased and normalised as forager normalises fluency items, and entries with other characters were left out. The sources and their licences:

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
- **Pronunciations: CMU Pronouncing Dictionary** (as distributed with NLTK), Copyright (C) 1993-2015 Carnegie Mellon University, https://github.com/cmusphinx/cmudict. The phonological similarity matrices are computed from the same pronunciations. Its license:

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

### Misc 
The misc folder includes miscellaneous data needed for any testing, methods, etc. For the most part, this folder is not used. 

### Norms
The norms folder includes any categorization-based norms data, such as the Troyer Norms (which we include by default). This is where you can place any categorization data that you would like to perform analysis with.
