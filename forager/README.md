# Package Contents

### switch.py

This contains switch functions that can be utilized to provide switch vectors to the foraging models. If new switch methods are created, they should be added here, ideally with the same format

Currently this includes:

- Similarity Drop (switch_simdrop)
- Norms-based Associative (switch_norms_associative)
- Norms-based Categorical (switch_norms_categorical)
- Multimodal Similarity Drop (switch_multimodal)
- Delta Similarity (switch_delta)
- Multimodal Delta (switch_multimodaldelta)
- Slope Difference (switch_slope_difference)
- Probabilistic Evidence Integration / PEI (switch_pei)

### foraging.py

This contains foraging functions that an be used to perform analysis on fluency lists. If new foraging models are proposed, they should be added here, ideally with the same functional format.

Currently this includes:

- Static Foraging Model (model_static)
- Dynamic Foraging Model (model_dynamic)
- Phonological Static Foraging Model (model_pstatic)
- Phonological Dynamic Foraging Model (model_pdynamic)

### cues.py

This contains all functions that are used to get information about different cues used in analysis (semantic, phonological, frequency). If new functions are created to develop cues, they should be added here.

Currently this includes:

- Getting history variables for running foraging models (create_history_variables)
- Getting Labels and Frequency Data (get_labels_and frequency)
- Creating Semantic Matrix from Embeddings (create_semantic_matrix)
- Phonological Matrix Functions (phonology_funcs)

### frequency.py

This contains functions for getting word frequency values (Zipf frequencies) with the `wordfreq` package.

### lexicon.py

This loads the lexical data of a domain (`load_lexicon`): the vocabulary and frequencies, the phonological similarities, and the embeddings named by `--embeddings`, whose cosine gives the semantic similarities. The files of each domain are listed in its `lexicon.json` (see `data/README.md`), together with its vocabulary versions (`read_vocab`, `removed_words`, `vocab_fixes`). It also reads and writes the compact phonological matrix files (`read_phonological`, `write_phonological`). It only needs numpy and pandas.

### embeddings.py

This embeds words with GTE (`thenlper/gte-large`, through sentence-transformers) or the Universal Sentence Encoder (tensorflow), for `create_lexical_data.py` and for vocabulary expansion. Neither library is needed to run forager on the lexical data we provide.

### category.py

This decides whether a word is a member of a domain's category: it is in the domain's list of known members, or a zero-shot classification model accepts it (`CategoryChecker`). It also gives the known words (Open English WordNet and the category members) that the cleaning step does not treat as typos.

### additions.py

This keeps the words added to a user's local vocabulary (`AdditionsStore`, stored outside the repository, see the main README) and runs vocabulary expansion for one CLI run (`VocabSession`). `manage_vocab.py` uses it to list, add and remove added words.

### utils.py

This contains all helper functions needed in our work. It currently contains the prepareData function which helps with making fluency data amenable to our package/analysis pipeline, and `clean_fluency_data`, the input cleaning that prepareData uses. The block between the `BEGIN shared input cleaning` and `END shared input cleaning` comments must stay byte-identical to the one in forager-web's `forager/utils.py`.
