# forager [version 2.0]

**NOTE**: If you are looking for the original version of *forager*, please refer to the [v1 release](https://github.com/thelexiconlab/forager/releases/tag/v1).

`forager` is a Python package for analyzing verbal fluency data and implementing models of memory search. The package can be used for obtaining automated cluster/switch designations for verbal fluency lists, as well as for implementing optimal foraging models on verbal fluency data. The package includes a command-line as well as a web interface for executing the models on fluency data.

The details below describe how to install and use the package from the command line. For *animals* data, you can also use `forager` through the [web interface](https://forager.research.bowdoin.edu/).

## Installation:

In order to install the package as is , there are two options

### Recommended Installation

To install the broader package, including command-line interfacable programs along with metadata, we encourage you to use the following installation instructions:

    1. Clone this github repository to a home directory of your choice``        git clone https://github.com/thelexiconlab/forager.git        ``

    2. Change into the cloned repository and install the requirements:``        cd forager && pip install -r requirements.txt        ``

    3. From the repository folder, execute the run_foraging.py file to utilize the command line interface
    ``        python run_foraging.py --data <datapath> --pipeline <usecase> --model <modelname> --switch <switchmethod> --domain <domainname>         ``

### Alternative Installation

In order to install the package without auxilliary files, you can also install with the following command
    ``    pip install git+https://github.com/thelexiconlab/forager    ``
We also provide a conda environment yaml file for those who wish to use the package with conda. You can install the conda environment with the following command
    ``    conda env create -f environment_forager.yml    ``

## Installation Requirements

Requires Python 3.11 or later (tested with Python 3.11).

Requirements (see `requirements.txt`):

- nltk>=3.8
- numpy>=1.23.2
- pandas>=1.5
- pytest>=7.0
- scipy>=1.9.2
- tqdm>=4.64
- wordfreq>=3.1

## Input File Format

The input data file should be a delimited text file (CSV, TSV, TXT, etc.) with a header row. Columns are detected by name (case-insensitive), not by position. Accepted delimiters include commas, tabs, semicolons, pipes, and spaces.

| Column        | Required | Aliases                              | Description                                                                                |
| ------------- | -------- | ------------------------------------ | ------------------------------------------------------------------------------------------ |
| `SID`       | Yes      | `id`, `subject`, `participant` | Participant ID                                                                             |
| `entry`     | Yes      | `item`, `word`, `response`     | Response item (word produced by the participant)                                           |
| `timepoint` | No       |                                      | Timepoint identifier for grouping multiple lists per participant                           |
| `time`      | No       | `rt`, `response_time`            | Response time for each item (required for `slope_difference` and `pei` switch methods) |

Example with required columns only:

```
SID,entry
1,dog
1,cat
1,horse
2,lion
2,tiger
```

Example with timing data:

```
SID,entry,time
1,dog,2.1
1,cat,4.3
1,horse,8.7
2,lion,1.9
2,tiger,3.5
```

## Usage:

In order to utilize the package, there are a few key parameters that must be satisfied

    1. data : The --data flag requires you to specify the path to the fluency list file that you would like to execute foraging methods on

    2. pipeline: The --pipeline flag requires you to execute one of four branches of the pipeline
        a. evaluate_data : passes the data through the pipeline to determine if there are any modifications needed to enable use by the rest of the pipeline
        b. lexical : provides the corresponding lexical information about data contained in fluency lists (e.g. semantic similarity, phonological similarity, word frequency).
    c. switches : provides the coding of switches for the given fluency lists data depending on the designated method.
        d. models: fits the data according to the selected model(s) and switch method(s)

    3. model: The --model flag requires you to pass one of the following arguments, to run corresponding model(s) you would like to execute.
        a. static
        b. dynamic
        c. pstatic
        d. pdynamic
        e. all

    4. switch: The --switch flag requires you to pass one of the following arguments to utilize corresponding switch method(s) in the model selected
        a. simdrop
        b. multimodal
        c. norms_associative
        d. norms_categorical
        e. delta
        f. multimodaldelta
        g. slope_difference
        h. pei
        i. all

    5. domain: The --domain flag requires you to specify which domain the data is from, so that the appropriate lexical metrics can be used. Currently, forager supports three domains:
        a. animals
        b. foods
        c. occupations

    6. time_type (optional): The --time_type flag specifies the format of timing data in your input file
        a. cumulative (default)
        b. irt (inter-response time)

    7. time_units (optional): The --time_units flag specifies the units of timing data
        a. s (seconds, default)
        b. ms (milliseconds)

    8. parallel (optional): The --parallel flag enables multiprocessing to process subjects in parallel (switches and models pipelines)

    9. n_workers (optional): The --n_workers flag specifies the number of parallel workers (default: number of physical CPU cores). Requires --parallel

    10. pei_alpha, pei_beta, pei_prior (optional): The --pei_alpha, --pei_beta and --pei_prior flags fix the corresponding PEI parameter to a single value. Each flag that is omitted keeps the full grid for that parameter (alpha and beta: 0.0 to 1.0 in steps of 0.1; prior: 0.1 to 0.9 in steps of 0.1), so passing all three runs a single PEI configuration. alpha and beta must be in [0, 1]; prior (the prior probability of clustering) must be in (0, 1)

    11. alpha, rise, fall (optional): The --alpha flag fixes alpha for the multimodal and multimodaldelta methods, and the --rise and --fall flags fix the thresholds for the delta and multimodaldelta methods. Each flag that is omitted keeps the full grid for that parameter (alpha: 0.0 to 1.0 in steps of 0.1; rise and fall: 0.0 to 1.0 in steps of 0.25). All values must be in [0, 1]

    12. remove_repeats (optional): The --remove_repeats flag removes consecutive repeats of an item within a list (e.g. "cat, cat" becomes "cat"). Repeats are found after matching items to the vocabulary, so a misspelled repeat ("zebra, zebrra") also counts. Without the flag, repeats are kept and listed in evaluation_results.csv

    13. corrections (optional): The --corrections flag takes the path to a file with two columns (with a header): an item as written in your data and its replacement, e.g. "doogang,dugong". These replacements are applied before items are matched to the vocabulary

    14. embeddings (optional): The --embeddings flag chooses the word embeddings for the semantic similarities: 'use' (Universal Sentence Encoder, the default) or 'gte' (thenlper/gte-large; available for animals). The embedding model, the vocabulary version and a fingerprint of the vocabulary are saved in run_info.json in the results

    15. seed (optional): The --seed flag sets the seed for the start values of the model fits (default: 0). The same file and seed give the same betas, with or without --parallel

Below are sample executions to execute the code, on example data we provide with our package:

1. Running the `evaluate_data` branch of the pipeline

   ```
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline evaluate_data --domain animals
   ```
2. Running the `lexical` branch of the pipeline

   ```
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline lexical --domain animals
   ```
3. Running the `switches` branch of the pipeline

   ```
   # single switch method
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline switches --switch simdrop --domain animals

   # all switch methods
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline switches --switch all --domain animals

   # PEI with a single parameter combination (requires timing data)
   python run_foraging.py --data data/fluency_lists/animals_timings_Lundin_et_al_2023.csv --pipeline switches --switch pei --domain animals --pei_alpha 0.8 --pei_beta 0.9 --pei_prior 0.5

   # PEI with alpha and prior fixed, over the full beta grid
   python run_foraging.py --data data/fluency_lists/animals_timings_Lundin_et_al_2023.csv --pipeline switches --switch pei --domain animals --pei_alpha 0.8 --pei_prior 0.5
   ```
4. Running the `models` pipeline

   ```
   # single model and all switch methods
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model dynamic --switch all --domain animals

   # all models and single switch method
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model all --switch simdrop --domain animals

   # all models and all switch methods
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model all --switch all --domain animals

   # parallel execution (uses all physical CPU cores)
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model all --switch all --domain animals --parallel

   # parallel execution with specific number of workers
   python run_foraging.py --data data/fluency_lists/psyrev_data.txt --pipeline models --model all --switch all --domain animals --parallel --n_workers 4
   ```

## Functionality

### Outputs

Different output files are generated when forager is run, based on the use case:

- **Evaluate/Check Data**: If the user first evaluates the data they wish to analyze, the following files will be available for download via a `.zip` file:

  - `evaluation_results.csv`: This file will contain the results from *forager*'s evaluation of all the items in the data against its own vocabulary. The `evaluation` column in the file will describe whether an exact match to the item was found (FOUND), or a reasonable replacement was made (REPLACE), and how the OOV items were handled based on the user-specified policy (EXCLUDE/TRUNCATE/UNK). The `replacement` column in the file will describe the specific replacements made to the items. The `cleaned` column shows the item after normalisation, `reason` says why an item was flagged (`empty`, `short`, `repeat`, `oov`, `ambiguous`, or `after_oov` for items removed by truncation), `match` says how a match was found (`exact`, `spacing`, `plural`, `typo` or `user`), `candidates` lists the equally close vocabulary words of an ambiguous item, and `repeat` is True for every consecutive repeat, whether it was kept or removed.
  - `processed_data.csv`: This file will contain the final data that will be submitted for further analyses to *forager*. Users should carefully inspect this file to ensure that it aligns with their expectations, and make changes if needed.
  - `forager_vocab.csv`: This file contains the vocabulary used by *forager* to conduct the evaluation. We provide this file so that users can make changes to their data if needed before they proceed with other analyses.
- **Get Lexical Values**: If the user selects this option, the following files will be available for download via a `.zip` file:

  - `lexical_results.csv`: This file contains item-wise lexical metrics (semantic similarity, phonological similarity, and word frequency). The semantic and phonological similarities indicate the similarity between the previous item and current item (the first item will have an arbitrary value of .0001),  whereas the frequency values indicate the frequency of the current item in the English language (Zipf frequency from the `wordfreq` package). When timing data is provided, this file also includes: `Cumulative_IRT` (cumulative response time in seconds), `IRT` (inter-response time in seconds, where the first item's IRT equals its cumulative time), and `Slope_Difference` (the difference between actual and predicted retrieval rates from an exponential fit; NaN for the first item).
  - `individual_descriptive_stats.csv`: This file contains some aggregate metrics at the participant level such as total number of items produced, as well as means/SDs of semantic similarity, phonological similarity, and word frequency.
  - The three files from the evaluation phase
- **Get Switches**: If the user selects this option, the following files will be available for download via a `.zip` file:

  - `switch_results.csv`: This file contains the item-level cluster/switch designations for each method. A switch is indicated by a 1, and a cluster is indicated by a 0. A value of 2 either denotes the first item in the list or the last item(s) for switch methods that rely on previous/subsequent items (i.e., no switch/cluster prediction can be made). The `PEI_Cluster_Probability` column contains, for PEI rows, the posterior probability that the item continues a cluster, P(cluster); the probability of a switch is 1 − P(cluster), and an item is coded as a switch when P(cluster) < 0.5. The column is empty (NaN) for the first item of each list, for PEI boundary cases (code 2), and for rows of all other switch methods.
  - `lexical_results.csv`: This file will be identical to the one generated in the **Get Lexical Values** option.
  - `individual_descriptive_stats.csv`: In addition to the metrics available from lexical results (mean/SD of lexical values and number of items), this file will also contain the total number of switches and the mean/SD of cluster size for each switch method. A switch item starts a new cluster, so it counts towards the next cluster, not the previous one.
  - `aggregate_descriptive_stats.csv`: This file will contain mean/SD for the number of switches (aggregated across all participants) for each switch method.
  - The three files from the evaluation phase
- **Get Models**: If the user selects this option, they will be redirected to a Colab notebook, where they can upload their data and run the models. In addition to the files generated in the **Get Switches** option, the following files will be available for download via a `.zip` file:

  - `model_results.csv`: This file will contain the model-based negative log-likelihoods for the selected models, as well as the best-fitting parameter values for semantic, phonological, and frequency cues for each model, at the subject level.e
  - `aggregate_descriptive_stats.csv`: In addition to the metrics available from the **Get Switches** option, this file will also contain the mean/SD values of the parameters (aggregated across all participants) for each model and switch method.

### Semantic Foraging Models

The source code for these models can be found inside `forager/foraging.py`. We currently implement four types of semantic foraging models, which can be executed by passing the corresponding model name to the ``--model`` flag in the command line interface. The models are as follows:

- Static Model
  - the original static model (``static``) executes foraging where all transitions are based on the same set of cues over the entire retrieval interval, effectively ignoring the patchy structure of the memory retrieval environment. All transitions are based on a combined product of semantic similarity and word frequency. The static foraging model was introduced in Hills TT, Jones MN, Todd PM (2012).
- Dynamic Model
  - the original dynamic model (``dynamic``) executes foraging by employing a clustering and switching mechanism that exploits the patchy structure of memory. The dynamic model utilizes word frequency and semantic similarity during within-clustering transitions, and word frequency during between-cluster transitions. Cluster and switching behavior is captured via the ``switchvals`` parameter, which can be calculated by the provided switch methods in the package. The static foraging model was introduced in Hills TT, Jones MN, Todd PM (2012).
- Phonological Static Model
  - the phonological static model (``pstatic``) is an extension of the static model, where all transitions are based on a combined product of semantic similarity, word frequency, and phonological similarity. The phonological static model was introduced in Kumar AA, Lundin NB, & Jones MN (2022)
- Phonological Dynamic Model
  - the phonological dynamic (``pdynamic``) model has 3 versions, indexed by the ``phoncue`` parameter. The "local" model uses frequency, semantic, and phonological similarity during within-cluster transitions and frequency during between-cluster transitions. The "global" model uses frequency, semantic, and phonological similarity during within-cluster transitions, and frequency and phonological similarity during between-cluster transitions. Finally, the "switch" model uses only semantic similarity and frequency during within-cluster transitions and phonological similarity and frequency for between-cluster transitions. By default, if using run_foraging.py, if ``pdynamic`` is passed to --model flag, it will execute all three versions of the model. The phonological dynamic model was introduced in Kumar AA, Lundin NB, & Jones MN (2022)

### Switch Methods

The source code for these methods can be found inside `forager/switch.py`. We currently implement seven types of switch methods, which can be executed by passing the corresponding switch name to the ``--switch`` flag in the command line interface. The methods are as follows:

- Similarity Drop
  - the similarity drop switching method (``simdrop``) is based on a switch heuristic used in Hills TT, Jones MN, Todd PM (2012) to mimic optimal foraging behavior. A switch is predicted within a series of items A,B,C,D after B if S(A,B) > S(B,C) and S(B,C) < S(C,D).
- Norms-based Associative
  - the norms-based associative switching method (``norms_associative``) adapts the categorization norms proposed by Troyer, AK, Moscovitch, M, & Winocur, G (1997), subsequently extended by Zemla & Austerweil (2018) via SNAFU. Switches are predicted when the current item does not share categories with the preceding item.
- Norms-based Categorical
  - the norms-based categorical switching method (``norms_categorical``) is based on the same categorization norms, but switches are predicted when the current item does not share categories with all items in the preceding cluster. See Hills et al. (2015) for more details.
- Multimodal Similarity Drop
  - the multimodal similarity drop switching method (``multimodal``) is a switch method developed to include phonological similarity into the switch heuristic proposed by Hills TT, Jones MN, Todd PM (2012). It includes an alpha parameter which dictates the weighting of semantic versus phonological similarity in switching from cluster to cluster.
- Delta Similarity
  - the delta similarity switching method (``delta``) is a switch method proposed by Lundin et al. (2023) to bypass the limits of the similarity drop switching method by allowing for consecutive switches and accounting for small dips in similarity that similarity drop may deem as a switch. This is done through the inclusion of z-scoring semantic similarity across all transitions in a list, and the inclusion of rise and fall threshold parameters to control clustering and switching via thresholding on z-score similarity values.
- Multimodal Delta
  - the multimodal delta switching method (``multimodaldelta``) is a switch method developed to include phonological similarity into the delta similarity switching method proposed by Lundin et al. (2023). It includes an alpha parameter which dictates the weighting of semantic versus phonological similarity in switching from cluster to cluster.
- Slope Difference
  - the slope difference switching method (``slope_difference``) fits an exponential model to cumulative word count vs response time, and predicts a switch when the actual retrieval rate falls below the predicted rate (negative slope difference). This method was implemented following the procedure described in Bushnell et al. (2022). It requires cumulative response times in seconds, specified via a timing column in the input data.
- Probabilistic Evidence Integration (PEI)
  - the PEI switching method (``pei``) is a Bayesian method that combines similarity-based evidence with temporal evidence from the slope difference method using log-odds integration. It requires cumulative response times in seconds and at least one similarity measure (semantic, phonological, or both). The method uses an alpha parameter to weight semantic vs. phonological similarity, a beta parameter to weight similarity-based vs. temporal evidence, and a prior parameter, the prior probability of clustering. An item is coded as a switch when its posterior probability of clustering is below 0.5; this posterior is reported in the `PEI_Cluster_Probability` column of `switch_results.csv`.

### Cues (Semantic, Phonological, and Frequency Matrix) Generation

The source code for these methods can be found inside `forager/cues.py`. We currently implement three types of cue generation methods, which are as follows:

Semantic Similarity Matrix Generation

- The semantic similarity matrix is the pairwise cosine similarity of the word embeddings of all items in the vocabulary, computed when the lexical data are loaded (`forager/lexicon.py`). Each domain folder in `data/lexical_data/` has a `lexicon.json` file that lists its vocabulary, frequency, phonological and embedding files. The USE similarities are rounded to 3 decimals, as in the earlier USE similarity matrices.

Phonological Matrix Generation

- The phonological similarity matrix computes the pairwise normalized edit distance between the phonemic transcriptions of all items in the space indexed by a list (``labels``). Phonemic transcriptions are obtained via CMUdict, which uses Arpabet phonemic transcriptions.

Frequency Data Generation

- A table of item frequencies is generated with the `wordfreq` package (see `forager/frequency.py`): each item in the embedding labels gets its Zipf frequency (a log10 scale), and items with a frequency of 0 are set to 0.0001. These values are the frequency metrics used later by the models.

History Variabile Creation:

- History variables is a utility function that keeps track of lexical metrics (frequency, semantic, and phonological similarity) within a given fluency list. Specifically, the function uses underlying semantic and phonological similarity matrices as well as word frequency, and returns the similarites between consecutive items within a specific fluency list.

### Lexical Metrics (Embeddings and Frequency)

We also provide functions to obtain embeddings and frequency data for a given vocabulary set. The source code for these methods can be found inside `forager/embeddings.py` and `forager/frequency.py`.

Embeddings

- `forager/embeddings.py` embeds words with GTE (`thenlper/gte-large`, through sentence-transformers) or the Universal Sentence Encoder (the model trained with a deep averaging network (DAN) encoder). Running forager on the lexical data we provide needs neither. To make new embeddings, install the optional dependencies (`pip install 'forager[gte]'` or `pip install 'forager[use]'`) and run `create_lexical_data.py`, e.g. `python create_lexical_data.py --domain animals --embeddings gte`. This saves the embeddings as a `.npy` file in the domain folder and lists them in its `lexicon.json`.

Frequency

- We use the `wordfreq` package to obtain zipfian frequency values for a given vocabulary set.

### Util Functions (Data Preprocessing)

The source code for this data preprocessing method can be found inside `forager/utils.py`.

**prepareData function**

- The data preparation function cleans and reformats the fluency list data provided by the user.
- It takes in a path to a delimited data file (CSV, TXT, TSV, etc.). The first row is assumed to be a header. Columns are mapped by header name (case-insensitive), not by position. Required columns are `SID` (participant ID) and `entry` (response item). Optional columns are `timepoint` (for grouping multiple lists per participant) and `time` (response times for timing-based switch methods). Accepted delimiters include commas, tabs, semicolons, pipes, and spaces.
- When a `time` column is present, the timing format and units can be specified via the `--time_type` (`cumulative` or `irt`) and `--time_units` (`s` or `ms`) flags. Timing data is required for the `slope_difference` and `pei` switch methods. Inter-response times are added up within each list before items are removed during cleaning, so removed items still count towards the times of later items. The timing methods cannot use a list with a missing or non-numeric time, a time earlier than the one before it, or two items with the same time: every item of such a list is coded 2 (undefined) by `slope_difference` and `pei`, and the evaluation message names these lists.
- Rows with a missing `SID` or `entry` are removed. Entries are normalised: accents are removed, letters are lowercased, only letters, digits, spaces, hyphens, apostrophes and `&` are kept (underscores become spaces), and repeated spaces are collapsed. Entries of one character or fewer are then removed.
- Each entry is matched against the vocabulary used in the lexical metrics, in this order: an exact match; a match that differs only in spaces, hyphens or apostrophes (`polarbear`, `polar-bear` → `polar bear`); a regular plural (`cats` → `cat`); and a likely typo, the closest vocabulary word within 1 edit for entries of 3–4 characters, 2 edits for 5–9 characters and 3 edits for 10 or more (insertions, deletions, substitutions and swaps of adjacent letters). If two or more vocabulary words are equally close (e.g. "mose": moose, mouse, mole), the item is not replaced: it is marked `ambiguous`, its candidates are listed in the evaluation results, and it is handled like an OOV item. To choose a replacement, add it to a `--corrections` file. Single words that are common English words (Zipf frequency of 3 or more in the `wordfreq` package, e.g. "then" or "plot") are not treated as typos, so they are not replaced by a similar-looking animal. Replacements from a `--corrections` file are applied before matching.
- Consecutive repeats within a list are flagged in the evaluation results (`repeat` column), and removed from the processed data with `--remove_repeats`; removed repeats stay in the evaluation results.
- To handle items with no match or an ambiguous match (OOV items), the user will be given three options. First, they can *truncate* the fluency list at the first occurrence of such a word. Second, they can *exclude* any such words but continue with the rest of the list, as if that word was never produced. Third, the word can be assigned a mean semantic vector (denoted by *UNK*), mean phonological similarity, and 0.0001 frequency. *UNK* is added to the lexical data when the data use it: its semantic similarity to each word is the cosine with the mean of all word embeddings, and its phonological similarity to each word is the mean of the phonological matrix.
- A file outlining the edits made to the original data will be saved. The fluency data is then reformatted into a list of tuples, each containing the participant ID and the corresponding fluency list.

## Development Notes

## References

Please cite the following work if you use the package:

- Bushnell, J., Svaldi, D., Ayers, M. R., Gao, S., Unverzagt, F., Del Gaizo, J., Wadley, V. G., Kennedy, R., Goñi, J., & Clark, D. G. (2022). A comparison of techniques for deriving clustering and switching scores from verbal fluency word lists. *Frontiers in Psychology*, *13*, 743557.
- Kumar, A. A., Apsel, M., Zhang, L., Xing, N., & Jones, M. N. (2023). forager: A Python package and web interface for modeling mental search. Behavior Research Methods, 1-17.
- Kumar, A.A., Lundin, N.B, Jones, M.N. What’s in my cluster? Evaluating automated clustering methods to understand idiosyncratic search behavior in verbal fluency.
- Lundin, N. B., Brown, J. W., Johns, B. T., Jones, M. N., Purcell, J. R., Hetrick, W. P., ... & Todd, P. M. (2023). Neural evidence of switch processes during semantic and phonetic foraging in human memory. Proceedings of the National Academy of Sciences, 120(42), e2312462120.
- Hills, T. T, Jones, M. N, & Todd, P. M (2012). Optimal foraging in semantic memory. *Psychological Review*, *119*(2), 431–440.
- Kumar, A. A, Lundin, N. B, & Jones, M. N (2022). Mouse-mole-vole: The inconspicuous benefit of phonology during retrieval from semantic memory. *Proceedings of the Annual Meeting of the Cognitive Science Society*.
