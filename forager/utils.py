import numpy as np
from scipy import stats
import pandas as pd
import os
import re
import difflib
import unicodedata
from collections import defaultdict
from wordfreq import zipf_frequency
from forager.lexicon import read_vocab, vocab_fixes


# ===== BEGIN shared input cleaning: keep byte-identical in forager and forager-web utils.py =====
#
# clean_fluency_data() normalises the entries of a fluency file, matches them against the
# vocabulary and applies the choice for out-of-vocabulary (OOV) entries. It reads no files and
# asks no questions, so the CLI (prepareData), the Colab code (prepareData_colab) and the website
# (evaluate_web_data) clean a file the same way.

# accepted spellings of the OOV choice, mapped to the canonical name
OOV_CHOICES = {'e': 'exclude', 't': 'truncate', 'r': 'random',
               'exclude': 'exclude', 'truncate': 'truncate', 'random': 'random'}

# typographic apostrophes and dashes become ' and -; underscores become spaces
_CHAR_MAP = str.maketrans({'\u2018': "'", '\u2019': "'", '\u02bc': "'", '`': "'", '\u2010': '-',
                           '\u2011': '-', '\u2012': '-', '\u2013': '-', '\u2014': '-', '_': ' '})
# characters that normalize_entry keeps; every other character becomes a space
_NOT_KEPT = re.compile(r"[^a-z0-9 '&-]")


def _is_missing(value):
    return value is None or (not isinstance(value, str) and pd.isna(value)) or str(value).strip() == ''


def normalize_entry(entry):
    '''
        Normalise one fluency entry: remove accents, lowercase, keep a-z, 0-9, space, hyphen,
        apostrophe and &, collapse repeated spaces and trim. A missing entry becomes ''.
        Example: "  Polar_Bear! " -> "polar bear".
    '''
    if _is_missing(entry):
        return ''
    text = unicodedata.normalize('NFKD', str(entry))
    text = ''.join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().translate(_CHAR_MAP)
    text = _NOT_KEPT.sub(' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip(" -'")


def _match_key(word):
    # spacing-insensitive form: "polar bear", "polar-bear" and "polarbear" share a key
    return re.sub(r"[ '\-]", '', word)


def _edit_budget(length):
    # largest edit distance accepted for a typo match, by length of the entry without spaces
    if length <= 2:
        return 0
    if length <= 4:
        return 1
    if length <= 9:
        return 2
    return 3


def _osa_distance(a, b, max_distance):
    '''
        Damerau-Levenshtein distance (optimal string alignment: insertions, deletions,
        substitutions and transpositions of adjacent characters). Stops early and returns
        max_distance + 1 once the distance is known to exceed max_distance.
    '''
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1
    before_previous = None
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        row_min = i
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                value = min(value, before_previous[j - 2] + 1)
            current[j] = value
            row_min = min(row_min, value)
        if row_min > max_distance:
            return max_distance + 1
        before_previous, previous = previous, current
    return previous[len(b)]


def _singular_forms(entry):
    # candidate singulars of the last word of a regular plural: "polar bears" -> "polar bear"
    head, _, last = entry.rpartition(' ')
    forms = []
    if last.endswith('ies'):
        forms.append(last[:-3] + 'y')
    if last.endswith('ves'):
        forms += [last[:-3] + 'f', last[:-3] + 'fe']
    if last.endswith('es'):
        forms.append(last[:-2])
    if last.endswith('s') and not last.endswith('ss'):
        forms.append(last[:-1])
    return [(head + ' ' + form) if head else form for form in forms]


class VocabMatcher:
    '''
        Matches normalised entries to a vocabulary, trying in order:
            exact    the entry is a vocabulary word
            fixed    only with fixes: the entry is a word removed from the vocabulary as an error,
                     replaced by the word given for it ("kuala" -> "koala")
            spacing  the entry differs only in spaces, hyphens or apostrophes ("polarbear", "dik-dik")
            plural   the entry is a regular plural of a vocabulary word ("cats", "polar bears")
            typo     the closest word by Damerau-Levenshtein distance, within 1 edit for entries of
                     3-4 characters, 2 for 5-9 and 3 for 10 or more, and at least half as long as
                     the entry. If two or more words are equally close (e.g. "mose": moose, mouse
                     and mole), the entry is left unmatched as "ambiguous" and candidates() lists
                     them, most similar spelling first, so the user can choose. Single words that are common English words (wordfreq Zipf frequency >= 3,
                     e.g. "then", "plot") are not typo-matched, so they are not turned into animals.
            variant  only with known_words: an entry that is itself a known word (e.g. "fennel",
                     "canadian goose") is not a typo, so it is not typo-matched ("fennel" is not
                     turned into "penne"). The closest vocabulary word is accepted only if it is a
                     spelling variant of the entry (they share a synonym group, as "paediatrician"
                     and "pediatrician") or its plural ("chive" -> "chives").
        Results are cached per entry.

        known_words (optional): {match key: set of synonym-group ids} of known words, e.g. from a
        dictionary and a list of category members; keys are _match_key of the normalised word.
        None (the default) leaves typo matching as described above.

        fixes (optional): {removed word: vocabulary word}, e.g. from a vocabulary version's list of
        removed words (forager.lexicon.vocab_fixes). Replacements that are not in the vocabulary
        are ignored.
    '''

    def __init__(self, words, frequencies=None, english_guard=True, min_zipf=3.0, known_words=None, fixes=None):
        words = list(words)
        frequencies = list(frequencies) if frequencies is not None else [0] * len(words)
        # 'UNK' (the mean vector used for OOV items) is not something a participant says
        pairs = [(w, f) for w, f in zip(words, frequencies) if isinstance(w, str) and w != 'UNK']
        words = [w for w, _ in pairs]
        self.words = set(words)
        self.frequency = dict(pairs)
        # when two vocabulary words share a key (e.g. "bush baby" and "bushbaby"), keep the more frequent one
        self.by_key = {}
        for word in sorted(words, key=lambda w: -self.frequency.get(w, 0)):
            self.by_key.setdefault(_match_key(word), word)
        self.keys_by_length = defaultdict(list)
        for key in self.by_key:
            self.keys_by_length[len(key)].append(key)
        self.english_guard = english_guard
        self.min_zipf = min_zipf
        self.known_words = known_words
        self.fixes = {_match_key(k): v for k, v in (fixes or {}).items() if v in self.words}
        self._cache = {}
        self._candidates = {}

    def match(self, entry):
        '''
            Returns (vocabulary word, how) for a normalised entry, (None, 'ambiguous') if several
            words are equally close, or (None, None) if nothing matches.
        '''
        if entry not in self._cache:
            self._cache[entry] = self._match(entry)
        return self._cache[entry]

    def candidates(self, entry):
        '''The equally close words for an entry that match() found ambiguous; otherwise [].'''
        self.match(entry)
        return self._candidates.get(entry, [])

    def _lookup(self, text):
        if text in self.words:
            return text
        return self.by_key.get(_match_key(text))

    def _match(self, entry):
        if not entry:
            return None, None
        if entry in self.words:
            return entry, 'exact'
        key = _match_key(entry)
        if key in self.fixes:
            return self.fixes[key], 'fixed'
        if key in self.by_key:
            return self.by_key[key], 'spacing'
        for form in _singular_forms(entry):
            word = self._lookup(form)
            if word is not None:
                return word, 'plural'
        if self.english_guard and ' ' not in entry and zipf_frequency(entry, 'en') >= self.min_zipf:
            return None, None
        found = self._typo_candidates(key)
        method = 'typo'
        groups = self._known_groups(entry)
        if groups is not None:
            # a known word is not a typo: keep only spelling variants and the entry's plural
            plurals = {key + 's', key + 'es'}
            found = [(rank, word) for rank, word in found
                     if _match_key(word) in plurals or groups & self.known_words.get(_match_key(word), set())]
            method = 'variant'
        if not found:
            return None, None
        found.sort()
        closest = [word for rank, word in found if rank[0] == found[0][0][0]]
        if len(closest) > 1:
            self._candidates[entry] = closest
            return None, 'ambiguous'
        return closest[0], method

    def _typo_candidates(self, key):
        # vocabulary words within the edit budget of key, with a rank: (distance, spelling similarity, frequency)
        budget = _edit_budget(len(key))
        found = []
        for length in range(len(key) - budget, len(key) + budget + 1):
            for candidate in self.keys_by_length.get(length, ()):
                if 2 * len(candidate) < len(key):
                    continue
                distance = _osa_distance(key, candidate, budget)
                if distance > budget:
                    continue
                word = self.by_key[candidate]
                rank = (distance, -difflib.SequenceMatcher(None, key, candidate).ratio(),
                        -self.frequency.get(word, 0), candidate)
                found.append((rank, word))
        return found

    def _known_groups(self, entry):
        # None if known_words is not used or the entry (or a singular of it) is not a known word;
        # otherwise the synonym groups of the entry
        if self.known_words is None:
            return None
        keys = [_match_key(entry)] + [_match_key(form) for form in _singular_forms(entry)]
        hits = [self.known_words[k] for k in keys if k in self.known_words]
        return set().union(*hits) if hits else None


def clean_fluency_data(df, matcher, oov_choice='exclude', remove_repeats=False, corrections=None):
    '''
        Clean a fluency DataFrame and match its entries to the vocabulary.

        Steps, in order:
            1. rows with a missing SID or entry are dropped (reason "empty");
            2. entries are normalised (normalize_entry) and entries of one character or fewer
               are dropped (reason "short");
            3. user corrections, if given, replace normalised entries before matching;
            4. entries are matched to the vocabulary (VocabMatcher);
            5. consecutive repeats within a list (same SID and timepoint) are found on the matched
               words, so "zebra, zebrra" is a repeat but two different unknown words are not.
               They are dropped only if remove_repeats is True (reason "repeat" either way);
            6. the OOV choice is applied to entries with no match (reason "oov") and to entries
               equally close to several words (reason "ambiguous", candidates listed): "exclude"
               drops them, "truncate" drops them and the rest of their list (reason "after_oov"),
               and "random" replaces them with "UNK".

        Args:
            df (DataFrame): fluency data with canonical columns 'SID', 'entry' and optionally
                'timepoint' and 'time'. Rows of a list are assumed to be in production order.
            matcher (VocabMatcher or list): the vocabulary, or a matcher built from it.
            oov_choice (str): 'exclude'/'e', 'truncate'/'t' or 'random'/'r'.
            remove_repeats (bool): drop consecutive repeats. Default: False.
            corrections (dict): optional {entry: replacement}; both sides are normalised.

        Returns:
            clean_df (DataFrame): the rows kept, with the same columns as df, entries replaced by
                vocabulary words (or 'UNK'), and a fresh index.
            report (DataFrame): one row per row of df, with df's index and columns plus 'cleaned'
                (normalised entry), 'replacement', 'evaluation' (FOUND, REPLACE, EXCLUDE, UNK or
                TRUNCATE), 'reason' (empty, short, repeat, oov, ambiguous, after_oov or ''),
                'match' (exact, fixed, spacing, plural, typo, variant, user or ''), 'candidates' (the equally
                close words of an ambiguous entry) and 'repeat' (True for every consecutive
                repeat, kept or removed).
            counts (dict): number of rows per outcome, for messages (see cleaning_summary).
    '''
    if not isinstance(matcher, VocabMatcher):
        matcher = VocabMatcher(matcher)
    choice = OOV_CHOICES.get(oov_choice)
    if choice is None:
        raise ValueError("oov_choice must be one of {}, got {!r}".format(sorted(OOV_CHOICES), oov_choice))
    fixes = {}
    for source, target in (corrections or {}).items():
        if normalize_entry(source):
            fixes[normalize_entry(source)] = normalize_entry(target)

    n = len(df)
    entries = df['entry'].tolist()
    sids = df['SID'].tolist()
    list_columns = ['SID', 'timepoint'] if 'timepoint' in df.columns else ['SID']
    list_ids = list(zip(*[df[c].tolist() for c in list_columns]))

    cleaned = [normalize_entry(e) for e in entries]
    reason = [''] * n
    how = [''] * n
    word = [None] * n
    token = [None] * n   # what repeats are compared on: the matched word, or the text of an OOV entry
    candidates = [''] * n
    for i in range(n):
        if _is_missing(sids[i]) or _is_missing(entries[i]):
            reason[i] = 'empty'
            continue
        if len(cleaned[i]) <= 1:
            reason[i] = 'short'
            continue
        text = fixes.get(cleaned[i], cleaned[i])
        word[i], method = matcher.match(text)
        if word[i] is None:
            reason[i] = 'ambiguous' if method == 'ambiguous' else 'oov'
            candidates[i] = '; '.join(matcher.candidates(text))
            token[i] = ('oov', text)
        else:
            how[i] = 'user' if text != cleaned[i] else method
            token[i] = word[i]

    # consecutive repeats, within each list, among the rows that are left
    repeat = [False] * n
    last_token = {}
    for i in range(n):
        if token[i] is None:
            continue
        if last_token.get(list_ids[i]) == token[i]:
            repeat[i] = True
        last_token[list_ids[i]] = token[i]
    for i in range(n):
        if repeat[i] and (remove_repeats or reason[i] == ''):
            reason[i] = 'repeat'

    evaluation = [''] * n
    replacement = [None] * n
    truncated_lists = set()
    for i in range(n):
        if reason[i] in ('empty', 'short') or (reason[i] == 'repeat' and remove_repeats):
            evaluation[i] = 'EXCLUDE'
        elif list_ids[i] in truncated_lists:
            evaluation[i], reason[i] = 'TRUNCATE', 'after_oov'
        elif reason[i] in ('oov', 'ambiguous'):
            if choice == 'exclude':
                evaluation[i] = 'EXCLUDE'
            elif choice == 'truncate':
                evaluation[i] = 'TRUNCATE'
                truncated_lists.add(list_ids[i])
            else:
                evaluation[i], word[i] = 'UNK', 'UNK'
        else:
            evaluation[i] = 'FOUND' if how[i] == 'exact' else 'REPLACE'
        replacement[i] = word[i] if evaluation[i] in ('FOUND', 'REPLACE', 'UNK') else evaluation[i]

    report = df.copy()
    report['cleaned'] = cleaned
    report['replacement'] = replacement
    report['evaluation'] = evaluation
    report['reason'] = reason
    report['match'] = [how[i] if evaluation[i] in ('FOUND', 'REPLACE') else '' for i in range(n)]
    report['candidates'] = candidates
    report['repeat'] = repeat

    kept = [i for i in range(n) if evaluation[i] in ('FOUND', 'REPLACE', 'UNK')]
    clean_df = df.iloc[kept].copy()
    clean_df['entry'] = [word[i] for i in kept]
    clean_df.reset_index(drop=True, inplace=True)

    def count(values, value):
        return sum(1 for v in values if v == value)
    replaced = [how[i] for i in range(n) if evaluation[i] == 'REPLACE']
    counts = {
        'rows': n,
        'kept': len(kept),
        'empty': count(reason, 'empty'),
        'short': count(reason, 'short'),
        'repeats': sum(repeat),
        'repeats_removed': sum(repeat) if remove_repeats else 0,
        'found': count(evaluation, 'FOUND'),
        'replaced': len(replaced),
        'replaced_by': {m: count(replaced, m) for m in ('fixed', 'spacing', 'plural', 'typo', 'variant', 'user')},
        'oov': sum(1 for r in reason if r in ('oov', 'ambiguous')),
        'ambiguous': count(reason, 'ambiguous'),
        'oov_words': len({cleaned[i] for i in range(n) if reason[i] in ('oov', 'ambiguous')}),
        'excluded': sum(1 for i in range(n) if reason[i] in ('oov', 'ambiguous') and evaluation[i] == 'EXCLUDE'),
        'unk': count(evaluation, 'UNK'),
        'truncated_lists': len(truncated_lists),
        'truncated_rows': count(reason, 'after_oov'),
    }
    return clean_df, report, counts


def cleaning_summary(counts, oov_choice):
    '''Sentences describing what clean_fluency_data did, for the CLI output and the website message.'''
    choice = OOV_CHOICES.get(oov_choice, oov_choice)
    lines = []
    if counts['empty']:
        lines.append("We removed {} row(s) with a missing SID or entry.".format(counts['empty']))
    if counts['short']:
        lines.append("We removed {} entry(ies) of one character or fewer.".format(counts['short']))
    if counts['replaced']:
        by = counts['replaced_by']
        parts = [label.format(by[key]) for key, label in (
            ('fixed', "{} known misspelling(s) or incomplete name(s)"), ('spacing', "{} for spacing or hyphens"), ('plural', "{} plural(s)"),
            ('typo', "{} likely typo(s)"), ('variant', "{} spelling variant(s)"),
            ('user', "{} from your corrections")) if by.get(key)]
        lines.append("We found reasonable replacements for {} item(s) in your data ({}).".format(
            counts['replaced'], ", ".join(parts)))
    if counts['repeats']:
        if counts['repeats_removed']:
            lines.append("We removed {} consecutive repeat(s) within lists.".format(counts['repeats_removed']))
        else:
            lines.append("We found {} consecutive repeat(s) within lists and kept them.".format(counts['repeats']))
    if counts['oov']:
        found = "{} item(s) ({} distinct) are not in our vocabulary and have no single close match".format(
            counts['oov'], counts['oov_words'])
        if choice == 'exclude':
            lines.append(found + ": you chose to exclude them, so they were removed from the lists.")
        elif choice == 'truncate':
            lines.append(found + ": you chose to truncate, so {} list(s) were cut at the first such item ({} later item(s) removed).".format(
                counts['truncated_lists'], counts['truncated_rows']))
        else:
            lines.append(found + ": you chose a random vector, so they were assigned the UNK vector.")
        if counts['ambiguous']:
            lines.append("{} of these item(s) are equally close to more than one vocabulary word; the evaluation results list the candidates.".format(
                counts['ambiguous']))
    if not lines:
        lines.append("We found all items from your data in our vocabulary.")
    return lines


def add_unk(labels, sim_matrix, phon_matrix, frequency_list, unk_frequency=0.0001):
    '''
        Returns labels, similarity matrix, phonological matrix and frequencies with an 'UNK' entry
        appended, or the inputs unchanged if labels already has one. UNK is built like the UNK
        entries in earlier lexical data: its semantic similarity to each word is the cosine with
        the mean embedding (column mean / sqrt(grand mean) of the cosine matrix, exact for
        unit-length embeddings), its phonological similarity to each word is the mean of the
        phonological matrix, its similarity to itself is 1, and its frequency is 0.0001.
    '''
    if 'UNK' in labels:
        return labels, sim_matrix, phon_matrix, frequency_list
    n = len(labels)
    semantic = sim_matrix.mean(axis=0) / np.sqrt(sim_matrix.mean())
    new_sim = np.empty((n + 1, n + 1), dtype=sim_matrix.dtype)
    new_sim[:n, :n] = sim_matrix
    new_sim[n, :n] = semantic
    new_sim[:n, n] = semantic
    new_sim[n, n] = 1.0
    new_phon = np.empty((n + 1, n + 1), dtype=phon_matrix.dtype)
    new_phon[:n, :n] = phon_matrix
    new_phon[n, :n] = phon_matrix.mean()
    new_phon[:n, n] = phon_matrix.mean()
    new_phon[n, n] = 1.0
    return list(labels) + ['UNK'], new_sim, new_phon, np.append(frequency_list, unk_frequency)

# ===== END shared input cleaning =====


def load_corrections(path):
    '''
        Read a corrections file: a delimited file with a header and two columns, the entry as
        written in the data and its replacement. Returns a dict {entry: replacement}.
    '''
    corrections = pd.read_csv(path, header=0, engine='python', sep=None, encoding='utf-8-sig', dtype=str)
    if corrections.shape[1] < 2:
        raise ValueError("The corrections file needs two columns: the entry and its replacement.")
    pairs = corrections.iloc[:, :2].dropna()
    return dict(zip(pairs.iloc[:, 0], pairs.iloc[:, 1]))


def _ask_oov_choice(counts):
    print("{} item(s) ({} distinct) are not in our vocabulary and have no single close match. For these items, you may:".format(
        counts['oov'], counts['oov_words']))
    while True:
        choice = input("type 'e' to exclude these words from the fluency lists but continue with the rest of the list, \ntype 't' to truncate each fluency list at the first occurrence of such a word, \nor type 'r' to assign a mean semantic/phonological vector and random frequency to any such word and continue with the rest of the list. \nThen, press enter. \n")
        if choice in ('e', 't', 'r'):
            return choice
        print("Entry invalid. Try again.")


def _apply_review(report, counts, review_result, fixes):
    # mark the rows of words added this run (ADDED) and give the unmatched rows that were not added their reason
    added = set(review_result.added)
    texts = [fixes.get(c, c) for c in report['cleaned']]
    n_added = 0
    for i, idx in enumerate(report.index):
        if report.at[idx, 'evaluation'] == 'FOUND' and texts[i] in added:
            report.at[idx, 'evaluation'] = 'ADDED'
            report.at[idx, 'reason'] = 'added'
            report.at[idx, 'match'] = 'added'
            n_added += 1
        elif report.at[idx, 'reason'] == 'oov' and texts[i] in review_result.reasons:
            report.at[idx, 'reason'] = review_result.reasons[texts[i]]
    counts['found'] -= n_added
    counts['added'] = n_added


def _prepare(path, vocab, time_type, time_units, oov_choice, remove_repeats, corrections,
             known_words=None, review=None, version_fixes=None):
    ### LOAD BEHAVIORAL DATA ###
    df = pd.read_csv(path, header=0, engine='python', sep=None, encoding='utf-8-sig')
    col_map = _detect_columns(df)
    # Rename detected columns to canonical names
    df = df.rename(columns={v: k for k, v in col_map.items()})
    col_map = {k: k for k in col_map}

    detected = list(col_map.keys())
    print(f"Detected columns: {detected}")
    if 'timepoint' in col_map:
        print("  -> Will group lists by 'timepoint'.")
    if 'time' in col_map:
        print(f"  -> Timing data detected (time_type='{time_type}', time_units='{time_units}').")

    # cumulative times are computed before cleaning, so the times of removed rows still count
    times = cumulative_times(df, time_type, time_units) if 'time' in col_map else None

    matcher = VocabMatcher(vocab[0], vocab[1], known_words=known_words, fixes=version_fixes)
    if isinstance(corrections, str):
        corrections = load_corrections(corrections)
    fixes = {normalize_entry(k): normalize_entry(v) for k, v in (corrections or {}).items() if normalize_entry(k)}

    # first pass finds the entries with no match; the user is asked what to do only if there are any
    clean_df, report, counts = clean_fluency_data(df, matcher, 'exclude', remove_repeats, corrections)
    review_result = None
    if review is not None and counts['oov'] > counts['ambiguous']:
        unmatched = sorted({fixes.get(c, c) for c, r in zip(report['cleaned'], report['reason']) if r == 'oov'})
        review_result = review(unmatched)
        if review_result.added:
            matcher = VocabMatcher(review_result.vocab[0], review_result.vocab[1], known_words=known_words,
                                   fixes=version_fixes)
            clean_df, report, counts = clean_fluency_data(df, matcher, 'exclude', remove_repeats, corrections)
    if counts['oov'] > 0:
        if oov_choice is None:
            oov_choice = _ask_oov_choice(counts)
        clean_df, report, counts = clean_fluency_data(df, matcher, oov_choice, remove_repeats, corrections)
    else:
        oov_choice = oov_choice or 'exclude'

    if review_result is not None:
        _apply_review(report, counts, review_result, fixes)
    for line in cleaning_summary(counts, oov_choice) + (review_result.lines if review_result else []):
        print(line + "\n")
    if counts['ambiguous']:
        print("To choose a replacement for these items, list them in a corrections file (--corrections).\n")
    if counts['kept'] == 0:
        print("No items are left in your data after cleaning.\n")

    # Stratify data into fluency lists
    data = _build_data_list(clean_df, col_map, None if times is None else _kept_times(report, times))
    for line in timing_summary(data):
        print(line + "\n")
    return data, report, clean_df


# takes in a path to a data file to be read as a CSV or TXT, the first row will be assumed as a header
# accepted delimiters include commas, tabs, semicolons, pipes, and spaces
# columns are detected by header name (case-insensitive): SID, entry, timepoint (optional), time (optional)
def prepareData(path, domain, time_type='cumulative', time_units='s', oov_choice=None, remove_repeats=False, corrections=None,
                vocab=None, known_words=None, review=None, vocab_version=None, data_dir=None):
    '''
        Load a fluency file, clean it with clean_fluency_data and build the fluency lists.

        Args:
            path (str): path to the data file.
            domain (str): lexical domain ('animals', 'foods', 'occupations').
            time_type, time_units (str): passed to cumulative_times when a 'time' column is present.
            oov_choice (str): 'e', 't' or 'r'. If None, the user is asked when there are OOV items.
            remove_repeats (bool): drop consecutive repeats within lists. Default: False.
            corrections (str or dict): path to a corrections file (see load_corrections) or a dict.
            vocab (tuple): optional (words, log frequencies) to match against instead of the
                domain's base vocabulary (e.g. with vocabulary additions).
            vocab_version (str): version of the base vocabulary (see forager.lexicon). Default: the
                domain's default version. Its words removed as errors are replaced by the word
                given for them (match "fixed"); vocab, if given, must extend this version.
            data_dir (str): the lexical data folder (default: data/lexical_data).
            known_words (dict): optional, for VocabMatcher: known words are not typo-corrected.
            review (callable): optional; called with the unmatched entries (normalised, after
                corrections) before the OOV choice. Returns a forager.additions.ReviewResult: the
                words it added are matched again (evaluation ADDED), the others get its reasons.

        Returns:
            data (list), report (DataFrame, the evaluation results) and clean_df (DataFrame, the processed data).
    '''
    lexical = {} if data_dir is None else {'data_dir': data_dir}
    if vocab is None:
        vocab = read_vocab(domain, vocab_version, **lexical)[:2]
    return _prepare(path, vocab, time_type, time_units, oov_choice, remove_repeats, corrections,
                    known_words, review, vocab_fixes(domain, vocab_version, **lexical))


def prepareData_colab(path, time_type='cumulative', time_units='s', oov_choice=None, remove_repeats=False, corrections=None,
                      known_words=None):
    '''Same as prepareData, for the Colab notebook, which uses the animals data and its base vocabulary.'''
    return _prepare(path, read_vocab('animals')[:2], time_type, time_units, oov_choice, remove_repeats, corrections,
                    known_words, version_fixes=vocab_fixes('animals'))


_ALIASES = {
    'SID': ['sid', 'id', 'subject', 'participant'],
    'entry': ['entry', 'item', 'word', 'response'],
    'timepoint': ['timepoint'],
    'time': ['time', 'rt', 'response_time'],
}

def _detect_columns(df):
    '''
        Map DataFrame column names to canonical roles using case-insensitive matching.
        Works with any delimited file format (CSV, TXT, TSV, etc.) as long as a header
        row is present. Supports common aliases for each column role.

        Args:
            df (DataFrame): Raw DataFrame from pd.read_csv.

        Returns:
            dict: Maps canonical names ('SID', 'entry', and optionally 'timepoint', 'time')
                to the actual column name strings found in df.

        Raises:
            ValueError: If required columns 'SID' or 'entry' are not found.
    '''
    lowered = {col.strip().lower(): col for col in df.columns}
    found = {}
    for canonical, aliases in _ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                found[canonical] = lowered[alias]
                break

    missing = [c for c in ('SID', 'entry') if c not in found]
    if missing:
        raise ValueError(
            f"Required column(s) not found in data file: {missing}. "
            f"Columns present: {list(df.columns)}")
    return found


def _build_data_list(df, col_map, times=None):
    '''
        Build the data list from a processed DataFrame.

        Args:
            df (DataFrame): Processed DataFrame with canonical column names.
            col_map (dict): Mapping from canonical names to column names in df.
            times (array, optional): cumulative times in seconds, one per row of df
                (see cumulative_times and _kept_times). Used if a 'time' column is present.

        Returns:
            list: Tuples of (subj, word_list) or (subj, word_list, time_list).
    '''
    has_timepoint = 'timepoint' in col_map
    has_time = 'time' in col_map and times is not None
    if has_time:
        df = df.assign(_seconds=np.asarray(times, dtype=float))

    if has_timepoint:
        groups = df.groupby([col_map['SID'], col_map['timepoint']])
    else:
        groups = df.groupby(col_map['SID'])

    data = []
    for sub, frame in groups:
        word_list = frame[col_map['entry']].values.tolist()
        if has_time:
            data.append((sub, word_list, frame['_seconds'].tolist()))
        else:
            data.append((sub, word_list))
    return data


def cumulative_times(df, time_type='cumulative', time_units='s'):
    '''
        Cumulative times in seconds for every row of df, computed per list (SID, and timepoint if
        present) over all rows of the file, before cleaning removes any. Inter-response times of
        removed rows therefore still count towards the times of later items. Times that are not
        numbers become NaN, and with time_type 'irt' so do the later times of their list.

        Args:
            df (DataFrame): fluency data with canonical columns 'SID', 'time' and optionally 'timepoint'.
            time_type, time_units (str): see prepare_times.

        Returns:
            Series: cumulative times in seconds, with df's index.
    '''
    prepare_times([], time_type, time_units)   # checks time_type and time_units
    times = pd.to_numeric(df['time'], errors='coerce').astype(float)
    keys = [df[c] for c in (['SID', 'timepoint'] if 'timepoint' in df.columns else ['SID'])]
    return times.groupby(keys, sort=False, dropna=False).transform(
        lambda t: prepare_times(t.values, time_type, time_units))


def _kept_times(report, times):
    '''The values of times (see cumulative_times) for the rows clean_fluency_data kept, in their order.'''
    kept = report['evaluation'].isin(['FOUND', 'REPLACE', 'UNK', 'ADDED']).to_numpy()
    return times.to_numpy()[kept]


def check_times(times):
    '''
        Returns why the timing methods (slope difference and PEI) cannot use a list's cumulative
        times: 'missing' (a time is missing or not a number), 'decreasing' (a time is earlier than
        the one before it) or 'tied' (two items have the same time, so the time between them is
        0), or None if the times can be used.
    '''
    times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(times)):
        return 'missing'
    gaps = np.diff(times)
    if np.any(gaps < 0):
        return 'decreasing'
    if np.any(gaps == 0):
        return 'tied'
    return None


def timing_summary(data):
    '''Sentences naming the lists whose times the timing methods cannot use (see check_times).'''
    problems = defaultdict(list)
    for entry in data:
        if len(entry) == 3:
            reason = check_times(entry[2])
            if reason is not None:
                sub = entry[0]
                name = "{} (timepoint {})".format(*sub) if isinstance(sub, tuple) else str(sub)
                problems[reason].append(name)
    descriptions = {'missing': "missing or non-numeric times",
                    'decreasing': "a time earlier than the one before it",
                    'tied': "two or more items with the same time"}
    lines = []
    for reason in ('missing', 'decreasing', 'tied'):
        names = problems[reason]
        if names:
            shown = ", ".join(names[:10]) + (" and {} more".format(len(names) - 10) if len(names) > 10 else "")
            lines.append("{} list(s) have {}: {}. The slope difference and PEI methods mark every item of these lists as 2 (undefined); the other methods are not affected.".format(
                len(names), descriptions[reason], shown))
    return lines


def prepare_times(times, time_type="cumulative", time_units="s"):
    '''
        Convert timing data to cumulative seconds.

        Args:
            times (list or array): Response times for each word.
            time_type (str): "cumulative" or "irt" (inter-response time). Default: "cumulative".
            time_units (str): "s" (seconds) or "ms" (milliseconds). Default: "s".

        Returns:
            np.ndarray: Cumulative times in seconds.

        Raises:
            ValueError: If time_type or time_units are invalid.
    '''
    if time_type not in ("cumulative", "irt"):
        raise ValueError(f"time_type must be 'cumulative' or 'irt', got '{time_type}'")
    if time_units not in ("s", "ms"):
        raise ValueError(f"time_units must be 's' or 'ms', got '{time_units}'")

    times = np.array(times, dtype=float)

    if time_units == "ms":
        times = times / 1000.0

    if time_type == "irt":
        times = np.cumsum(times)

    return times
