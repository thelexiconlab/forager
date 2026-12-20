'''
Is a word a member of a domain's category? Used to decide which unmatched entries are added to the
vocabulary (forager.additions) and to label the others in the evaluation results.

A word is a member if it is in the domain's list of known category members (category_terms.txt.gz:
names from iNaturalist, USDA FoodData Central or O*NET, plus a branch of Open English WordNet), or
if a zero-shot NLI model judges "This is <label>." true of it with probability >= the threshold
(e.g. label "an animal species or breed"). The settings are in the "category" entry of the domain's
lexicon.json:

    "category": {"label": "an animal species or breed", "terms": "category_terms.txt.gz",
                 "nli_model": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
                 "nli_template": "This is {}.", "nli_threshold": 0.2}

The NLI model needs the transformers library (installed with forager[gte]) and is downloaded on
first use (about 850 MB). Without it, only the lists are used.

A word accepted only by the NLI model must also not look like a made-up word (likely_nonword):
the model accepts a few pronounceable nonwords such as "snarfle".

known_words() returns the words the matcher treats as real words rather than typos (see
forager.utils.VocabMatcher): every lemma of Open English WordNet (english_wordnet.txt.gz, one synonym
group per line) and the domain's category terms.
'''
import functools
import gzip
import os
import re

from forager.lexicon import DEFAULT_DATA_DIR, domain_dir, read_manifest
from forager.utils import _match_key, _singular_forms, normalize_entry

ENGLISH_WORDNET = 'english_wordnet.txt.gz'


def _read_gz_lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [line.rstrip('\n') for line in f if line.strip()]


def _keys(word):
    # match keys of a word and of its singular forms ("polar bears" -> polarbears, polarbear)
    return [_match_key(word)] + [_match_key(form) for form in _singular_forms(word)]


def category_entry(domain, data_dir=DEFAULT_DATA_DIR):
    '''The "category" entry of a domain's manifest, or None if it has none.'''
    return read_manifest(domain, data_dir).get('category')


@functools.lru_cache(maxsize=None)
def category_terms(domain, data_dir=DEFAULT_DATA_DIR):
    '''Set of match keys (with singular forms) of the domain's known category members.'''
    entry = category_entry(domain, data_dir) or {}
    if not entry.get('terms'):
        return frozenset()
    keys = set()
    for term in _read_gz_lines(os.path.join(domain_dir(domain, data_dir), entry['terms'])):
        keys.update(_keys(term))
    return frozenset(keys)


@functools.lru_cache(maxsize=None)
def known_words(domain, data_dir=DEFAULT_DATA_DIR):
    '''
        {match key: frozenset of synonym-group ids} for VocabMatcher(known_words=...): the lemmas of
        Open English WordNet, grouped by synonym set, and the domain's category terms (no groups).
        Empty if neither file is present.
    '''
    groups = {}
    path = os.path.join(data_dir, ENGLISH_WORDNET)
    if os.path.exists(path):
        for group_id, line in enumerate(_read_gz_lines(path)):
            for lemma in line.split('|'):
                key = _match_key(lemma)
                groups.setdefault(key, set()).add(group_id)
    for key in category_terms(domain, data_dir):
        groups.setdefault(key, set())
    return {key: frozenset(ids) for key, ids in groups.items()}


def is_known_word(word, domain, data_dir=DEFAULT_DATA_DIR):
    known = known_words(domain, data_dir)
    return any(key in known for key in _keys(normalize_entry(word)))


@functools.lru_cache(maxsize=None)
def _splits(letters):
    # letters is a CMUdict word, or a concatenation of CMUdict words of two or more letters each
    from forager.cues import _arpabet
    arpabet = _arpabet()
    if len(letters) >= 2 and letters in arpabet:
        return True
    return any(letters[:i] in arpabet and _splits(letters[i:]) for i in range(2, len(letters) - 1))


def likely_nonword(word, domain, data_dir=DEFAULT_DATA_DIR):
    '''
        True for a single word that wordfreq doesn't know, that is not a known word (see known_words)
        and that cannot be split into CMU dictionary words of two or more letters ("snarfle",
        "blorft"). Real but rare words like "teiid" can match too, so this is only applied to words
        that the lists don't know.
    '''
    from wordfreq import zipf_frequency
    word = normalize_entry(word)
    if ' ' in word or zipf_frequency(word, 'en') > 0 or is_known_word(word, domain, data_dir):
        return False
    return not _splits(re.sub('[^a-z]', '', word))


def nli_available():
    '''True if the transformers library can be imported.'''
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def nli_model_cached(model):
    '''True if the NLI model is already in the local Hugging Face cache (no download needed).'''
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    path = try_to_load_from_cache(model, 'config.json')
    return isinstance(path, str)


class CategoryChecker:
    '''
        Decides whether words are members of a domain's category.

        Args:
            domain (str): the domain, with a "category" entry in its lexicon.json.
            data_dir (str): the lexical data folder.
            use_nli (bool or 'cached'): use the NLI model if transformers is installed; 'cached'
                uses it only if it is already downloaded, so nothing is downloaded.
            nli (callable): optional replacement for the NLI model (words -> list of probabilities),
                for tests.
    '''
    def __init__(self, domain, data_dir=DEFAULT_DATA_DIR, use_nli=True, nli=None):
        self.domain = domain
        self.data_dir = data_dir
        self.entry = category_entry(domain, data_dir) or {}
        self.label = self.entry.get('label')
        self.threshold = self.entry.get('nli_threshold', 0.2)
        self._nli = nli
        if nli is None and use_nli and self.label and self.entry.get('nli_model') and nli_available():
            if use_nli != 'cached' or nli_model_cached(self.entry['nli_model']):
                self._nli = self._load_nli
        self._pipeline = None

    @property
    def uses_nli(self):
        return self._nli is not None

    def describe(self):
        '''What the check uses, for run_info.json.'''
        return {'label': self.label, 'terms': self.entry.get('terms'),
                'nli_model': self.entry.get('nli_model') if self.uses_nli else None,
                'nli_threshold': self.threshold if self.uses_nli else None}

    def in_terms(self, word):
        terms = category_terms(self.domain, self.data_dir)
        return any(key in terms for key in _keys(normalize_entry(word)))

    def _load_nli(self, words):
        if self._pipeline is None:
            import transformers
            transformers.logging.set_verbosity_error()
            model = self.entry['nli_model']
            if not nli_model_cached(model):
                print(f"Downloading the category check model {model} (about 850 MB, only the first time)...")
            self._pipeline = transformers.pipeline('zero-shot-classification', model=model)
        template = self.entry.get('nli_template', 'This is {}.')
        results = self._pipeline(list(words), candidate_labels=[self.label], hypothesis_template=template,
                                 multi_label=True, batch_size=32)
        if isinstance(results, dict):
            results = [results]
        return [float(r['scores'][0]) for r in results]

    def check(self, words):
        '''
            {word: (member, how, nli_score)} for each word. member is True (in the lists, or NLI
            score >= threshold and not likely_nonword), False (NLI score below the threshold, or a
            likely nonword) or None (not in the lists and no NLI model). how is 'list', 'nli' or None.
        '''
        words = list(dict.fromkeys(words))
        result = {}
        rest = []
        for word in words:
            if self.in_terms(word):
                result[word] = (True, 'list', None)
            else:
                rest.append(word)
        if rest and self.uses_nli:
            for word, score in zip(rest, self._nli(rest)):
                accepted = score >= self.threshold and not likely_nonword(word, self.domain, self.data_dir)
                result[word] = (accepted, 'nli' if accepted else None, score)
        else:
            for word in rest:
                result[word] = (None, None, None)
        return result
