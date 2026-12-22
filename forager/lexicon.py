'''
Lexical data for one domain: the vocabulary, word frequencies, phonological similarities and
word embeddings, read from data/lexical_data/<domain>/.

Each domain folder holds a manifest, lexicon.json, that names the file for each role, so no
code depends on file names:

    {
      "domain": "animals",
      "vocab_version": "2026-10-23",
      "frequencies": "frequencies.csv",
      "phonological_matrix": "phonological_matrix.npz",
      "vocab_fingerprint": "sha256:...",
      "embeddings": {
        "use": {"file": "USE_embeddings.npy", "model": "...", "template": null, "round": 3,
                "float32_as_decimal": true},
        "gte": {"file": "gte-large_embeddings.npy", "model": "thenlper/gte-large", ...}
      }
    }

The frequencies file is the vocabulary: two columns, word and log frequency, no header, in vocab
order. Frequencies and phonology don't depend on the embedding model.

Embeddings are stored as an N x D array, in vocab order: a .npy file, or the older CSV with one
column per word. The semantic similarity matrix is their cosine, computed at load time. "round"
rounds it to that many decimals (the earlier USE similarity matrices were rounded to 3).
"float32_as_decimal" reads float32 values as their shortest decimal text, as the earlier USE CSV
stored them, so the float64 values (and the rounded similarities) are exactly those of the CSV.

The phonological similarities have 3 decimals and are symmetric, so phonological_matrix.npz stores
the upper triangle, diagonal included, as whole numbers (value x 1000, uint16), compressed; see
read_phonological. A CSV matrix is also read.

Vocabulary versions. "vocab_version" names the first vocabulary of the files. Later versions remove
words from it (errors and duplicate spellings), without new files for the embeddings or
frequencies: each is listed in "vocab_versions" with a file of the removed words (columns word,
reason and replacement: the vocabulary word that cleaning uses for a removed misspelling, see
vocab_fixes), and "default_vocab_version" names the one used when none is asked for:

      "default_vocab_version": "2026-12-20",
      "vocab_versions": {
        "2026-12-20": {"removed": "vocab_removed_2026-12-20.csv", "vocab_fingerprint": "sha256:..."}
      }

Versions can also add words. Their rows are appended to the files, and "vocab_additions" names a
file of the words of each set of additions (columns word and source). A version includes the sets
it lists in "additions"; every other version, the first one included, leaves their words out. A
version can also list "spelling_fixes", {misspelling: vocabulary word}, for misspellings that were
never vocabulary words (see vocab_fixes):

      "vocab_additions": {"2026-12-21": "vocab_added_2026-12-21.csv"},
      "vocab_versions": {
        "2026-10-23": {"vocab_fingerprint": "sha256:..."},
        "2026-12-21": {"removed": "vocab_removed_2026-12-20.csv", "additions": ["2026-12-21"],
                       "spelling_fixes": {"daschund": "dachshund"}, "vocab_fingerprint": "sha256:..."}
      }

A version can have its own phonology: "pronunciations" and "phonological_matrix" files, used instead
of those at the top of the manifest, and the "pronunciation_method" that made them (see
forager.cues.phonology_funcs.pronounce). Without a method, it is 'letters':

        "2026-12-21": {..., "pronunciations": "pronunciations_2026-12-21.json",
                       "phonological_matrix": "phonological_matrix_2026-12-21.npz",
                       "pronunciation_method": "words"}

These files also have a row for every word of the frequencies file.

The rows and columns of the words a version leaves out are dropped after loading, so every
remaining pair keeps the values it has in the full files, and a version's data don't change when
later versions add words.

This module only needs numpy and pandas. Computing new embeddings is in forager.embeddings.
'''
import hashlib
import json
import os

import numpy as np
import pandas as pd

MANIFEST = 'lexicon.json'
# embeddings used when none are named: thenlper/gte-large, bare word, raw cosine (forager 3.0)
DEFAULT_EMBEDDINGS = 'gte'
DEFAULT_DATA_DIR = os.path.join('data', 'lexical_data')


def vocab_fingerprint(labels):
    '''sha256 of the vocabulary, in order (one word per line, UTF-8): "sha256:<first 16 hex digits>".'''
    digest = hashlib.sha256('\n'.join(labels).encode('utf-8')).hexdigest()
    return 'sha256:' + digest[:16]


def domain_dir(domain, data_dir=DEFAULT_DATA_DIR):
    return os.path.join(data_dir, domain)


def read_manifest(domain, data_dir=DEFAULT_DATA_DIR):
    path = os.path.join(domain_dir(domain, data_dir), MANIFEST)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No lexical data manifest for domain '{domain}': {path} does not exist.")
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_manifest(manifest, domain, data_dir=DEFAULT_DATA_DIR):
    path = os.path.join(domain_dir(domain, data_dir), MANIFEST)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')


def data_path(domain, role, data_dir=DEFAULT_DATA_DIR, vocab_version=None):
    '''
        Path of the file for `role` ('frequencies', 'phonological_matrix' or 'pronunciations') of a
        domain, for a vocabulary version (default: the domain's default version).
    '''
    manifest = read_manifest(domain, data_dir)
    _, entry = resolve_vocab_version(manifest, vocab_version)
    file = entry.get(role, manifest.get(role))
    if file is None:
        raise ValueError(f"The lexical data of '{domain}' list no {role} file in {MANIFEST}.")
    return os.path.join(domain_dir(domain, data_dir), file)


def pronunciation_method(domain, vocab_version=None, data_dir=DEFAULT_DATA_DIR):
    '''How the pronunciations of a vocabulary version were made (see the module docstring).'''
    manifest = read_manifest(domain, data_dir)
    _, entry = resolve_vocab_version(manifest, vocab_version)
    return entry.get('pronunciation_method', manifest.get('pronunciation_method', 'letters'))


def read_frequencies(path):
    '''Labels (list) and log frequencies (array) from a frequencies file: two columns, no header.'''
    df = pd.read_csv(path, header=None)
    return df[0].values.tolist(), np.array(df[1])


def vocab_versions(manifest):
    '''Names of the vocabulary versions of a manifest: the files' version, then the later ones.'''
    names = [manifest.get('vocab_version')] + list(manifest.get('vocab_versions', {}))
    return [name for name in dict.fromkeys(names) if name is not None]


def resolve_vocab_version(manifest, vocab_version=None):
    '''
        (name, entry) of the vocabulary version to use: vocab_version, or the manifest's default
        ("default_vocab_version", else the first version). entry is {} for the first version when
        "vocab_versions" has no entry for it.
    '''
    name = vocab_version or manifest.get('default_vocab_version') or manifest.get('vocab_version')
    versions = manifest.get('vocab_versions', {})
    if name in versions:
        return name, versions[name]
    if name == manifest.get('vocab_version'):      # also None == None: a manifest without versions
        return name, {}
    raise ValueError(f"No vocabulary version '{name}' for domain '{manifest.get('domain')}'. "
                     f"Available: {', '.join(vocab_versions(manifest))}.")


def read_vocab(domain, vocab_version=None, data_dir=DEFAULT_DATA_DIR):
    '''
        The vocabulary of a version (see the module docstring).

        Returns:
            labels (list), log frequencies (array), rows (index array of these words in the files, or
            None when the version is the files' vocabulary) and the version's name.
    '''
    manifest = read_manifest(domain, data_dir)
    folder = domain_dir(domain, data_dir)
    name, entry = resolve_vocab_version(manifest, vocab_version)
    labels, frequencies = read_frequencies(os.path.join(folder, manifest['frequencies']))
    fingerprint = vocab_fingerprint(labels)
    expected = manifest.get('vocab_fingerprint')
    if expected is not None and expected != fingerprint:
        raise ValueError(f"The vocabulary of '{domain}' ({manifest['frequencies']}) does not match the "
                         f"fingerprint in {MANIFEST}: {fingerprint} instead of {expected}.")
    removed = removed_words(domain, name, data_dir)['word'].tolist()
    unknown = sorted(set(removed) - set(labels))
    if unknown:
        raise ValueError(f"{entry['removed']} removes words that are not in the vocabulary of '{domain}': {unknown}")
    # words of the sets of additions that this version does not include
    left_out = set()
    for key, words in added_words(domain, data_dir).items():
        unknown = sorted(set(words) - set(labels))
        if unknown:
            raise ValueError(f"Additions '{key}' of '{domain}' are not in {manifest['frequencies']}: {unknown}")
        if key not in entry.get('additions', []):
            left_out.update(words)
    unknown = sorted(set(entry.get('additions', [])) - set(manifest.get('vocab_additions', {})))
    if unknown:
        raise ValueError(f"Vocabulary version '{name}' of '{domain}' includes unknown additions: {unknown}")
    removed = set(removed) | left_out
    if not removed:
        return labels, frequencies, None, name
    rows = np.array([i for i, word in enumerate(labels) if word not in removed], dtype=int)
    labels = [labels[i] for i in rows]
    expected = entry.get('vocab_fingerprint')
    if expected is not None and expected != vocab_fingerprint(labels):
        raise ValueError(f"Vocabulary version '{name}' of '{domain}' does not match its fingerprint in "
                         f"{MANIFEST}: {vocab_fingerprint(labels)} instead of {expected}.")
    return labels, frequencies[rows], rows, name


def added_words(domain, data_dir=DEFAULT_DATA_DIR):
    '''{name: list of words} of each set of additions in the manifest's "vocab_additions".'''
    manifest = read_manifest(domain, data_dir)
    return {key: pd.read_csv(os.path.join(domain_dir(domain, data_dir), file), keep_default_na=False)['word'].tolist()
            for key, file in manifest.get('vocab_additions', {}).items()}


def removed_words(domain, vocab_version=None, data_dir=DEFAULT_DATA_DIR):
    '''
        The words a vocabulary version removes from the files' vocabulary, as a DataFrame with
        columns word, reason and replacement (empty for the files' version).
    '''
    manifest = read_manifest(domain, data_dir)
    _, entry = resolve_vocab_version(manifest, vocab_version)
    if not entry.get('removed'):
        return pd.DataFrame(columns=['word', 'reason', 'replacement'])
    removed = pd.read_csv(os.path.join(domain_dir(domain, data_dir), entry['removed']), keep_default_na=False)
    for column in ('reason', 'replacement'):
        if column not in removed.columns:
            removed[column] = ''
    return removed


def vocab_fixes(domain, vocab_version=None, data_dir=DEFAULT_DATA_DIR):
    '''
        {misspelling: replacement} of a vocabulary version: misspellings and incomplete names that
        were removed, with the vocabulary word that cleaning puts in their place (the "replacement"
        column of the removed-words file), and the version's "spelling_fixes" for misspellings that
        were never vocabulary words. Empty for a version without either.
    '''
    removed = removed_words(domain, vocab_version, data_dir)
    fixes = {w: r for w, r in zip(removed['word'], removed['replacement']) if r}
    _, entry = resolve_vocab_version(read_manifest(domain, data_dir), vocab_version)
    fixes.update(entry.get('spelling_fixes', {}))
    return fixes


def read_embeddings(path, labels=None, float32_as_decimal=False):
    '''
        N x D embeddings from a .npy file or from a CSV with one column per word (header = words).
        If labels is given, check that the rows line up with it. float32_as_decimal: return the
        float32 values of a .npy file as float64 parsed from their shortest decimal text (see the
        module docstring).
    '''
    if path.endswith('.npy'):
        embeddings = np.load(path)
        if float32_as_decimal:
            if embeddings.dtype != np.float32:
                raise ValueError(f"{path} must hold float32 values to be read as decimals.")
            embeddings = embeddings.astype(str).astype(np.float64)
    else:
        df = pd.read_csv(path)
        if labels is not None and list(df.columns) != list(labels):
            raise ValueError(f"The words in {path} are not the vocabulary, in vocabulary order.")
        embeddings = df.values.T
    if labels is not None and embeddings.shape[0] != len(labels):
        raise ValueError(f"{path} has {embeddings.shape[0]} rows for {len(labels)} words.")
    return embeddings


PHONOLOGICAL_SCALE = 1000


def write_phonological(matrix, path):
    '''
        Save a symmetric phonological similarity matrix with 3 decimals as a compressed .npz: the
        upper triangle (diagonal included, row by row) times 1000, as uint16. Raises an error if
        the matrix is not symmetric or has more than 3 decimals, so nothing is lost.
    '''
    matrix = np.asarray(matrix, dtype=np.float64)
    scaled = np.rint(matrix * PHONOLOGICAL_SCALE)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.array_equal(matrix, matrix.T):
        raise ValueError("The phonological matrix must be square and symmetric.")
    if not np.array_equal(scaled / PHONOLOGICAL_SCALE, matrix) or scaled.min() < 0 or scaled.max() > 65535:
        raise ValueError("The phonological matrix must have values in [0, 65.535] with at most 3 decimals.")
    upper = scaled[np.triu_indices(len(matrix))].astype(np.uint16)
    np.savez_compressed(path, upper=upper, size=np.array(len(matrix)), scale=np.array(PHONOLOGICAL_SCALE))


def read_phonological(path):
    '''The N x N phonological similarity matrix (float64) from a .npz made by write_phonological, or a CSV.'''
    if not path.endswith('.npz'):
        return np.loadtxt(path, delimiter=',')
    with np.load(path) as data:
        n, scale, upper = int(data['size']), int(data['scale']), data['upper']
    matrix = np.empty((n, n))
    rows, cols = np.triu_indices(n)
    values = upper / scale
    matrix[rows, cols] = values
    matrix[cols, rows] = values
    return matrix


def cosine_matrix(embeddings, decimals=None, blocks=None):
    '''
        N x N cosine similarities of the rows of `embeddings`, in float64, optionally rounded.

        blocks: sizes of consecutive groups of rows (the first vocabulary, then each set of added
        words; default: one group). The similarities of a group with itself and the rows before it
        come from one matrix product, as in Lexicon.extend. The last digits of a product can depend
        on its size, so this keeps the values of the earlier rows when words are added.
    '''
    unit = np.asarray(embeddings, dtype=np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    n = len(unit)
    blocks = [n] if blocks is None else list(blocks)
    if sum(blocks) != n:
        raise ValueError(f"The blocks ({sum(blocks)} rows) do not cover the {n} embeddings.")
    sim = np.empty((n, n))
    start = 0
    for size in blocks:
        end = start + size
        rows = unit[start:end] @ unit[:end].T
        sim[start:end, :end] = rows
        sim[:start, start:end] = rows[:, :start].T
        start = end
    if decimals is not None:
        sim = np.round(sim, decimals)
    return sim


def addition_blocks(domain, labels, data_dir=DEFAULT_DATA_DIR):
    '''
        Sizes of the groups of rows of the files' vocabulary (labels): the first vocabulary, then each
        set of additions, in the order of the files. Each set must be one run of rows after the first
        vocabulary.
    '''
    sets = list(added_words(domain, data_dir).items())
    if not sets:
        return [len(labels)]
    index = {word: i for i, word in enumerate(labels)}
    starts = []
    for key, words in sets:
        rows = sorted(index[w] for w in words)
        if rows != list(range(rows[0], rows[0] + len(rows))):
            raise ValueError(f"The words of additions '{key}' of '{domain}' are not consecutive rows of the files.")
        starts.append((rows[0], len(rows)))
    starts.sort()
    first = starts[0][0]
    if first + sum(size for _, size in starts) != len(labels):
        raise ValueError(f"The additions of '{domain}' are not the last rows of the files.")
    return [first] + [size for _, size in starts]


class Lexicon:
    '''
        The lexical data the pipeline uses for one domain and embedding model.

        labels (list), frequencies (N array), embeddings (N x D array), semantic_matrix and
        phonological_matrix (N x N arrays), and info: a dict that describes the data and goes into
        the results (domain, embedding model, template, vocab version, size and fingerprint).
        sources lists 'base' or 'addition' for each word; decimals is the rounding of the semantic
        similarities (None: not rounded).
    '''
    def __init__(self, labels, frequencies, embeddings, semantic_matrix, phonological_matrix, info,
                 sources=None, decimals=None):
        self.labels = labels
        self.frequencies = frequencies
        self.embeddings = embeddings
        self.semantic_matrix = semantic_matrix
        self.phonological_matrix = phonological_matrix
        self.info = info
        self.sources = list(sources) if sources is not None else ['base'] * len(labels)
        self.decimals = decimals

    def extend(self, words, frequencies, embeddings, phonological_rows):
        '''
            A new Lexicon with words appended (the vocabulary additions, see forager.additions).

            Args:
                words (list of str): M new words, none of them already in the vocabulary.
                frequencies (M array): their log frequencies.
                embeddings (M x D array): their embeddings, made with this lexicon's model and template.
                phonological_rows (M x (N + M) array): each new word's phonological similarity to the
                    N current words and to the M new words, in that order.
            The current pairs keep their values exactly; the new rows of the semantic matrix are the
            cosine of the new embeddings with all embeddings, rounded like the current ones.
        '''
        words = list(words)
        n, m = len(self.labels), len(words)
        if m == 0:
            return self
        clash = set(words) & set(self.labels)
        if clash or len(set(words)) < m:
            raise ValueError(f"Words to add must be new and distinct: {sorted(clash) or words}")
        embeddings = np.asarray(embeddings)
        phonological_rows = np.asarray(phonological_rows, dtype=float)
        if embeddings.shape != (m, self.embeddings.shape[1]):
            raise ValueError(f"Expected {m} x {self.embeddings.shape[1]} embeddings, got {embeddings.shape}.")
        if phonological_rows.shape != (m, n + m):
            raise ValueError(f"Expected {m} x {n + m} phonological rows, got {phonological_rows.shape}.")

        vectors = np.vstack([self.embeddings, embeddings.astype(self.embeddings.dtype)])
        unit = np.asarray(vectors, dtype=np.float64)
        unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
        new_rows = unit[n:] @ unit.T
        if self.decimals is not None:
            new_rows = np.round(new_rows, self.decimals)
        semantic = np.empty((n + m, n + m))
        semantic[:n, :n] = self.semantic_matrix
        semantic[n:, :] = new_rows
        semantic[:n, n:] = new_rows[:, :n].T

        phonological = np.empty((n + m, n + m))
        phonological[:n, :n] = self.phonological_matrix
        phonological[n:, :] = phonological_rows
        phonological[:n, n:] = phonological_rows[:, :n].T

        labels = self.labels + words
        info = dict(self.info)
        info['additions_count'] = info.get('additions_count', 0) + m
        info['additions_fingerprint'] = vocab_fingerprint(labels)
        return Lexicon(labels, np.concatenate([self.frequencies, np.asarray(frequencies, dtype=float)]), vectors,
                       semantic, phonological, info, self.sources + ['addition'] * m, self.decimals)


def _embedding_entry(manifest, domain, embeddings):
    available = manifest.get('embeddings', {})
    if embeddings not in available:
        raise ValueError(
            f"No '{embeddings}' embeddings for domain '{domain}'. Available: {sorted(available)}. "
            f"New embeddings are made with create_lexical_data.py.")
    return available[embeddings]


def _info(manifest, domain, embeddings, entry, labels, vocab_version):
    info = {
        'domain': domain,
        'embeddings': embeddings,
        'embedding_model': entry.get('model'),
        'embedding_template': entry.get('template'),
        'similarity': 'cosine' + (f", rounded to {entry['round']} decimals" if entry.get('round') is not None else ''),
        'vocab_version': vocab_version,
        'vocab_size': len(labels),
        'vocab_fingerprint': vocab_fingerprint(labels),
    }
    # only for the versions that name a method, so the info of the earlier versions does not change
    _, version = resolve_vocab_version(manifest, vocab_version)
    method = version.get('pronunciation_method', manifest.get('pronunciation_method'))
    if method is not None:
        info['pronunciation_method'] = method
    return info


def describe_lexicon(domain, embeddings=DEFAULT_EMBEDDINGS, data_dir=DEFAULT_DATA_DIR, vocab_version=None):
    '''The info dict of load_lexicon, without loading the embeddings and matrices.'''
    manifest = read_manifest(domain, data_dir)
    entry = _embedding_entry(manifest, domain, embeddings)
    labels, _, _, name = read_vocab(domain, vocab_version, data_dir)
    return _info(manifest, domain, embeddings, entry, labels, name)


def read_pronunciations(domain, data_dir=DEFAULT_DATA_DIR, vocab_version=None):
    '''
        {word: pronunciation (list of ARPAbet phonemes)} for every word of the frequencies file, from
        the pronunciations of a vocabulary version (default: the domain's default version).
    '''
    with open(data_path(domain, 'pronunciations', data_dir, vocab_version), encoding='utf-8') as f:
        return json.load(f)


def load_lexicon(domain, embeddings=DEFAULT_EMBEDDINGS, data_dir=DEFAULT_DATA_DIR, additions=None, vocab_version=None):
    '''
        Load the lexical data of a domain with the named embeddings (a key of the manifest's
        "embeddings"). Raises an error that names the available embeddings if there is no such key.
        vocab_version: a vocabulary version of the manifest (default: its default_vocab_version).
        additions: optional forager.additions.Additions (words, frequencies, embeddings,
        phonological rows) appended to the vocabulary with Lexicon.extend.
    '''
    manifest = read_manifest(domain, data_dir)
    folder = domain_dir(domain, data_dir)
    entry = _embedding_entry(manifest, domain, embeddings)

    labels, frequencies, rows, name = read_vocab(domain, vocab_version, data_dir)
    file_labels = labels if rows is None else read_frequencies(os.path.join(folder, manifest['frequencies']))[0]
    fingerprint = vocab_fingerprint(file_labels)
    if entry.get('vocab_fingerprint') not in (None, fingerprint):
        raise ValueError(f"The '{embeddings}' embeddings of '{domain}' were made for another vocabulary "
                         f"({entry['vocab_fingerprint']}, the vocabulary is {fingerprint}).")

    vectors = read_embeddings(os.path.join(folder, entry['file']), file_labels, entry.get('float32_as_decimal', False))
    # the cosine is computed over all the files' words (the first vocabulary, then each set of additions,
    # see cosine_matrix), then subset, so that every pair keeps its value in every version
    semantic_matrix = cosine_matrix(vectors, entry.get('round'), addition_blocks(domain, file_labels, data_dir))
    phonological_matrix = read_phonological(data_path(domain, 'phonological_matrix', data_dir, name))
    if phonological_matrix.shape != (len(file_labels), len(file_labels)):
        raise ValueError(f"The phonological matrix of '{domain}' is {phonological_matrix.shape} "
                         f"for {len(file_labels)} words.")
    if rows is not None:
        vectors = vectors[rows]
        semantic_matrix = semantic_matrix[np.ix_(rows, rows)]
        phonological_matrix = phonological_matrix[np.ix_(rows, rows)]

    info = _info(manifest, domain, embeddings, entry, labels, name)
    lexicon = Lexicon(labels, frequencies, vectors, semantic_matrix, phonological_matrix, info,
                      decimals=entry.get('round'))
    if additions is not None and len(additions.words):
        lexicon = lexicon.extend(additions.words, additions.frequencies, additions.embeddings, additions.phonological)
    return lexicon
