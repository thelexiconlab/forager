'''
Lexical data for one domain: the vocabulary, word frequencies, phonological similarities and
word embeddings, read from data/lexical_data/<domain>/.

Each domain folder holds a manifest, lexicon.json, that names the file for each role, so no
code depends on file names:

    {
      "domain": "animals",
      "vocab_version": "2026-10-23",
      "vocab": "vocab.csv",
      "frequencies": "USE_frequencies.csv",
      "phonological_matrix": "USE_phonological_matrix.csv",
      "vocab_fingerprint": "sha256:...",
      "embeddings": {
        "use": {"file": "USE_embeddings.csv", "model": "...", "template": null, "round": 3},
        "gte": {"file": "gte-large_embeddings.npy", "model": "thenlper/gte-large", ...}
      }
    }

Frequencies and phonology don't depend on the embedding model; the older files keep their USE_
names. Embeddings are stored as an N x D array, in vocab order: a .npy file, or the older CSV with
one column per word. The semantic similarity matrix is their cosine, computed at load time.
"round" rounds it to that many decimals (the shipped USE matrices were rounded to 3).

This module only needs numpy and pandas. Computing new embeddings is in forager.embeddings.
'''
import hashlib
import json
import os

import numpy as np
import pandas as pd

MANIFEST = 'lexicon.json'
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


def data_path(domain, role, data_dir=DEFAULT_DATA_DIR):
    '''Path of the file for `role` ('vocab', 'frequencies' or 'phonological_matrix') of a domain.'''
    return os.path.join(domain_dir(domain, data_dir), read_manifest(domain, data_dir)[role])


def read_frequencies(path):
    '''Labels (list) and log frequencies (array) from a frequencies file: two columns, no header.'''
    df = pd.read_csv(path, header=None)
    return df[0].values.tolist(), np.array(df[1])


def read_embeddings(path, labels=None):
    '''
        N x D embeddings from a .npy file or from a CSV with one column per word (header = words).
        If labels is given, check that the rows line up with it.
    '''
    if path.endswith('.npy'):
        embeddings = np.load(path)
    else:
        df = pd.read_csv(path)
        if labels is not None and list(df.columns) != list(labels):
            raise ValueError(f"The words in {path} are not the vocabulary, in vocabulary order.")
        embeddings = df.values.T
    if labels is not None and embeddings.shape[0] != len(labels):
        raise ValueError(f"{path} has {embeddings.shape[0]} rows for {len(labels)} words.")
    return embeddings


def cosine_matrix(embeddings, decimals=None):
    '''N x N cosine similarities of the rows of `embeddings`, in float64, optionally rounded.'''
    unit = np.asarray(embeddings, dtype=np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    sim = unit @ unit.T
    if decimals is not None:
        sim = np.round(sim, decimals)
    return sim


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


def _info(manifest, domain, embeddings, entry, labels):
    return {
        'domain': domain,
        'embeddings': embeddings,
        'embedding_model': entry.get('model'),
        'embedding_template': entry.get('template'),
        'similarity': 'cosine' + (f", rounded to {entry['round']} decimals" if entry.get('round') is not None else ''),
        'vocab_version': manifest.get('vocab_version'),
        'vocab_size': len(labels),
        'vocab_fingerprint': vocab_fingerprint(labels),
    }


def describe_lexicon(domain, embeddings='use', data_dir=DEFAULT_DATA_DIR):
    '''The info dict of load_lexicon, without loading the embeddings and matrices.'''
    manifest = read_manifest(domain, data_dir)
    entry = _embedding_entry(manifest, domain, embeddings)
    labels, _ = read_frequencies(os.path.join(domain_dir(domain, data_dir), manifest['frequencies']))
    return _info(manifest, domain, embeddings, entry, labels)


def read_pronunciations(domain, data_dir=DEFAULT_DATA_DIR):
    '''{word: first pronunciation (list of ARPAbet phonemes)} for the vocabulary of a domain.'''
    manifest = read_manifest(domain, data_dir)
    if 'pronunciations' not in manifest:
        raise ValueError(f"The lexical data of '{domain}' list no pronunciations file in {MANIFEST}.")
    with open(os.path.join(domain_dir(domain, data_dir), manifest['pronunciations']), encoding='utf-8') as f:
        return json.load(f)


def load_lexicon(domain, embeddings='use', data_dir=DEFAULT_DATA_DIR, additions=None):
    '''
        Load the lexical data of a domain with the named embeddings (a key of the manifest's
        "embeddings"). Raises an error that names the available embeddings if there is no such key.
        additions: optional forager.additions.Additions (words, frequencies, embeddings,
        phonological rows) appended to the vocabulary with Lexicon.extend.
    '''
    manifest = read_manifest(domain, data_dir)
    folder = domain_dir(domain, data_dir)
    entry = _embedding_entry(manifest, domain, embeddings)

    labels, frequencies = read_frequencies(os.path.join(folder, manifest['frequencies']))
    fingerprint = vocab_fingerprint(labels)
    expected = manifest.get('vocab_fingerprint')
    if expected is not None and expected != fingerprint:
        raise ValueError(f"The vocabulary of '{domain}' ({manifest['frequencies']}) does not match the "
                         f"fingerprint in {MANIFEST}: {fingerprint} instead of {expected}.")
    if entry.get('vocab_fingerprint') not in (None, fingerprint):
        raise ValueError(f"The '{embeddings}' embeddings of '{domain}' were made for another vocabulary "
                         f"({entry['vocab_fingerprint']}, the vocabulary is {fingerprint}).")

    vectors = read_embeddings(os.path.join(folder, entry['file']), labels)
    semantic_matrix = cosine_matrix(vectors, entry.get('round'))
    phonological_matrix = np.loadtxt(os.path.join(folder, manifest['phonological_matrix']), delimiter=',')
    if phonological_matrix.shape != (len(labels), len(labels)):
        raise ValueError(f"The phonological matrix of '{domain}' is {phonological_matrix.shape} "
                         f"for {len(labels)} words.")

    info = _info(manifest, domain, embeddings, entry, labels)
    lexicon = Lexicon(labels, frequencies, vectors, semantic_matrix, phonological_matrix, info,
                      decimals=entry.get('round'))
    if additions is not None and len(additions.words):
        lexicon = lexicon.extend(additions.words, additions.frequencies, additions.embeddings, additions.phonological)
    return lexicon
