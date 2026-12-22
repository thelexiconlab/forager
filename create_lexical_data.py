'''
Create lexical data for forager in data/lexical_data/<domain>/.

For a domain that already has lexical data (a lexicon.json manifest), this embeds its vocabulary
with another model and adds the embeddings to the manifest. The vocabulary, frequencies and
phonological matrix are not touched:

    python create_lexical_data.py --domain animals --embeddings gte
    python create_lexical_data.py --domain animals --embeddings gte --template "an animal: {}" --name gte_template

For a new domain, give a word list (one word per line), a WordNet branch, or both, and the
category as a phrase for the category check ("This is <label>.", see forager/category.py). This
also writes frequencies.csv (the vocabulary and its frequencies), phonological_matrix.npz,
pronunciations.json and category_terms.txt.gz; the phonological matrix takes a while for big vocabs:

    python create_lexical_data.py --domain instruments --words instruments.txt --label "a musical instrument"
    python create_lexical_data.py --domain instruments --wordnet musical_instrument.n.01 --label "a musical instrument"

--wordnet takes a WordNet synset name (nltk's WordNet 3.0, downloaded on first use); its words and
those of every synset below it are added to the vocabulary and to the known category members.
Review the vocabulary before using it: WordNet branches contain rare and odd entries.

GTE needs sentence-transformers and PyTorch (pip install 'forager[gte]', Python 3.9 or newer);
USE needs tensorflow and tensorflow-hub (pip install 'forager[use]').
'''
import argparse
import datetime
import gzip
import json
import os
import re

import numpy as np
import pandas as pd

from forager.embeddings import MODELS, embed_words
from forager.lexicon import (DEFAULT_DATA_DIR, MANIFEST, domain_dir, read_frequencies, read_manifest,
                             vocab_fingerprint, write_manifest, write_phonological)

# how the words of a new domain are pronounced (see forager.cues.phonology_funcs.pronounce)
PRONUNCIATION_METHOD = 'words'


def embeddings_file_name(model, template=None):
    '''e.g. gte-large_embeddings.npy, or gte-large_an-animal_embeddings.npy with a template.'''
    name = model.rstrip('/').split('/')[-1]
    if template not in (None, '{}'):
        tag = re.sub(r'[^a-z0-9]+', '-', template.replace('{}', '').lower()).strip('-')
        name += '_' + (tag or 'template')
    return name + '_embeddings.npy'


def _library_versions(embeddings):
    versions = {}
    modules = ['sentence_transformers', 'torch'] if embeddings == 'gte' else ['tensorflow', 'tensorflow_hub']
    for module in modules:
        try:
            versions[module] = __import__(module).__version__
        except Exception:
            pass
    return versions


def add_embeddings(domain, embeddings='gte', model=None, template=None, name=None, data_dir=DEFAULT_DATA_DIR,
                   overwrite=False, device=None):
    '''Embed the vocabulary of an existing domain and add the embeddings to its manifest.'''
    manifest = read_manifest(domain, data_dir)
    folder = domain_dir(domain, data_dir)
    name = name or embeddings
    model = model or MODELS[embeddings]
    if template == '{}':
        template = None
    if name in manifest.get('embeddings', {}) and not overwrite:
        raise SystemExit(f"'{name}' embeddings already exist for '{domain}'; use --overwrite or another --name.")

    labels, _ = read_frequencies(os.path.join(folder, manifest['frequencies']))
    vectors = embed_words(labels, embeddings, model=model, template=template, device=device)
    file_name = embeddings_file_name(model, template)
    np.save(os.path.join(folder, file_name), vectors)

    entry = {'file': file_name, 'model': model, 'template': template, 'dim': int(vectors.shape[1]),
             'round': None, 'normalized': True, 'precision': 'float32', 'vocab_fingerprint': vocab_fingerprint(labels),
             'created': datetime.date.today().isoformat()}
    entry.update(_library_versions(embeddings))
    manifest.setdefault('embeddings', {})[name] = entry
    write_manifest(manifest, domain, data_dir)
    print(f"Saved {vectors.shape[0]} x {vectors.shape[1]} embeddings as {file_name} in {folder}, "
          f"listed as '{name}' in {MANIFEST}")
    return vectors


def wordnet_branch(synset_name):
    '''Words of a WordNet synset and of every synset below it (nltk WordNet 3.0), normalised.'''
    import nltk
    from forager.utils import normalize_entry
    try:
        from nltk.corpus import wordnet as wn
        root = wn.synset(synset_name)
    except LookupError:
        nltk.download('wordnet')
        from nltk.corpus import wordnet as wn
        root = wn.synset(synset_name)
    print(f"WordNet {synset_name}: {root.definition()}")
    words = set()
    for synset in [root] + list(root.closure(lambda s: s.hyponyms() + s.instance_hyponyms())):
        for lemma in synset.lemma_names():
            word = normalize_entry(lemma.replace('_', ' '))
            if len(word) > 1 and lemma == lemma.lower():   # skip proper names and Latin genus names
                words.add(word)
    return words


def write_phonology(labels, folder):
    '''
        Write pronunciations.json (the pronunciation of each word, from CMUdict and, for words it
        does not have, g2p_en; see forager.cues.phonology_funcs.word_pronunciation) and
        phonological_matrix.npz (normalised edit distance of the pronunciations, rounded to 3
        decimals like the shipped matrices; see forager.lexicon.write_phonological).
    '''
    from tqdm import tqdm
    from forager.cues import phonology_funcs
    prons = {w: phonology_funcs.pronounce(w, PRONUNCIATION_METHOD) for w in labels}
    prons = {w: p if p is not None else list(re.sub('[^a-z]', '', w)) for w, p in prons.items()}
    with open(os.path.join(folder, 'pronunciations.json'), 'w', encoding='utf-8') as f:
        json.dump(prons, f, separators=(',', ':'))
        f.write('\n')
    ordered = [prons[w] for w in labels]
    sim = np.array([phonology_funcs.similarity_row(p, ordered) for p in tqdm(ordered)])
    np.fill_diagonal(sim, 1.0)
    write_phonological(sim, os.path.join(folder, 'phonological_matrix.npz'))


def create_domain(domain, words, embeddings='gte', model=None, template=None, data_dir=DEFAULT_DATA_DIR,
                  device=None, label=None, wordnet=None):
    '''Create the lexical data of a new domain from a word list and/or a WordNet branch.'''
    from forager.frequency import get_frequencies
    from forager.utils import normalize_entry

    folder = domain_dir(domain, data_dir)
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise SystemExit(f"'{domain}' already has lexical data in {folder}; to add embeddings, leave out --words.")
    branch = wordnet_branch(wordnet) if wordnet else set()
    labels = sorted({normalize_entry(w) for w in words if len(normalize_entry(w)) > 1} | branch)
    if not labels:
        raise SystemExit("No words: give --words and/or --wordnet.")
    if len(labels) < 100:
        print(f"Warning: the vocabulary has only {len(labels)} words. The foraging models compare each "
              f"response with every vocabulary word, so a small vocabulary makes their results less meaningful.")
    os.makedirs(folder, exist_ok=True)
    get_frequencies(labels, folder)
    write_phonology(labels, folder)
    terms = sorted(set(labels) | branch)
    with gzip.GzipFile(os.path.join(folder, 'category_terms.txt.gz'), 'wb', mtime=0) as f:
        f.write(('\n'.join(terms) + '\n').encode('utf-8'))
    manifest = {'domain': domain, 'vocab_version': datetime.date.today().isoformat(),
                'frequencies': 'frequencies.csv', 'phonological_matrix': 'phonological_matrix.npz',
                'pronunciations': 'pronunciations.json', 'pronunciation_method': PRONUNCIATION_METHOD,
                'vocab_fingerprint': vocab_fingerprint(labels),
                'embeddings': {}}
    if label:
        sources = ['word list'] if words else []
        if wordnet:
            sources.append(f'WordNet 3.0 (nltk), {wordnet} and its hyponyms')
        manifest['category'] = {'label': label, 'terms': 'category_terms.txt.gz', 'terms_sources': sources,
                                'nli_model': 'MoritzLaurer/deberta-v3-large-zeroshot-v2.0',
                                'nli_template': 'This is {}.', 'nli_threshold': 0.2}
    else:
        print("No --label given: vocabulary expansion (run_foraging.py --vocab expand) needs it to check new words.")
    write_manifest(manifest, domain, data_dir)
    print(f"Saved frequencies.csv, phonological_matrix.npz, pronunciations.json and "
          f"category_terms.txt.gz for {len(labels)} words in {folder}")
    return add_embeddings(domain, embeddings, model, template, data_dir=data_dir, device=device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create lexical data (embeddings, frequencies, phonology) for forager.')
    parser.add_argument('--domain', required=True, help='domain folder under data/lexical_data, e.g. animals')
    parser.add_argument('--embeddings', default='gte', choices=sorted(MODELS), help='embedding family (default: gte)')
    parser.add_argument('--model', default=None, help='model name (default: thenlper/gte-large for gte, USE v4 for use)')
    parser.add_argument('--template', default=None, help="text around each word, with {} for the word, e.g. 'an animal: {}'")
    parser.add_argument('--name', default=None, help='name of the embeddings in lexicon.json (default: the --embeddings value)')
    parser.add_argument('--words', default=None, help='for a new domain: a file with one word per line')
    parser.add_argument('--wordnet', default=None, help='for a new domain: a WordNet synset whose branch is added, e.g. musical_instrument.n.01')
    parser.add_argument('--label', default=None, help='for a new domain: the category as a phrase, e.g. "a musical instrument"')
    parser.add_argument('--data_dir', default=DEFAULT_DATA_DIR, help='lexical data folder (default: data/lexical_data)')
    parser.add_argument('--device', default=None, help="device for gte, e.g. 'cpu' or 'cuda'")
    parser.add_argument('--overwrite', action='store_true', help='replace embeddings of the same name')
    args = parser.parse_args()

    if args.words or args.wordnet:
        words = []
        if args.words:
            with open(args.words, encoding='utf-8') as f:
                words = f.read().splitlines()
        create_domain(args.domain, words, args.embeddings, args.model, args.template, args.data_dir, args.device,
                      args.label, args.wordnet)
    else:
        add_embeddings(args.domain, args.embeddings, args.model, args.template, args.name, args.data_dir,
                       args.overwrite, args.device)
