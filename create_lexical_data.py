'''
Create lexical data for forager in data/lexical_data/<domain>/.

For a domain that already has lexical data (a lexicon.json manifest), this embeds its vocabulary
with another model and adds the embeddings to the manifest. The vocabulary, frequencies and
phonological matrix are not touched:

    python create_lexical_data.py --domain animals --embeddings gte
    python create_lexical_data.py --domain animals --embeddings gte --template "an animal: {}" --name gte_template

For a new domain, give a word list (one word per line). This also writes vocab.csv,
frequencies.csv and phonological_matrix.csv; the phonological matrix takes a while for big vocabs:

    python create_lexical_data.py --domain instruments --embeddings gte --words instruments.txt

GTE needs sentence-transformers and PyTorch (pip install 'forager[gte]', Python 3.9 or newer);
USE needs tensorflow and tensorflow-hub (pip install 'forager[use]').
'''
import argparse
import datetime
import os
import re

import numpy as np
import pandas as pd

from forager.embeddings import MODELS, embed_words
from forager.lexicon import (DEFAULT_DATA_DIR, MANIFEST, domain_dir, read_frequencies, read_manifest,
                             vocab_fingerprint, write_manifest)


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


def create_domain(domain, words, embeddings='gte', model=None, template=None, data_dir=DEFAULT_DATA_DIR,
                  device=None):
    '''Create the lexical data of a new domain from a word list.'''
    from forager.frequency import get_frequencies
    from forager.cues import phonology_funcs

    folder = domain_dir(domain, data_dir)
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise SystemExit(f"'{domain}' already has lexical data in {folder}; to add embeddings, leave out --words.")
    os.makedirs(folder, exist_ok=True)
    labels = sorted(set(w.strip().lower() for w in words if w.strip()))
    pd.DataFrame(labels).to_csv(os.path.join(folder, 'vocab.csv'), index=False, header=['vocab'])
    get_frequencies(labels, folder)
    phonology_funcs.create_phonological_matrix(labels, folder)
    write_manifest({'domain': domain, 'vocab_version': datetime.date.today().isoformat(), 'vocab': 'vocab.csv',
                    'frequencies': 'frequencies.csv', 'phonological_matrix': 'phonological_matrix.csv',
                    'vocab_fingerprint': vocab_fingerprint(labels), 'embeddings': {}}, domain, data_dir)
    print(f"Saved vocab.csv, frequencies.csv and phonological_matrix.csv for {len(labels)} words in {folder}")
    return add_embeddings(domain, embeddings, model, template, data_dir=data_dir, device=device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create lexical data (embeddings, frequencies, phonology) for forager.')
    parser.add_argument('--domain', required=True, help='domain folder under data/lexical_data, e.g. animals')
    parser.add_argument('--embeddings', default='gte', choices=sorted(MODELS), help='embedding family (default: gte)')
    parser.add_argument('--model', default=None, help='model name (default: thenlper/gte-large for gte, USE v4 for use)')
    parser.add_argument('--template', default=None, help="text around each word, with {} for the word, e.g. 'an animal: {}'")
    parser.add_argument('--name', default=None, help='name of the embeddings in lexicon.json (default: the --embeddings value)')
    parser.add_argument('--words', default=None, help='for a new domain: a file with one word per line')
    parser.add_argument('--data_dir', default=DEFAULT_DATA_DIR, help='lexical data folder (default: data/lexical_data)')
    parser.add_argument('--device', default=None, help="device for gte, e.g. 'cpu' or 'cuda'")
    parser.add_argument('--overwrite', action='store_true', help='replace embeddings of the same name')
    args = parser.parse_args()

    if args.words:
        with open(args.words, encoding='utf-8') as f:
            create_domain(args.domain, f.read().splitlines(), args.embeddings, args.model, args.template,
                          args.data_dir, args.device)
    else:
        add_embeddings(args.domain, args.embeddings, args.model, args.template, args.name, args.data_dir,
                       args.overwrite, args.device)
