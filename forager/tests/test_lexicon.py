import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from forager.lexicon import (cosine_matrix, describe_lexicon, load_lexicon, read_embeddings, read_manifest,
                             vocab_fingerprint, write_manifest)
from forager.foraging import start_rng
from forager.embeddings import apply_template, embed_words

parentfolder = os.path.join(os.path.dirname(__file__), "../../data/")
lexical_dir = parentfolder + "lexical_data"
repo_root = os.path.join(os.path.dirname(__file__), "../..")


def load_create_lexical_data():
    spec = importlib.util.spec_from_file_location('create_lexical_data', os.path.join(repo_root, 'create_lexical_data.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def toy_domain(tmp_path):
    '''A three-word domain with .npy embeddings, in a temporary data folder.'''
    folder = tmp_path / 'toy'
    folder.mkdir()
    labels = ['cat', 'dog', 'polar bear']
    pd.DataFrame({'w': labels, 'f': [4.0, 4.2, 2.5]}).to_csv(folder / 'frequencies.csv', header=False, index=False)
    phon = np.array([[1, .2, .1], [.2, 1, .3], [.1, .3, 1]])
    pd.DataFrame(phon).to_csv(folder / 'phonological_matrix.csv', header=False, index=False)
    emb = np.array([[1, 0, 0], [.6, .8, 0], [0, .6, .8]], dtype=np.float32)
    np.save(folder / 'toy_embeddings.npy', emb)
    write_manifest({'domain': 'toy', 'vocab_version': 'test', 'vocab': 'vocab.csv',
                    'frequencies': 'frequencies.csv', 'phonological_matrix': 'phonological_matrix.csv',
                    'vocab_fingerprint': vocab_fingerprint(labels),
                    'embeddings': {'gte': {'file': 'toy_embeddings.npy', 'model': 'toy-model', 'template': None,
                                           'round': None, 'vocab_fingerprint': vocab_fingerprint(labels)}}},
                   'toy', str(tmp_path))
    return str(tmp_path)


# ---------------------------------------------------------------- shipped data

@pytest.mark.parametrize('domain', ['animals', 'foods', 'occupations'])
def test_use_cosine_reproduces_the_shipped_similarity_matrix(domain):
    '''The USE semantic matrix computed at load time equals the one shipped as a CSV, exactly.'''
    shipped = os.path.join(lexical_dir, domain, 'USE_semantic_matrix.csv')
    if not os.path.exists(shipped) or os.path.getsize(shipped) < 1000:
        pytest.skip("shipped matrix not available (git lfs pull)")
    lexicon = load_lexicon(domain, 'use', data_dir=lexical_dir)
    assert np.array_equal(lexicon.semantic_matrix, np.loadtxt(shipped, delimiter=','))
    assert lexicon.labels == pd.read_csv(os.path.join(lexical_dir, domain, 'vocab.csv'))['vocab'].tolist()


def test_info_describes_the_data():
    info = describe_lexicon('animals', 'use', data_dir=lexical_dir)
    assert info['embeddings'] == 'use' and 'universal-sentence-encoder' in info['embedding_model']
    assert info['vocab_size'] == 4139
    assert info['vocab_fingerprint'] == read_manifest('animals', lexical_dir)['vocab_fingerprint']
    assert info['similarity'] == 'cosine, rounded to 3 decimals'


# ---------------------------------------------------------------- loader

def test_load_lexicon_from_npy(toy_domain):
    lexicon = load_lexicon('toy', 'gte', data_dir=toy_domain)
    assert lexicon.labels == ['cat', 'dog', 'polar bear']
    assert np.allclose(lexicon.semantic_matrix[0], [1, .6, 0], atol=1e-6)
    assert lexicon.semantic_matrix.dtype == np.float64
    assert lexicon.info['embedding_model'] == 'toy-model' and lexicon.info['similarity'] == 'cosine'


def test_unknown_embeddings_name_the_available_ones(toy_domain):
    with pytest.raises(ValueError, match=r"No 'use' embeddings for domain 'toy'. Available: \['gte'\]"):
        load_lexicon('toy', 'use', data_dir=toy_domain)
    with pytest.raises(FileNotFoundError):
        load_lexicon('nope', 'gte', data_dir=toy_domain)


def test_changed_vocabulary_is_caught(toy_domain):
    path = os.path.join(toy_domain, 'toy', 'frequencies.csv')
    pd.DataFrame({'w': ['cat', 'dog', 'bear'], 'f': [4.0, 4.2, 2.5]}).to_csv(path, header=False, index=False)
    with pytest.raises(ValueError, match='does not match the fingerprint'):
        load_lexicon('toy', 'gte', data_dir=toy_domain)


def test_embeddings_made_for_another_vocabulary_are_caught(toy_domain):
    manifest = read_manifest('toy', toy_domain)
    manifest['embeddings']['gte']['vocab_fingerprint'] = vocab_fingerprint(['a', 'b', 'c'])
    write_manifest(manifest, 'toy', toy_domain)
    with pytest.raises(ValueError, match='made for another vocabulary'):
        load_lexicon('toy', 'gte', data_dir=toy_domain)


def test_csv_embeddings_must_follow_the_vocabulary(tmp_path):
    path = str(tmp_path / 'e.csv')
    pd.DataFrame({'dog': [1, 0], 'cat': [0, 1]}).to_csv(path, index=False)
    assert read_embeddings(path).shape == (2, 2)
    with pytest.raises(ValueError, match='vocabulary order'):
        read_embeddings(path, ['cat', 'dog'])


def test_cosine_matrix_rounds_only_when_asked():
    emb = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert cosine_matrix(emb)[0, 1] == pytest.approx(0.8)
    assert cosine_matrix(emb * 3)[0, 1] == pytest.approx(0.8)          # scale doesn't matter
    assert cosine_matrix([[1.0, 0.0], [1.0, 1.0]], decimals=2)[0, 1] == 0.71


def test_fingerprint_depends_on_words_and_order():
    assert vocab_fingerprint(['cat', 'dog']) == vocab_fingerprint(['cat', 'dog'])
    assert vocab_fingerprint(['cat', 'dog']) != vocab_fingerprint(['dog', 'cat'])
    assert vocab_fingerprint(['cat', 'dog']).startswith('sha256:')


# ---------------------------------------------------------------- seeded model fits

def test_start_rng_depends_on_subject_and_seed_not_on_order():
    first = [start_rng(s).random(3) for s in [51, 52, (51, 2)]]
    again = [start_rng(s).random(3) for s in [(51, 2), 52, 51]][::-1]
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first[0], first[1])
    assert not np.array_equal(start_rng(51, seed=1).random(3), first[0])


# ---------------------------------------------------------------- creating embeddings

def test_apply_template():
    assert apply_template(['bat']) == ['bat']
    assert apply_template(['bat'], 'an animal: {}') == ['an animal: bat']
    with pytest.raises(ValueError):
        apply_template(['bat'], 'an animal')


def test_embed_words_explains_the_missing_extra():
    if importlib.util.find_spec('sentence_transformers') is not None:
        pytest.skip('sentence-transformers is installed')
    with pytest.raises(ImportError, match=r"forager\[gte\]"):
        embed_words(['cat'], 'gte')


def test_embeddings_file_name():
    cld = load_create_lexical_data()
    assert cld.embeddings_file_name('thenlper/gte-large') == 'gte-large_embeddings.npy'
    assert cld.embeddings_file_name('thenlper/gte-large', '{}') == 'gte-large_embeddings.npy'
    assert cld.embeddings_file_name('thenlper/gte-large', 'an animal: {}') == 'gte-large_an-animal_embeddings.npy'


def test_add_embeddings_updates_the_manifest(toy_domain, monkeypatch):
    cld = load_create_lexical_data()
    seen = {}
    def fake_embed(words, embeddings, model=None, template=None, device=None):
        seen['texts'] = (list(words), template)
        return np.eye(len(words), 4, dtype=np.float32)
    monkeypatch.setattr(cld, 'embed_words', fake_embed)
    cld.add_embeddings('toy', 'gte', model='org/new-model', template='an animal: {}', name='gte_template',
                       data_dir=toy_domain)
    assert seen['texts'] == (['cat', 'dog', 'polar bear'], 'an animal: {}')
    entry = read_manifest('toy', toy_domain)['embeddings']['gte_template']
    assert entry['file'] == 'new-model_an-animal_embeddings.npy' and entry['dim'] == 4
    lexicon = load_lexicon('toy', 'gte_template', data_dir=toy_domain)
    assert np.array_equal(lexicon.semantic_matrix, np.eye(3))
    with pytest.raises(SystemExit):
        cld.add_embeddings('toy', 'gte', name='gte_template', data_dir=toy_domain)
