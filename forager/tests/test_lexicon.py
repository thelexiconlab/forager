import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from forager.lexicon import (addition_blocks, cosine_matrix, data_path, describe_lexicon, load_lexicon, pronunciation_method, read_embeddings,
                             read_frequencies, read_manifest, read_phonological, read_vocab, vocab_fingerprint,
                             vocab_fixes, write_manifest, write_phonological)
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

# sha256 (first 16 hex digits) of the float64 arrays that the earlier CSV files gave (2026-10-23
# vocabulary): USE_semantic_matrix.csv, USE_phonological_matrix.csv, USE_frequencies.csv and the
# embeddings (USE_embeddings.csv for use). The compact files must give exactly the same arrays.
SHIPPED_DIGESTS = {
    'animals/use': {'semantic': '83adb61c3442572e', 'phonological': '18d0f2e6bce7c05f', 'frequencies': '98ba47006be4cb8c', 'embeddings': 'f6dbbcbde7b6c66f'},
    'animals/gte': {'semantic': '2efbd6619d9b98d0', 'phonological': '18d0f2e6bce7c05f', 'frequencies': '98ba47006be4cb8c', 'embeddings': 'e5466223cc35ac28'},
    'foods/use': {'semantic': '6f07ea9e872dd2b2', 'phonological': '9e04cd759b9e8af1', 'frequencies': '9773898d339ffcf3', 'embeddings': '69af5d532ebe737b'},
    'foods/gte': {'semantic': 'aa969f7fa1b9c62f', 'phonological': '9e04cd759b9e8af1', 'frequencies': '9773898d339ffcf3', 'embeddings': 'd3e73ee066f308c1'},
    'occupations/use': {'semantic': 'c7e5c775f5b538dd', 'phonological': '59240c2e9b818cb0', 'frequencies': '729f1c2f9bb4d020', 'embeddings': '0ea9d4669c0fa2aa'},
    'occupations/gte': {'semantic': '6a7146d5f1cc13cc', 'phonological': '59240c2e9b818cb0', 'frequencies': '729f1c2f9bb4d020', 'embeddings': '502b284423155eb4'},
}


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()[:16]


@pytest.mark.parametrize('domain', ['animals', 'foods', 'occupations'])
@pytest.mark.parametrize('embeddings', ['use', 'gte'])
def test_lexical_data_reproduce_the_earlier_csv_files(domain, embeddings):
    '''The semantic and phonological matrices, frequencies and embeddings equal those of the earlier CSVs, exactly.'''
    files_version = read_manifest(domain, lexical_dir)['vocab_version']
    lexicon = load_lexicon(domain, embeddings, data_dir=lexical_dir, vocab_version=files_version)
    assert {'semantic': _digest(lexicon.semantic_matrix), 'phonological': _digest(lexicon.phonological_matrix),
            'frequencies': _digest(lexicon.frequencies), 'embeddings': _digest(lexicon.embeddings)} == \
        SHIPPED_DIGESTS[f'{domain}/{embeddings}']


@pytest.mark.parametrize('domain', ['animals', 'foods', 'occupations'])
@pytest.mark.parametrize('embeddings', ['use', 'gte'])
def test_every_version_is_a_subset_of_the_files(domain, embeddings):
    # every pair of a version keeps the value it has in the full files
    manifest = read_manifest(domain, lexical_dir)
    folder = os.path.join(lexical_dir, domain)
    entry = manifest['embeddings'][embeddings]
    labels, frequencies = read_frequencies(os.path.join(folder, manifest['frequencies']))
    vectors = read_embeddings(os.path.join(folder, entry['file']), labels, entry.get('float32_as_decimal', False))
    semantic = cosine_matrix(vectors, entry.get('round'), addition_blocks(domain, labels, lexical_dir))
    for version in [None] + list(manifest.get('vocab_versions', {})):
        lexicon = load_lexicon(domain, embeddings, data_dir=lexical_dir, vocab_version=version)
        rows = [labels.index(w) for w in lexicon.labels]
        phonological = read_phonological(data_path(domain, 'phonological_matrix', lexical_dir, version))
        assert np.array_equal(lexicon.semantic_matrix, semantic[np.ix_(rows, rows)])
        assert np.array_equal(lexicon.phonological_matrix, phonological[np.ix_(rows, rows)])
        assert np.array_equal(lexicon.frequencies, frequencies[rows])


ADDED_2026_12_21 = ['african elephant', 'asian elephant', 'american toad', 'corydoras', 'devon rex', 'eastern newt',
                    'fairy tern', 'green tree frog', 'green tree python', 'lightning bug', 'long tailed salamander',
                    'northern cricket frog', 'painted dog', 'pallass cat', 'pleco', 'quokka', 'red deer',
                    'sand tiger shark', 'sifaka', 'snow goose', 'sphynx', 'sphynx cat', 'stormy petrel',
                    'suckermouth catfish', 'three toed sloth', 'tigerfish', 'hanover hound', 'long tailed lizard',
                    'moonglow boa', 'penis worm', 'man']


def test_animals_version_2026_12_21_adds_words():
    manifest = read_manifest('animals', lexical_dir)
    labels = read_vocab('animals', data_dir=lexical_dir)[0]
    assert labels[-31:] == ADDED_2026_12_21
    assert labels[:-31] == read_vocab('animals', '2026-12-20', lexical_dir)[0]
    for version in ('2026-10-23', '2026-12-20'):
        assert not set(ADDED_2026_12_21) & set(read_vocab('animals', version, lexical_dir)[0])
    assert manifest['vocab_versions']['2026-12-21']['vocab_size'] == len(labels) == 4140
    # the earlier versions keep their vocabularies (fingerprints from forager 3.0's first data)
    assert vocab_fingerprint(read_vocab('animals', '2026-10-23', lexical_dir)[0]) == 'sha256:769b250253229958'
    assert vocab_fingerprint(read_vocab('animals', '2026-12-20', lexical_dir)[0]) == 'sha256:6c3d96fdd75aa429'
    fixes = vocab_fixes('animals', data_dir=lexical_dir)
    assert fixes['daschund'] == 'dachshund' and fixes['kuala'] == 'koala'
    assert 'daschund' not in vocab_fixes('animals', '2026-12-20', lexical_dir)


@pytest.mark.parametrize('domain', ['animals', 'foods', 'occupations'])
def test_version_2026_12_21_has_its_own_phonology(domain):
    manifest = read_manifest(domain, lexical_dir)
    assert manifest['default_vocab_version'] == '2026-12-21'
    assert pronunciation_method(domain, data_dir=lexical_dir) == 'words'
    assert describe_lexicon(domain, data_dir=lexical_dir)['pronunciation_method'] == 'words'
    for version in ('2026-10-23', '2026-12-20'):
        assert pronunciation_method(domain, version, lexical_dir) == 'letters'
        assert data_path(domain, 'phonological_matrix', lexical_dir, version).endswith('phonological_matrix.npz')
        # the info of the earlier versions (run_info.json) stays as it was
        assert 'pronunciation_method' not in describe_lexicon(domain, data_dir=lexical_dir, vocab_version=version)
    # foods and occupations: the words of 2026-12-20, with new pronunciations
    if domain != 'animals':
        assert read_vocab(domain, data_dir=lexical_dir)[0] == read_vocab(domain, '2026-12-20', lexical_dir)[0]


def test_info_describes_the_data():
    manifest = read_manifest('animals', lexical_dir)
    info = describe_lexicon('animals', 'use', data_dir=lexical_dir)
    assert info['embeddings'] == 'use' and 'universal-sentence-encoder' in info['embedding_model']
    assert info['vocab_version'] == manifest['default_vocab_version'] == '2026-12-21'
    assert info['vocab_size'] == 4140
    assert info['vocab_fingerprint'] == manifest['vocab_versions']['2026-12-21']['vocab_fingerprint']
    old = describe_lexicon('animals', 'use', data_dir=lexical_dir, vocab_version='2026-10-23')
    assert old['vocab_size'] == 4139
    assert old['vocab_fingerprint'] == manifest['vocab_versions']['2026-10-23']['vocab_fingerprint']
    assert info['similarity'] == 'cosine, rounded to 3 decimals'


def test_gte_is_the_default_embeddings():
    info = describe_lexicon('animals', data_dir=lexical_dir)
    assert info['embeddings'] == 'gte' and info['embedding_model'] == 'thenlper/gte-large'
    assert info['embedding_template'] is None and info['similarity'] == 'cosine'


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


def add_toy_version(data_dir, removed=('dog',), default=True, fingerprint=None):
    pd.DataFrame({'word': list(removed), 'reason': 'test'}).to_csv(
        os.path.join(data_dir, 'toy', 'removed.csv'), index=False)
    manifest = read_manifest('toy', data_dir)
    manifest['vocab_versions'] = {'v2': {'removed': 'removed.csv', 'vocab_fingerprint': fingerprint}}
    if default:
        manifest['default_vocab_version'] = 'v2'
    write_manifest(manifest, 'toy', data_dir)


def test_vocab_version_removes_words_and_keeps_every_other_pair(toy_domain):
    full = load_lexicon('toy', 'gte', data_dir=toy_domain)
    add_toy_version(toy_domain, fingerprint=vocab_fingerprint(['cat', 'polar bear']))
    lexicon = load_lexicon('toy', 'gte', data_dir=toy_domain)
    assert lexicon.labels == ['cat', 'polar bear']
    assert lexicon.info['vocab_version'] == 'v2' and lexicon.info['vocab_size'] == 2
    assert lexicon.info['vocab_fingerprint'] == vocab_fingerprint(['cat', 'polar bear'])
    keep = np.ix_([0, 2], [0, 2])
    assert np.array_equal(lexicon.semantic_matrix, full.semantic_matrix[keep])
    assert np.array_equal(lexicon.phonological_matrix, full.phonological_matrix[keep])
    assert np.array_equal(lexicon.frequencies, [4.0, 2.5])
    assert np.array_equal(lexicon.embeddings, full.embeddings[[0, 2]])
    # the files' version is still available by name
    old = load_lexicon('toy', 'gte', data_dir=toy_domain, vocab_version='test')
    assert old.labels == full.labels and old.info['vocab_version'] == 'test'
    assert describe_lexicon('toy', 'gte', toy_domain)['vocab_version'] == 'v2'


def test_vocab_version_default_is_the_files_version_without_default(toy_domain):
    add_toy_version(toy_domain, default=False)
    assert read_vocab('toy', data_dir=toy_domain)[3] == 'test'
    assert read_vocab('toy', 'v2', toy_domain)[0] == ['cat', 'polar bear']


def test_vocab_version_errors(toy_domain):
    add_toy_version(toy_domain)
    with pytest.raises(ValueError, match=r"No vocabulary version 'v9' for domain 'toy'. Available: test, v2"):
        load_lexicon('toy', 'gte', data_dir=toy_domain, vocab_version='v9')
    add_toy_version(toy_domain, removed=('dog', 'lion'))
    with pytest.raises(ValueError, match=r"not in the vocabulary of 'toy': \['lion'\]"):
        read_vocab('toy', data_dir=toy_domain)
    add_toy_version(toy_domain, fingerprint=vocab_fingerprint(['cat']))
    with pytest.raises(ValueError, match="does not match its fingerprint"):
        read_vocab('toy', data_dir=toy_domain)


def add_toy_additions(data_dir, words=('lion',), default=True):
    '''Appends words to the toy files as additions 'a1', included by a version 'v3'.'''
    folder = os.path.join(data_dir, 'toy')
    manifest = read_manifest('toy', data_dir)
    labels, frequencies = read_frequencies(os.path.join(folder, 'frequencies.csv'))
    labels = labels + list(words)
    pd.DataFrame({'w': labels, 'f': list(frequencies) + [1.0] * len(words)}).to_csv(
        os.path.join(folder, 'frequencies.csv'), header=False, index=False)
    n = len(labels)
    phon = np.full((n, n), 0.5)
    phon[:3, :3] = pd.read_csv(os.path.join(folder, 'phonological_matrix.csv'), header=None).to_numpy()
    np.fill_diagonal(phon, 1.0)
    pd.DataFrame(phon).to_csv(os.path.join(folder, 'phonological_matrix.csv'), header=False, index=False)
    emb = np.load(os.path.join(folder, 'toy_embeddings.npy'))
    extra = np.random.default_rng(0).random((len(words), 3)).astype(np.float32)
    np.save(os.path.join(folder, 'toy_embeddings.npy'), np.vstack([emb, extra]))
    pd.DataFrame({'word': list(words), 'source': 'test'}).to_csv(os.path.join(folder, 'added.csv'), index=False)
    manifest['vocab_fingerprint'] = manifest['embeddings']['gte']['vocab_fingerprint'] = vocab_fingerprint(labels)
    manifest['vocab_additions'] = {'a1': 'added.csv'}
    manifest['vocab_versions'] = {'v3': {'additions': ['a1'], 'spelling_fixes': {'lyon': 'lion'}}}
    if default:
        manifest['default_vocab_version'] = 'v3'
    write_manifest(manifest, 'toy', data_dir)


def test_vocab_version_adds_words_and_the_earlier_ones_leave_them_out(toy_domain):
    before = load_lexicon('toy', 'gte', data_dir=toy_domain)
    add_toy_additions(toy_domain)
    lexicon = load_lexicon('toy', 'gte', data_dir=toy_domain)
    assert lexicon.labels == ['cat', 'dog', 'polar bear', 'lion'] and lexicon.info['vocab_version'] == 'v3'
    old = load_lexicon('toy', 'gte', data_dir=toy_domain, vocab_version='test')
    assert old.labels == before.labels
    for key in ('semantic_matrix', 'phonological_matrix', 'frequencies', 'embeddings'):
        assert np.array_equal(getattr(old, key), getattr(before, key))
        assert np.array_equal(getattr(lexicon, key)[:3, :3] if getattr(before, key).ndim == 2 else getattr(lexicon, key)[:3],
                              getattr(before, key))
    assert vocab_fixes('toy', data_dir=toy_domain) == {'lyon': 'lion'}
    assert vocab_fixes('toy', 'test', toy_domain) == {}
    assert addition_blocks('toy', lexicon.labels, toy_domain) == [3, 1]


def test_additions_must_be_the_last_rows(toy_domain):
    add_toy_additions(toy_domain)
    pd.DataFrame({'word': ['dog'], 'source': 'test'}).to_csv(os.path.join(toy_domain, 'toy', 'added.csv'), index=False)
    with pytest.raises(ValueError, match='not the last rows'):
        load_lexicon('toy', 'gte', data_dir=toy_domain)
    pd.DataFrame({'word': ['jaguar'], 'source': 'test'}).to_csv(os.path.join(toy_domain, 'toy', 'added.csv'), index=False)
    with pytest.raises(ValueError, match=r"Additions 'a1' of 'toy' are not in frequencies.csv: \['jaguar'\]"):
        read_vocab('toy', data_dir=toy_domain)


def test_cosine_matrix_in_blocks():
    vectors = np.random.default_rng(1).random((50, 8))
    whole = cosine_matrix(vectors)
    blocks = cosine_matrix(vectors, blocks=[40, 7, 3])
    assert np.allclose(blocks, whole, atol=1e-15, rtol=0)
    # the first block is the matrix of its rows alone, so adding rows does not change it
    assert np.array_equal(blocks[:40, :40], cosine_matrix(vectors[:40]))
    assert np.array_equal(cosine_matrix(vectors, blocks=[50]), whole)
    with pytest.raises(ValueError, match='do not cover'):
        cosine_matrix(vectors, blocks=[40])


def test_csv_embeddings_must_follow_the_vocabulary(tmp_path):
    path = str(tmp_path / 'e.csv')
    pd.DataFrame({'dog': [1, 0], 'cat': [0, 1]}).to_csv(path, index=False)
    assert read_embeddings(path).shape == (2, 2)
    with pytest.raises(ValueError, match='vocabulary order'):
        read_embeddings(path, ['cat', 'dog'])


def test_phonological_npz_round_trip(tmp_path):
    phon = np.array([[1, .2, .125], [.2, 1, .3], [.125, .3, 1]])
    path = str(tmp_path / 'p.npz')
    write_phonological(phon, path)
    back = read_phonological(path)
    assert np.array_equal(back, phon) and back.dtype == np.float64
    with pytest.raises(ValueError, match='at most 3 decimals'):
        write_phonological(np.array([[1, .1234], [.1234, 1]]), path)
    with pytest.raises(ValueError, match='symmetric'):
        write_phonological(np.array([[1, .1], [.2, 1]]), path)
    csv = str(tmp_path / 'p.csv')
    pd.DataFrame(phon).to_csv(csv, header=False, index=False)
    assert np.array_equal(read_phonological(csv), phon)


def test_float32_embeddings_read_as_decimals(tmp_path):
    values = np.array([[0.0062779523, -0.00015575877], [0.0718276, 0.1]])   # float32 values as decimal text
    path = str(tmp_path / 'e.npy')
    np.save(path, values.astype(np.float32))
    assert np.array_equal(read_embeddings(path, float32_as_decimal=True), values)
    assert not np.array_equal(read_embeddings(path).astype(np.float64), values)
    np.save(path, values)
    with pytest.raises(ValueError, match='float32'):
        read_embeddings(path, float32_as_decimal=True)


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
