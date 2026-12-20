'''Tests for vocabulary additions (forager.additions), the category check (forager.category),
Lexicon.extend and manage_vocab.py. Embeddings and the NLI model are replaced by fakes.'''
import gzip
import hashlib
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from forager import additions as additions_module
from forager.additions import AdditionsStore, VocabSession, additions_dir, data_home
from forager.category import CategoryChecker, category_terms, known_words, likely_nonword
from forager.cues import phonology_funcs
from forager.lexicon import load_lexicon, read_pronunciations, vocab_fingerprint, write_manifest

repo_root = os.path.join(os.path.dirname(__file__), '../..')
lexical_dir = os.path.join(repo_root, 'data', 'lexical_data')


def fake_embed(words):
    '''Deterministic unit vectors in 3 dimensions, one per word.'''
    out = []
    for w in words:
        seed = int(hashlib.sha256(w.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=3)
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype=np.float32)


def fake_nli(scores):
    return lambda words: [scores.get(w, 0.0) for w in words]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    '''A four-word animals-like domain with pronunciations and category settings, and an empty FORAGER_HOME.'''
    data_dir = tmp_path / 'lexical_data'
    folder = data_dir / 'toy'
    folder.mkdir(parents=True)
    labels = ['cat', 'dog', 'polar bear', 'zebra']
    pd.DataFrame({'w': labels, 'f': [4.0, 4.2, 2.5, 3.0]}).to_csv(folder / 'frequencies.csv', header=False, index=False)
    prons = {w: phonology_funcs.first_pronunciation(w) for w in labels}
    with open(folder / 'pronunciations.json', 'w') as f:
        json.dump(prons, f)
    phon = np.array([phonology_funcs.similarity_row(prons[w], [prons[v] for v in labels]) for w in labels])
    pd.DataFrame(phon).to_csv(folder / 'phonological_matrix.csv', header=False, index=False)
    np.save(folder / 'toy_embeddings.npy', fake_embed(labels))
    with gzip.open(folder / 'category_terms.txt.gz', 'wt') as f:
        f.write('cat\ndog\nquokka\nwitchetty grub\nsea trout\n')
    write_manifest({'domain': 'toy', 'vocab_version': 'test', 'vocab': 'vocab.csv', 'frequencies': 'frequencies.csv',
                    'phonological_matrix': 'phonological_matrix.csv', 'pronunciations': 'pronunciations.json',
                    'vocab_fingerprint': vocab_fingerprint(labels),
                    'embeddings': {'gte': {'file': 'toy_embeddings.npy', 'model': 'toy-model', 'template': None,
                                           'dim': 3, 'round': None, 'vocab_fingerprint': vocab_fingerprint(labels)}},
                    'category': {'label': 'an animal', 'terms': 'category_terms.txt.gz', 'nli_model': 'toy-nli',
                                 'nli_template': 'This is {}.', 'nli_threshold': 0.2}},
                   'toy', str(data_dir))
    monkeypatch.setenv('FORAGER_HOME', str(tmp_path / 'home'))
    category_terms.cache_clear()
    known_words.cache_clear()
    monkeypatch.setattr(additions_module, 'can_embed', lambda entry: (True, None))
    return str(data_dir)


# ---------------------------------------------------------------- storage

def test_data_home_follows_forager_home(tmp_path, monkeypatch):
    monkeypatch.setenv('FORAGER_HOME', str(tmp_path))
    assert data_home() == str(tmp_path)
    path = additions_dir('animals', 'gte', 'sha256:abc')
    assert path == os.path.join(str(tmp_path), 'additions', 'animals', 'gte', 'sha256-abc')


def test_save_and_load_round_trip(toy):
    store = AdditionsStore('toy', 'gte', toy)
    assert store.base_fingerprint.replace(':', '-') in store.path
    empty = store.load()
    assert len(empty) == 0 and empty.phonological.shape == (0, 4)
    built = store.build(['quokka', 'okapi'], empty, 'file.csv', {'quokka': 'list', 'okapi': 'nli'}, fake_embed)
    store.save(built)
    loaded = store.load()
    assert loaded.words == ['quokka', 'okapi']
    assert loaded.table['accepted_by'].tolist() == ['list', 'nli']
    assert loaded.table['source_file'].tolist() == ['file.csv', 'file.csv']
    assert np.array_equal(loaded.embeddings, built.embeddings)
    assert np.array_equal(loaded.phonological, built.phonological)
    assert loaded.phonological.shape == (2, 6)
    assert sorted(os.listdir(store.path)) == ['embeddings.npy', 'meta.json', 'phonological.npy', 'words.csv']
    assert json.load(open(os.path.join(store.path, 'meta.json')))['fingerprint'] == \
        vocab_fingerprint(store.base_labels + ['quokka', 'okapi'])


def test_new_base_vocabulary_starts_empty(toy):
    store = AdditionsStore('toy', 'gte', toy)
    store.save(store.build(['quokka'], store.load(), embed=fake_embed))
    folder = os.path.join(toy, 'toy')
    freq = pd.read_csv(os.path.join(folder, 'frequencies.csv'), header=None)
    freq.loc[len(freq)] = ['emu', 2.0]
    freq.to_csv(os.path.join(folder, 'frequencies.csv'), header=False, index=False)
    manifest = json.load(open(os.path.join(folder, 'lexicon.json')))
    manifest['vocab_fingerprint'] = vocab_fingerprint(freq[0].tolist())
    write_manifest(manifest, 'toy', toy)
    new_store = AdditionsStore('toy', 'gte', toy)
    assert new_store.path != store.path
    assert len(new_store.load()) == 0
    assert os.path.exists(os.path.join(store.path, 'words.csv'))   # the old set is kept


def test_phonological_rows_grow_and_match_a_fresh_build(toy):
    store = AdditionsStore('toy', 'gte', toy)
    step = store.build(['quokka'], store.load(), embed=fake_embed)
    step = store.build(['okapi', 'witchetty grub'], step, embed=fake_embed)
    fresh = store.build(['quokka', 'okapi', 'witchetty grub'], store.load(), embed=fake_embed)
    assert np.array_equal(step.phonological, fresh.phonological)
    removed = store.remove(step, ['okapi'])
    fresh2 = store.build(['quokka', 'witchetty grub'], store.load(), embed=fake_embed)
    assert removed.words == ['quokka', 'witchetty grub']
    assert np.array_equal(removed.phonological, fresh2.phonological)
    assert np.array_equal(removed.embeddings, fresh2.embeddings)


def test_frequency_and_pronunciation_of_added_words(toy):
    store = AdditionsStore('toy', 'gte', toy)
    built = store.build(['quokka', 'qzxqzx'], store.load(), embed=fake_embed)
    assert built.frequencies[0] > 0 and built.frequencies[1] == 0.0001
    assert built.table['pronunciation'][0] == ' '.join(phonology_funcs.first_pronunciation('quokka'))
    assert built.table['pronunciation_found'].all()   # CMUdict spells out any letter string


# ---------------------------------------------------------------- Lexicon.extend

def test_extend_keeps_base_pairs_and_adds_cosine_rows(toy):
    store = AdditionsStore('toy', 'gte', toy)
    added = store.build(['quokka', 'okapi'], store.load(), embed=fake_embed)
    base = load_lexicon('toy', 'gte', toy)
    lexicon = load_lexicon('toy', 'gte', toy, additions=added)
    n = len(base.labels)
    assert lexicon.labels == base.labels + ['quokka', 'okapi']
    assert lexicon.sources == ['base'] * n + ['addition'] * 2
    assert np.array_equal(lexicon.semantic_matrix[:n, :n], base.semantic_matrix)
    assert np.array_equal(lexicon.phonological_matrix[:n, :n], base.phonological_matrix)
    unit = fake_embed(base.labels + ['quokka', 'okapi']).astype(np.float64)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    assert np.allclose(lexicon.semantic_matrix[n:], unit[n:] @ unit.T)
    assert np.array_equal(lexicon.semantic_matrix, lexicon.semantic_matrix.T)
    assert np.array_equal(lexicon.phonological_matrix, lexicon.phonological_matrix.T)
    assert lexicon.info['additions_count'] == 2
    assert lexicon.info['additions_fingerprint'] == vocab_fingerprint(lexicon.labels)
    assert lexicon.info['vocab_fingerprint'] == base.info['vocab_fingerprint']


def test_extend_rejects_words_already_in_the_vocabulary(toy):
    base = load_lexicon('toy', 'gte', toy)
    with pytest.raises(ValueError):
        base.extend(['cat'], [1.0], fake_embed(['cat']), np.ones((1, 5)))


def test_extend_rounds_new_rows_like_the_base(toy):
    base = load_lexicon('toy', 'gte', toy)
    base.decimals = 3
    store = AdditionsStore('toy', 'gte', toy)
    added = store.build(['quokka'], store.load(), embed=fake_embed)
    lexicon = base.extend(added.words, added.frequencies, added.embeddings, added.phonological)
    assert np.array_equal(lexicon.semantic_matrix[-1], np.round(lexicon.semantic_matrix[-1], 3))


@pytest.mark.parametrize('domain', ['animals', 'foods', 'occupations'])
def test_pronunciations_reproduce_the_shipped_phonological_rows(domain):
    '''Rows recomputed from pronunciations.json equal the shipped matrix (to its 3 decimals).'''
    path = os.path.join(lexical_dir, domain, 'USE_phonological_matrix.csv')
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        pytest.skip("shipped matrix not available (git lfs pull)")
    prons = read_pronunciations(domain, lexical_dir)
    labels = list(prons)
    ordered = [prons[w] for w in labels]
    rows = np.random.default_rng(0).choice(200, size=3, replace=False)   # early rows: quick to read
    shipped = np.loadtxt(path, delimiter=',', skiprows=0, max_rows=int(rows.max()) + 1)
    for r in rows:
        assert np.array_equal(phonology_funcs.similarity_row(ordered[r], ordered)[np.arange(len(labels)) != r],
                              shipped[r][np.arange(len(labels)) != r])
        assert phonology_funcs.first_pronunciation(labels[r]) == prons[labels[r]]


# ---------------------------------------------------------------- category check

def test_category_check_uses_lists_then_nli(toy):
    checker = CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9, 'candle': 0.01, 'snarfle': 0.8}))
    result = checker.check(['quokka', 'okapi', 'candle', 'snarfle', 'witchetty grubs'])
    assert result['quokka'] == (True, 'list', None)
    assert result['witchetty grubs'] == (True, 'list', None)   # plural of a listed name
    assert result['okapi'] == (True, 'nli', 0.9)
    assert result['candle'][0] is False
    assert result['snarfle'][0] is False                        # accepted by NLI but a likely nonword


def test_category_check_without_nli(toy):
    checker = CategoryChecker('toy', toy, use_nli=False)
    assert not checker.uses_nli
    assert checker.check(['quokka', 'okapi']) == {'quokka': (True, 'list', None), 'okapi': (None, None, None)}


def test_likely_nonword():
    assert likely_nonword('snarfle', 'animals', lexical_dir)
    assert likely_nonword('blorft', 'animals', lexical_dir)
    assert not likely_nonword('teiid', 'animals', lexical_dir)            # in the iNaturalist names
    assert not likely_nonword('hipporex', 'animals', lexical_dir)         # splits into hippo + rex
    assert not likely_nonword('witchetty grub', 'animals', lexical_dir)   # several words


def test_known_words_include_english_words_and_category_terms():
    known = known_words('animals', lexical_dir)
    assert 'fennel' in known and 'quokka' in known and 'canadiangoose' in known
    assert known['paediatrician'] & known['pediatrician']   # spelling variants share a synonym group


# ---------------------------------------------------------------- one run

def test_session_review_adds_members_and_labels_the_rest(toy):
    checker = CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9}))
    session = VocabSession('toy', 'gte', 'expand', toy, source_file='data.csv', checker=checker, embed=fake_embed)
    result = session.review(['quokka', 'okapi', 'qzxqzx', 'candle'])
    assert result.added == ['quokka', 'okapi']
    assert result.reasons == {'qzxqzx': 'not_recognised', 'candle': 'not_recognised'}   # toy has no English word list
    assert result.vocab[0][-2:] == ['quokka', 'okapi']
    assert AdditionsStore('toy', 'gte', toy).load().words == ['quokka', 'okapi']
    info = session.describe()
    assert info['vocab_mode'] == 'expand' and info['additions_count'] == 2
    assert info['added_this_run'] == ['quokka', 'okapi']
    assert info['not_added_this_run'] == {'qzxqzx': 'not_recognised', 'candle': 'not_recognised'}
    assert info['category_check']['label'] == 'an animal'


def test_base_mode_ignores_saved_additions_and_adds_nothing(toy):
    store = AdditionsStore('toy', 'gte', toy)
    store.save(store.build(['quokka'], store.load(), embed=fake_embed))
    checker = CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9}))
    session = VocabSession('toy', 'gte', 'base', toy, checker=checker, embed=fake_embed)
    assert session.vocab()[0] == ['cat', 'dog', 'polar bear', 'zebra']
    result = session.review(['okapi'])
    assert result.added == [] and result.reasons == {'okapi': 'new_word'}
    assert store.load().words == ['quokka']
    assert session.describe()['additions_count'] == 0


def test_expand_falls_back_to_base_without_the_embedding_library(toy, monkeypatch):
    monkeypatch.setattr(additions_module, 'can_embed', lambda entry: (False, "needs sentence_transformers"))
    session = VocabSession('toy', 'gte', 'expand', toy, embed=fake_embed)
    assert session.mode == 'base'
    assert session.notes == ["Running on the base vocabulary: needs sentence_transformers."]


def test_two_runs_at_once_keep_each_others_words(toy):
    # both sessions load the (empty) additions before either adds a word
    first = VocabSession('toy', 'gte', 'expand', toy, checker=CategoryChecker('toy', toy, nli=fake_nli({})), embed=fake_embed)
    second = VocabSession('toy', 'gte', 'expand', toy, checker=CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9})),
                          embed=fake_embed)
    assert first.review(['quokka']).added == ['quokka']
    result = second.review(['okapi', 'quokka'])
    assert sorted(result.added) == ['okapi', 'quokka']
    assert AdditionsStore('toy', 'gte', toy).load().words == ['quokka', 'okapi']
    assert result.vocab[0][-2:] == ['quokka', 'okapi']
    assert second.additions.words == ['quokka', 'okapi']


def test_lock_makes_a_second_user_wait(toy, capsys):
    store = AdditionsStore('toy', 'gte', toy)
    with store.locked():
        with pytest.raises(TimeoutError):
            with store.locked(timeout=0.3):
                pass
    assert 'Waiting for another forager process' in capsys.readouterr().out
    with store.locked(timeout=0.3):   # free again
        store.clear()                 # the lock file sits next to the folder, so clearing keeps it
    assert os.path.exists(store.path + '.lock')


def test_prepareData_with_a_session_marks_added_rows(toy, tmp_path, monkeypatch):
    from forager.utils import prepareData
    data = tmp_path / 'fluency.csv'
    pd.DataFrame({'SID': [1] * 5, 'entry': ['cat', 'Quokka', 'okapi', 'candle', 'dog']}).to_csv(data, index=False)
    checker = CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9}))
    session = VocabSession('toy', 'gte', 'expand', toy, checker=checker, embed=fake_embed)
    monkeypatch.setattr('forager.utils.data_path', lambda domain, role: os.path.join(toy, 'toy', 'frequencies.csv'))
    monkeypatch.setattr('builtins.input', lambda *a: 'e')
    lists, report, clean = prepareData(str(data), 'toy', vocab=session.vocab(), known_words=known_words('toy', toy),
                                       review=session.review)
    assert report['evaluation'].tolist() == ['FOUND', 'ADDED', 'ADDED', 'EXCLUDE', 'FOUND']
    assert report['reason'].tolist()[1:4] == ['added', 'added', 'not_recognised']
    assert lists[0][1] == ['cat', 'quokka', 'okapi', 'dog']


# ---------------------------------------------------------------- manage_vocab.py

def load_manage_vocab():
    spec = importlib.util.spec_from_file_location('manage_vocab', os.path.join(repo_root, 'manage_vocab.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manage_vocab_add_list_remove_clear(toy, monkeypatch, capsys, tmp_path):
    manage = load_manage_vocab()
    monkeypatch.setattr('forager.embeddings.embed_words', lambda words, *a, **k: fake_embed(words))
    monkeypatch.setattr(manage, 'CategoryChecker', lambda d, dd: CategoryChecker(d, dd, nli=fake_nli({})))
    args = ['--domain', 'toy', '--data_dir', toy]
    manage.main(['add', 'quokka', 'Dog', 'okapi'] + args)
    out = capsys.readouterr().out
    assert "Added 1 word(s)" in out and "already in the vocabulary as 'dog'" in out and "'okapi' (not recognised" in out
    manage.main(['add', '--force', 'okapi'] + args)
    store = AdditionsStore('toy', 'gte', toy)
    assert store.load().words == ['quokka', 'okapi']
    assert store.load().table['accepted_by'].tolist() == ['list', 'manual']
    manage.main(['list'] + args)
    assert 'quokka' in capsys.readouterr().out
    manage.main(['export', str(tmp_path / 'out.csv')] + args)
    assert pd.read_csv(tmp_path / 'out.csv')['word'].tolist() == ['quokka', 'okapi']
    manage.main(['remove', 'quokka'] + args)
    assert store.load().words == ['okapi']
    manage.main(['clear'] + args)
    assert len(store.load()) == 0
