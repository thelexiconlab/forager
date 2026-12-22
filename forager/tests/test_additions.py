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
from forager.lexicon import (data_path, load_lexicon, pronunciation_method, read_phonological, read_pronunciations, vocab_fingerprint,
                             write_manifest)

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
    assert additions_dir('animals', 'gte', 'sha256:abc', method='words') == path + '-words'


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


def add_toy_version(data_dir, removed=('dog',)):
    pd.DataFrame({'word': list(removed), 'reason': 'test'}).to_csv(os.path.join(data_dir, 'toy', 'removed.csv'), index=False)
    manifest = json.load(open(os.path.join(data_dir, 'toy', 'lexicon.json')))
    manifest['vocab_versions'] = {'v2': {'removed': 'removed.csv'}}
    manifest['default_vocab_version'] = 'v2'
    write_manifest(manifest, 'toy', data_dir)


def test_additions_use_the_pronunciations_of_their_version(toy):
    '''A version with the same words but another pronunciation method has its own additions, pronounced its way.'''
    old = AdditionsStore('toy', 'gte', toy)
    folder = os.path.join(toy, 'toy')
    prons = {w: phonology_funcs.word_pronunciation(w) for w in old.base_labels}
    with open(os.path.join(folder, 'prons_v2.json'), 'w') as f:
        json.dump(prons, f)
    phon = np.array([phonology_funcs.similarity_row(p, list(prons.values())) for p in prons.values()])
    pd.DataFrame(phon).to_csv(os.path.join(folder, 'phon_v2.csv'), header=False, index=False)
    manifest = json.load(open(os.path.join(folder, 'lexicon.json')))
    manifest['vocab_versions'] = {'v2': {'pronunciations': 'prons_v2.json', 'phonological_matrix': 'phon_v2.csv',
                                         'pronunciation_method': 'words'}}
    write_manifest(manifest, 'toy', toy)
    new = AdditionsStore('toy', 'gte', toy, vocab_version='v2')
    assert new.base_fingerprint == old.base_fingerprint and new.path != old.path
    assert new.meta()['pronunciation_method'] == 'words' and old.meta()['pronunciation_method'] == 'letters'
    for store, method in ((old, 'letters'), (new, 'words')):
        built = store.build(['guinea pig'], store.load(), embed=fake_embed)
        pron = phonology_funcs.pronounce('guinea pig', method)
        assert built.table['pronunciation'][0] == ' '.join(pron)
        base = read_pronunciations('toy', toy, store.vocab_version)
        assert np.array_equal(built.phonological[0, :4], phonology_funcs.similarity_row(pron, list(base.values())))
    assert np.array_equal(load_lexicon('toy', 'gte', toy, vocab_version='v2').phonological_matrix, phon)
    assert np.array_equal(load_lexicon('toy', 'gte', toy).phonological_matrix,
                          read_phonological(os.path.join(folder, 'phonological_matrix.csv')))


def test_adding_words_needs_g2p_en_only_for_the_words_method(toy, monkeypatch):
    monkeypatch.setattr(additions_module.importlib.util, 'find_spec', lambda name: None)
    store = AdditionsStore('toy', 'gte', toy)
    assert store.can_add() == (True, None)
    store.pronunciation_method = 'words'
    ok, reason = store.can_add()
    assert not ok and 'g2p_en' in reason


def test_each_vocabulary_version_has_its_own_additions(toy):
    old = AdditionsStore('toy', 'gte', toy)
    old.save(old.build(['quokka'], old.load(), embed=fake_embed))
    add_toy_version(toy)
    store = AdditionsStore('toy', 'gte', toy)
    assert store.vocab_version == 'v2' and store.base_labels == ['cat', 'polar bear', 'zebra']
    assert store.path != old.path and len(store.load()) == 0
    assert store.meta()['base_vocab_version'] == 'v2'
    built = store.build(['quokka'], store.load(), embed=fake_embed)
    assert built.phonological.shape == (1, 4)
    # phonological rows against the version's words match the base matrix of the full files
    full = load_lexicon('toy', 'gte', toy, vocab_version='test', additions=old.load())
    assert np.allclose(built.phonological[0, :3], full.phonological_matrix[4, [0, 2, 3]])
    # load_lexicon with the version and its additions lines up words and rows
    store.save(built)
    lexicon = load_lexicon('toy', 'gte', toy, additions=store.load())
    assert lexicon.labels == ['cat', 'polar bear', 'zebra', 'quokka']
    assert AdditionsStore('toy', 'gte', toy, vocab_version='test').path == old.path


def test_session_uses_the_version_vocabulary(toy):
    add_toy_version(toy)
    session = VocabSession('toy', 'gte', 'base', toy, checker=CategoryChecker('toy', toy, nli=fake_nli({})))
    words, freqs = session.vocab()
    assert words == ['cat', 'polar bear', 'zebra'] and np.array_equal(freqs, [4.0, 2.5, 3.0])
    assert session.sources() == ['base'] * 3
    old = VocabSession('toy', 'gte', 'base', toy, checker=CategoryChecker('toy', toy, nli=fake_nli({})),
                       vocab_version='test')
    assert old.vocab()[0] == ['cat', 'dog', 'polar bear', 'zebra']


def test_session_never_adds_back_a_removed_word(toy):
    add_toy_version(toy)
    checker = CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9}))
    session = VocabSession('toy', 'gte', 'expand', toy, checker=checker, embed=fake_embed)
    result = session.review(['dog', 'okapi'])     # dog is in the category lists, but v2 removed it
    assert result.added == ['okapi']
    assert result.reasons == {'dog': 'intrusion'}
    assert 'dog' not in session.additions.words


def test_removed_words_and_fixes_of_the_shipped_versions():
    from forager.lexicon import removed_words, vocab_fixes
    data_dir = os.path.join(repo_root, 'data', 'lexical_data')
    fixes = vocab_fixes('animals', data_dir=data_dir)
    assert fixes['kuala'] == 'koala' and fixes['dear'] == 'deer'
    assert vocab_fixes('animals', '2026-10-23', data_dir) == {}
    assert len(removed_words('animals', '2026-10-23', data_dir)) == 0
    for domain in ('animals', 'foods', 'occupations'):
        removed = removed_words(domain, data_dir=data_dir)
        labels = load_lexicon(domain, 'gte', data_dir).labels
        assert not set(removed['word']) & set(labels)
        assert all(r in labels for r in removed['replacement'] if r)
        assert (removed['reason'] != '').all()


def test_prepareData_matches_against_the_vocabulary_version(tmp_path, monkeypatch):
    '''Shipped animals data: 2026-12-20 removes kuala (a misspelling of koala) and bushbaby (bush baby).'''
    from forager.utils import prepareData
    monkeypatch.chdir(repo_root)
    data = tmp_path / 'fluency.csv'
    pd.DataFrame({'SID': [1] * 3, 'entry': ['kuala', 'bushbaby', 'dog']}).to_csv(data, index=False)
    monkeypatch.setattr('builtins.input', lambda *a: 'e')
    lists, report, _ = prepareData(str(data), 'animals', oov_choice='e')
    assert lists[0][1] == ['koala', 'bush baby', 'dog']
    assert report['match'].tolist()[:2] == ['fixed', 'spacing']
    lists, report, _ = prepareData(str(data), 'animals', oov_choice='e', vocab_version='2026-10-23')
    assert lists[0][1] == ['kuala', 'bushbaby', 'dog']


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
@pytest.mark.parametrize('version', ['2026-12-20', '2026-12-21'])
def test_pronunciations_reproduce_the_shipped_phonological_rows(domain, version):
    '''Rows recomputed from the version's pronunciations equal its shipped matrix (to its 3 decimals).'''
    path = data_path(domain, 'phonological_matrix', lexical_dir, version)
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        pytest.skip("shipped matrix not available (git lfs pull)")
    prons = read_pronunciations(domain, lexical_dir, version)
    method = pronunciation_method(domain, version, lexical_dir)
    labels = list(prons)
    ordered = [prons[w] for w in labels]
    rows = np.random.default_rng(0).choice(len(labels), size=3, replace=False)
    shipped = read_phonological(path)
    for r in rows:
        assert np.array_equal(phonology_funcs.similarity_row(ordered[r], ordered)[np.arange(len(labels)) != r],
                              shipped[r][np.arange(len(labels)) != r])
        if method == 'letters' or importlib.util.find_spec('g2p_en'):
            assert phonology_funcs.pronounce(labels[r], method) == prons[labels[r]]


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
    monkeypatch.setattr('builtins.input', lambda *a: 'e')
    lists, report, clean = prepareData(str(data), 'toy', vocab=session.vocab(), known_words=known_words('toy', toy),
                                       review=session.review, data_dir=toy)
    assert report['evaluation'].tolist() == ['FOUND', 'ADDED', 'ADDED', 'EXCLUDE', 'FOUND']
    assert report['reason'].tolist()[1:4] == ['added', 'added', 'not_recognised']
    assert lists[0][1] == ['cat', 'quokka', 'okapi', 'dog']


def test_version_fixes_still_apply_after_words_are_added(toy, tmp_path, monkeypatch):
    '''The matcher rebuilt after the review keeps the vocabulary version's fixes.'''
    from forager.utils import prepareData
    pd.DataFrame({'word': ['dog'], 'reason': ['test'], 'replacement': ['zebra']}).to_csv(
        os.path.join(toy, 'toy', 'removed.csv'), index=False)
    manifest = json.load(open(os.path.join(toy, 'toy', 'lexicon.json')))
    manifest['vocab_versions'] = {'v2': {'removed': 'removed.csv'}}
    manifest['default_vocab_version'] = 'v2'
    write_manifest(manifest, 'toy', toy)
    data = tmp_path / 'fluency.csv'
    pd.DataFrame({'SID': [1] * 3, 'entry': ['cat', 'okapi', 'dog']}).to_csv(data, index=False)
    session = VocabSession('toy', 'gte', 'expand', toy, checker=CategoryChecker('toy', toy, nli=fake_nli({'okapi': 0.9})),
                           embed=fake_embed)
    lists, report, _ = prepareData(str(data), 'toy', oov_choice='e', vocab=session.vocab(), review=session.review,
                                   vocab_version=session.store.vocab_version, data_dir=toy)
    assert report['evaluation'].tolist() == ['FOUND', 'ADDED', 'REPLACE']
    assert lists[0][1] == ['cat', 'okapi', 'zebra']


def test_colab_uses_the_known_word_rule_and_the_base_vocabulary(tmp_path, monkeypatch):
    '''run_colab.py: no typo correction of real words (unless known_word_rule=False), version fixes, no additions.'''
    monkeypatch.chdir(repo_root)
    spec = importlib.util.spec_from_file_location('run_colab', os.path.join(repo_root, 'run_colab.py'))
    run_colab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_colab)
    data = tmp_path / 'fluency.csv'
    pd.DataFrame({'SID': [1] * 4, 'entry': ['dog', 'dinghy', 'kuala', 'quokka']}).to_csv(data, index=False)
    monkeypatch.setattr('builtins.input', lambda *a: 'e')
    lists, report, _ = run_colab.retrieve_data(str(data), None)
    assert lists[0][1] == ['dog', 'koala', 'quokka']     # quokka: added to the base vocabulary in 2026-12-21
    assert report['match'].fillna('').tolist() == ['exact', '', 'fixed', 'exact']
    lists, _, _ = run_colab.retrieve_data(str(data), None, known_word_rule=False)
    assert lists[0][1] == ['dog', 'dingo', 'koala', 'quokka']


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
