import builtins
import json
import numpy as np
import pandas as pd
import pytest
from forager.utils import *
from forager.cues import create_history_variables

# A small vocabulary with a multi-word entry, a hyphen-free compound and log frequencies.
VOCAB = ['cat', 'dog', 'zebra', 'polar bear', 'dikdik', 'mouse', 'mice', 'hen', 'goat', 'tapir', 'snapper']
FREQS = [4.0, 4.2, 3.0, 3.5, 0.0001, 3.8, 3.1, 3.3, 3.4, 1.9, 2.1]


def make_df(rows, timepoint=False):
    columns = ['SID', 'timepoint', 'entry'] if timepoint else ['SID', 'entry']
    return pd.DataFrame(rows, columns=columns)


def clean(rows, choice='exclude', timepoint=False, **kwargs):
    return clean_fluency_data(make_df(rows, timepoint), VocabMatcher(VOCAB, FREQS), choice, **kwargs)


# ---------------------------------------------------------------- normalising and matching

def test_normalize_entry():
    assert normalize_entry("  Polar_Bear!! ") == 'polar bear'
    assert normalize_entry("CAT") == 'cat'
    assert normalize_entry("dik\u2013dik") == 'dik-dik'
    assert normalize_entry("m&m\u2019s") == "m&m's"
    assert normalize_entry("Jalape\u00f1o") == 'jalapeno'
    assert normalize_entry("'cat'") == 'cat'
    assert normalize_entry(np.nan) == ''
    assert normalize_entry("   ") == ''


def test_matcher_steps():
    m = VocabMatcher(VOCAB, FREQS)
    assert m.match('cat') == ('cat', 'exact')
    assert m.match('polarbear') == ('polar bear', 'spacing')
    assert m.match('polar-bear') == ('polar bear', 'spacing')
    assert m.match('dik-dik') == ('dikdik', 'spacing')
    assert m.match('dik dik') == ('dikdik', 'spacing')
    assert m.match('cats') == ('cat', 'plural')
    assert m.match('polar bears') == ('polar bear', 'plural')
    assert m.match('mice') == ('mice', 'exact')   # irregular plurals in the vocab stay as they are
    assert m.match('zebrra') == ('zebra', 'typo')
    assert m.match('qwxzy') == (None, None)


def test_matcher_fixes_replace_removed_errors():
    m = VocabMatcher(VOCAB, FREQS, fixes={'dear': 'goat', 'kat': 'cat', 'yeti': 'bigfoot'})
    assert m.match('dear') == ('goat', 'fixed')        # a common English word, so no typo match without the fix
    assert m.match('kat') == ('cat', 'fixed')
    assert m.match('yeti') == (None, None)             # replacement not in the vocabulary: ignored
    assert m.match('cat') == ('cat', 'exact')
    assert VocabMatcher(VOCAB, FREQS).match('dear') == (None, None)
    df = make_df([(1, 'dear'), (1, 'cat')])
    _, report, counts = clean_fluency_data(df, m, 'exclude')
    assert report['match'].tolist() == ['fixed', 'exact'] and report['evaluation'].tolist() == ['REPLACE', 'FOUND']
    assert '1 known misspelling(s) or incomplete name(s)' in ' '.join(cleaning_summary(counts, 'exclude'))


def test_matcher_does_not_turn_common_english_words_into_vocab_words():
    m = VocabMatcher(VOCAB, FREQS)
    assert m.match('then') == (None, None)   # edit distance 1 from "hen"
    assert m.match('coat') == (None, None)   # edit distance 1 from "goat" and "cat"
    assert VocabMatcher(VOCAB, FREQS, english_guard=False).match('then') == ('hen', 'typo')


KNOWN_VOCAB = ['penne', 'chives', 'pediatrician', 'plover', 'baked beans', 'canadian horse']
# known words with synonym-group ids: "paediatrician" and "pediatrician" are variants of each other
KNOWN = {'fennel': frozenset({1}), 'chive': frozenset({2}), 'chives': frozenset({2}), 'paediatrician': frozenset({3}),
         'pediatrician': frozenset({3}), 'broadbeans': frozenset({4}), 'canadiangoose': frozenset()}


def test_known_words_are_not_typo_corrected():
    plain = VocabMatcher(KNOWN_VOCAB)
    known = VocabMatcher(KNOWN_VOCAB, known_words=KNOWN)
    for entry, wrong in [('fennel', 'penne'), ('broad beans', 'baked beans'), ('canadian goose', 'canadian horse')]:
        assert plain.match(entry) == (wrong, 'typo')
        assert known.match(entry) == (None, None)
    assert known.match('fennels') == (None, None)            # known through its singular
    assert known.match('slover') == ('plover', 'typo')        # not a known word: still a typo


def test_known_words_keep_spelling_variants_and_plurals():
    known = VocabMatcher(KNOWN_VOCAB, known_words=KNOWN)
    assert known.match('paediatrician') == ('pediatrician', 'variant')
    assert known.match('chive') == ('chives', 'variant')
    df = make_df([[1, 'paediatrician'], [1, 'fennel'], [1, 'penne']])
    _, report, counts = clean_fluency_data(df, known)
    assert report['match'].tolist() == ['variant', '', 'exact']
    assert report['reason'].tolist() == ['', 'oov', '']
    assert counts['replaced_by']['variant'] == 1
    assert '1 spelling variant(s)' in ' '.join(cleaning_summary(counts, 'exclude'))


def test_matcher_edit_budget_depends_on_length():
    m = VocabMatcher(VOCAB, FREQS)
    assert m.match('dg') == (None, None)          # 2 characters: no typo matching
    assert m.match('dgo') == ('dog', 'typo')      # transposition counts as one edit
    assert m.match('zbrraa') == (None, None)      # 3 edits away from "zebra", above the budget of 2


def test_equally_close_words_leave_the_entry_unmatched():
    m = VocabMatcher(VOCAB, FREQS)
    # "tapper" is 2 edits from both "tapir" and "snapper": no guess
    assert m.match('tapper') == (None, 'ambiguous')
    assert m.candidates('tapper') == ['snapper', 'tapir']   # most similar spelling first
    assert m.candidates('zebrra') == []
    assert VocabMatcher(['bat', 'rat'], [1.0, 3.0]).match('xat') == (None, 'ambiguous')


def test_ambiguous_entries_get_the_oov_choice_and_list_candidates():
    rows = [(1, 'cat'), (1, 'tapper'), (1, 'dog')]
    clean_df, report, counts = clean(rows, 'exclude')
    assert clean_df['entry'].tolist() == ['cat', 'dog']
    assert report['reason'].tolist() == ['', 'ambiguous', '']
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE', 'FOUND']
    assert report['candidates'].tolist() == ['', 'snapper; tapir', '']
    assert counts['oov'] == 1 and counts['ambiguous'] == 1
    assert 'equally close to more than one vocabulary word' in ' '.join(cleaning_summary(counts, 'exclude'))
    assert clean(rows, 'random')[0]['entry'].tolist() == ['cat', 'UNK', 'dog']
    assert clean(rows, 'truncate')[0]['entry'].tolist() == ['cat']
    # a correction settles it
    assert clean(rows, corrections={'tapper': 'tapir'})[0]['entry'].tolist() == ['cat', 'tapir', 'dog']


def test_vocab_key_collision_keeps_more_frequent_spelling():
    m = VocabMatcher(['bush baby', 'bushbaby'], [2.0, 0.5])
    assert m.match('bush-baby') == ('bush baby', 'spacing')


# ---------------------------------------------------------------- clean_fluency_data

def test_multiword_capitals_spaces_and_punctuation():
    clean_df, report, counts = clean([(1, 'cat'), (1, ' Polar Bear '), (1, 'polarbear'), (1, 'DOG!!'), (1, 'Zebrra ')])
    assert clean_df['entry'].tolist() == ['cat', 'polar bear', 'polar bear', 'dog', 'zebra']
    assert report['evaluation'].tolist() == ['FOUND', 'FOUND', 'REPLACE', 'FOUND', 'REPLACE']
    assert report['match'].tolist() == ['exact', 'exact', 'spacing', 'exact', 'typo']
    assert report['entry'].tolist()[1] == ' Polar Bear '   # the report keeps the original entry
    assert report['cleaned'].tolist()[1] == 'polar bear'
    assert counts['replaced_by'] == {'fixed': 0, 'spacing': 1, 'plural': 0, 'typo': 1, 'variant': 0, 'user': 0}


def test_empty_rows_and_one_letter_entries_are_marked_on_the_right_rows():
    df = make_df([(1, 'cat'), (1, None), (1, '   '), (1, 'x'), (1, 'dog'), (np.nan, 'zebra')])
    df.index = [10, 11, 12, 13, 14, 15]   # labels that differ from positions
    clean_df, report, counts = clean_fluency_data(df, VocabMatcher(VOCAB, FREQS), 'exclude')
    assert report.index.tolist() == [10, 11, 12, 13, 14, 15]
    assert report.loc[10, 'evaluation'] == 'FOUND'
    assert report.loc[11, 'reason'] == 'empty' and report.loc[11, 'evaluation'] == 'EXCLUDE'
    assert report.loc[12, 'reason'] == 'empty'
    assert report.loc[13, 'reason'] == 'short' and report.loc[13, 'evaluation'] == 'EXCLUDE'
    assert report.loc[14, 'evaluation'] == 'FOUND'
    assert report.loc[15, 'reason'] == 'empty'
    assert clean_df['entry'].tolist() == ['cat', 'dog']
    assert counts['empty'] == 3 and counts['short'] == 1


def test_no_helper_columns_leak_into_clean_data():
    df = pd.DataFrame({'SID': [1, 1], 'entry': ['cat', 'dog'], 'time': [1.0, 2.0]})
    clean_df, report, counts = clean_fluency_data(df, VocabMatcher(VOCAB, FREQS), 'exclude')
    assert clean_df.columns.tolist() == ['SID', 'entry', 'time']
    assert clean_df.index.tolist() == [0, 1]


def test_repeats_in_a_file_where_every_word_is_found():
    rows = [(1, 'cat'), (1, 'cat'), (1, 'dog'), (1, 'cat')]
    kept_df, kept_report, kept_counts = clean(rows)
    assert kept_df['entry'].tolist() == ['cat', 'cat', 'dog', 'cat']       # off by default
    assert kept_report['reason'].tolist() == ['', 'repeat', '', '']         # but reported
    assert kept_report['repeat'].tolist() == [False, True, False, False]
    assert kept_counts['repeats'] == 1 and kept_counts['repeats_removed'] == 0

    removed_df, removed_report, removed_counts = clean(rows, remove_repeats=True)
    assert removed_df['entry'].tolist() == ['cat', 'dog', 'cat']
    assert removed_report['evaluation'].tolist() == ['FOUND', 'EXCLUDE', 'FOUND', 'FOUND']
    assert removed_report['repeat'].tolist() == [False, True, False, False]   # still in the report
    assert len(removed_report) == len(rows)
    assert removed_counts['repeats_removed'] == 1


def test_repeats_are_found_on_matched_words():
    clean_df, report, counts = clean([(1, 'zebra'), (1, 'Zebrra')], remove_repeats=True)
    assert clean_df['entry'].tolist() == ['zebra']
    assert report['reason'].tolist() == ['', 'repeat']


def test_two_different_unknown_words_in_a_row_stay_separate_with_random():
    rows = [(1, 'cat'), (1, 'qwxzy'), (1, 'blorpf'), (1, 'dog')]
    for remove in (False, True):
        clean_df, report, counts = clean(rows, 'random', remove_repeats=remove)
        assert clean_df['entry'].tolist() == ['cat', 'UNK', 'UNK', 'dog']
        assert report['evaluation'].tolist() == ['FOUND', 'UNK', 'UNK', 'FOUND']
        assert counts['unk'] == 2 and counts['oov_words'] == 2


def test_same_unknown_word_twice_is_a_repeat():
    clean_df, report, counts = clean([(1, 'qwxzy'), (1, 'qwxzy!')], 'random', remove_repeats=True)
    assert clean_df['entry'].tolist() == ['UNK']


def test_repeats_across_a_timepoint_boundary_are_not_removed():
    rows = [(1, 1, 'cat'), (1, 1, 'dog'), (1, 2, 'dog'), (1, 2, 'zebra'), (2, 1, 'zebra')]
    clean_df, report, counts = clean(rows, timepoint=True, remove_repeats=True)
    assert clean_df['entry'].tolist() == ['cat', 'dog', 'dog', 'zebra', 'zebra']
    assert counts['repeats'] == 0


def test_repeats_across_participants_are_not_removed():
    clean_df, report, counts = clean([(1, 'cat'), (2, 'cat')], remove_repeats=True)
    assert clean_df['entry'].tolist() == ['cat', 'cat']


ROWS_WITH_OOV = [(1, 'cat'), (1, 'qwxzy'), (1, 'dog'), (2, 'zebra'), (2, 'mouse')]

def test_oov_exclude():
    clean_df, report, counts = clean(ROWS_WITH_OOV, 'e')
    assert clean_df['entry'].tolist() == ['cat', 'dog', 'zebra', 'mouse']
    assert report['evaluation'].tolist() == ['FOUND', 'EXCLUDE', 'FOUND', 'FOUND', 'FOUND']
    assert report['reason'].tolist() == ['', 'oov', '', '', '']
    assert counts['excluded'] == 1


def test_oov_truncate():
    clean_df, report, counts = clean(ROWS_WITH_OOV, 'truncate')
    assert clean_df['entry'].tolist() == ['cat', 'zebra', 'mouse']
    assert report['evaluation'].tolist() == ['FOUND', 'TRUNCATE', 'TRUNCATE', 'FOUND', 'FOUND']
    assert report['reason'].tolist() == ['', 'oov', 'after_oov', '', '']
    assert counts['truncated_lists'] == 1 and counts['truncated_rows'] == 1


def test_oov_random():
    clean_df, report, counts = clean(ROWS_WITH_OOV, 'r')
    assert clean_df['entry'].tolist() == ['cat', 'UNK', 'dog', 'zebra', 'mouse']
    assert report['replacement'].tolist()[1] == 'UNK'


def test_invalid_oov_choice():
    with pytest.raises(ValueError):
        clean(ROWS_WITH_OOV, 'skip')


def test_corrections_are_applied_before_matching():
    clean_df, report, counts = clean([(1, 'doogang'), (1, 'Kitty')], corrections={'kitty': 'cat', 'doogang': 'zebra'})
    assert clean_df['entry'].tolist() == ['zebra', 'cat']
    assert report['match'].tolist() == ['user', 'user']


def test_cleaning_summary_mentions_removed_items():
    _, _, counts = clean([(1, 'cat'), (1, 'x'), (1, 'cat'), (1, 'qwxzy')], 'exclude', remove_repeats=True)
    text = ' '.join(cleaning_summary(counts, 'exclude'))
    assert '1 entry(ies) of one character or fewer' in text
    assert '1 consecutive repeat(s)' in text
    assert 'exclude' in text


# ---------------------------------------------------------------- prepareData (file in, input() mocked)

@pytest.fixture
def domain_dir(tmp_path, monkeypatch):
    folder = tmp_path / 'data' / 'lexical_data' / 'test'
    folder.mkdir(parents=True)
    pd.DataFrame({'word': VOCAB, 'logct': FREQS}).to_csv(folder / 'frequencies.csv', header=False, index=False)
    # prepareData finds the frequencies file through the manifest
    (folder / 'lexicon.json').write_text(json.dumps({'frequencies': 'frequencies.csv'}))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write(path, text):
    path.write_text(text)
    return str(path)


def mock_input(monkeypatch, answers):
    answers = list(answers)
    asked = []
    def fake_input(prompt=''):
        asked.append(prompt)
        return answers.pop(0)
    monkeypatch.setattr(builtins, 'input', fake_input)
    return asked


def test_prepareData_asks_only_when_there_are_oov_items(domain_dir, monkeypatch):
    asked = mock_input(monkeypatch, [])
    path = write(domain_dir / 'ok.txt', "id\tentry\n1\tCat\n1\tpolarbear\n1\tdog\n")
    data, report, clean_df = prepareData(path, 'test')
    assert asked == []
    assert data == [(1, ['cat', 'polar bear', 'dog'])]


@pytest.mark.parametrize('choice, expected', [
    ('e', [(1, ['cat', 'dog']), (2, ['zebra'])]),
    ('t', [(1, ['cat']), (2, ['zebra'])]),
    ('r', [(1, ['cat', 'UNK', 'UNK', 'dog']), (2, ['zebra'])]),
])
def test_prepareData_oov_choices(domain_dir, monkeypatch, choice, expected):
    asked = mock_input(monkeypatch, ['bad answer', choice])
    path = write(domain_dir / 'oov.txt', "id\tentry\n1\tcat\n1\tqwxzy\n1\tblorpf\n1\tdog\n2\tzebra\n")
    data, report, clean_df = prepareData(path, 'test')
    assert len(asked) == 2   # the invalid answer is asked again
    assert data == expected
    assert 'og_idx' not in clean_df.columns and 'og_idx' not in report.columns


def test_prepareData_remove_repeats_and_corrections_file(domain_dir, monkeypatch):
    mock_input(monkeypatch, [])
    path = write(domain_dir / 'rep.txt', "SID,timepoint,entry\n1,1,cat\n1,1,cat\n1,2,cat\n1,2,kitty\n")
    corrections = write(domain_dir / 'fix.csv', "entry,replacement\nKitty,dog\n")
    data, report, clean_df = prepareData(path, 'test', remove_repeats=True, corrections=corrections)
    assert data == [((1, 1), ['cat']), ((1, 2), ['cat', 'dog'])]


def test_prepareData_colab_uses_the_same_cleaning(domain_dir, monkeypatch):
    mock_input(monkeypatch, [])
    (domain_dir / 'data' / 'lexical_data' / 'test').rename(domain_dir / 'data' / 'lexical_data' / 'animals')
    path = write(domain_dir / 'c.txt', "id\tentry\n1\tCATS\n1\tx\n1\tpolar-bear\n")
    data, report, clean_df = prepareData_colab(path, oov_choice='e')
    assert data == [(1, ['cat', 'polar bear'])]


# ---------------------------------------------------------------- response times

def test_cumulative_times_per_list_in_seconds():
    df = pd.DataFrame({'SID': [1, 1, 1, 2, 2], 'entry': ['a', 'b', 'c', 'd', 'e'],
                       'time': [1000, 2000, 500, 300, 'n/a']})
    assert cumulative_times(df, 'cumulative', 'ms').tolist()[:4] == [1.0, 2.0, 0.5, 0.3]
    assert np.isnan(cumulative_times(df, 'cumulative', 'ms').iloc[4])   # not a number
    irt = cumulative_times(df, 'irt', 's')
    assert irt.tolist()[:4] == [1000, 3000, 3500, 300]   # restarts for each list
    assert np.isnan(irt.iloc[4])
    with pytest.raises(ValueError):
        cumulative_times(df, 'total', 's')


def test_cumulative_irt_times_are_computed_per_timepoint_and_keep_the_index():
    df = pd.DataFrame({'SID': [1, 1, 1, 1], 'timepoint': [1, 1, 2, 2], 'entry': ['a', 'b', 'c', 'd'],
                       'time': [1.0, 2.0, 3.0, 4.0]}, index=[10, 11, 12, 13])
    times = cumulative_times(df, 'irt', 's')
    assert times.index.tolist() == [10, 11, 12, 13]
    assert times.tolist() == [1.0, 3.0, 3.0, 7.0]


def test_check_times():
    assert check_times([1.0, 2.5, 4.0]) is None
    assert check_times([1.0, np.nan, 4.0]) == 'missing'
    assert check_times([1.0, 3.0, 2.0]) == 'decreasing'
    assert check_times([1.0, 1.0, 2.0]) == 'tied'


def test_timing_summary_names_the_lists_with_unusable_times():
    data = [(1, ['cat', 'dog'], [1.0, 2.0]), (2, ['cat', 'dog'], [1.0, np.nan]),
            ((3, 1), ['cat', 'dog'], [2.0, 2.0]), ((3, 2), ['cat', 'dog'], [2.0, 1.0]), (4, ['cat'])]
    lines = timing_summary(data)
    assert len(lines) == 3
    assert lines[0].startswith("1 list(s) have missing or non-numeric times: 2.")
    assert lines[1].startswith("1 list(s) have a time earlier than the one before it: 3 (timepoint 2).")
    assert lines[2].startswith("1 list(s) have two or more items with the same time: 3 (timepoint 1).")
    assert timing_summary(data[:1]) == []


def test_prepareData_irt_times_of_removed_rows_still_count(domain_dir, monkeypatch, capsys):
    mock_input(monkeypatch, [])
    path = write(domain_dir / 't.txt', "SID,entry,time\n1,cat,1\n1,qwxzy,2\n1,dog,3\n2,cat,1\n2,dog,\n")
    data, report, clean_df = prepareData(path, 'test', time_type='irt', oov_choice='e')
    assert data[0] == (1, ['cat', 'dog'], [1.0, 6.0])   # the removed item's 2 s still count
    assert data[1][2][0] == 1.0 and np.isnan(data[1][2][1])
    assert clean_df['time'].tolist()[:2] == [1, 3]   # the processed data keeps the times as given
    assert "1 list(s) have missing or non-numeric times: 2." in capsys.readouterr().out


# ---------------------------------------------------------------- UNK

def test_add_unk_builds_mean_entries_and_works_with_history_variables():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(4, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    phon = np.full((4, 4), 0.2)
    np.fill_diagonal(phon, 1.0)
    labels = ['cat', 'dog', 'zebra', 'mouse']
    freqs = np.array([4.0, 4.2, 3.0, 3.8])

    new_labels, new_sim, new_phon, new_freqs = add_unk(labels, sim, phon, freqs)
    mean = emb.mean(axis=0)
    expected = emb @ mean / np.linalg.norm(mean)   # cosine with the mean embedding
    assert new_labels == labels + ['UNK']
    assert np.allclose(new_sim[4, :4], expected) and np.allclose(new_sim[:4, 4], expected)
    assert new_sim[4, 4] == 1.0
    assert np.allclose(new_phon[4, :4], phon.mean()) and new_phon[4, 4] == 1.0
    assert new_freqs[-1] == 0.0001
    assert np.array_equal(new_sim[:4, :4], sim)

    # the 'r' choice used to fail here with "ValueError: 'UNK' is not in list"
    history = create_history_variables(['cat', 'UNK', 'dog'], new_labels, new_sim, new_freqs, new_phon)
    assert len(history[0]) == 3

    # a vocabulary that already has UNK is left alone
    assert add_unk(new_labels, new_sim, new_phon, new_freqs)[0] == new_labels


def test_matcher_ignores_unk_in_the_vocabulary():
    m = VocabMatcher(VOCAB + ['UNK'], FREQS + [0.0001])
    assert 'UNK' not in m.words
    assert m.match('unk') == (None, None)


def test_repeat_column_flags_repeated_oov_entries_too():
    clean_df, report, counts = clean([(1, 'qwxzy'), (1, 'qwxzy')], 'exclude')
    assert report['reason'].tolist() == ['oov', 'oov']
    assert report['repeat'].tolist() == [False, True]
