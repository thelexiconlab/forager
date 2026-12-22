import os
import pytest
from forager.cues import *
from forager.lexicon import read_manifest
import numpy as np
import pandas as pd

parentfolder = os.path.join(os.path.dirname(__file__), "../../data/")
lexical_folder = parentfolder + "lexical_data/animals/"
manifest = read_manifest('animals', parentfolder + "lexical_data")

path_to_embeddings = lexical_folder + manifest['embeddings']['use']['file']
path_to_frequencies = lexical_folder + manifest['frequencies']

freq_data = pd.read_csv(path_to_frequencies, header=None)
labels = freq_data[0].values.tolist()

toy_semantic_matrix = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
toy_phonological_matrix = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
toy_freq_matrix = np.array([1,0,0,0])
toy_list = ['cat','dog','mouse','rat']

def test_create_history_variables():
    histvars_1 = create_history_variables(toy_list, toy_list, toy_semantic_matrix, toy_freq_matrix, phon_matrix = None)
    histvars_1 = create_history_variables(toy_list, toy_list, toy_semantic_matrix, toy_freq_matrix, toy_phonological_matrix)

    sim_list, sim_history, freq_list, freq_history,phon_list, phon_history = histvars_1
    assert len(sim_list) == len(sim_history)
    assert len(freq_list) == len(freq_history)
    assert len(phon_list) == len(phon_history)

def test_create_semantic_matrix():
    if not os.path.exists(path_to_embeddings):
        pytest.skip("Embeddings file not found")
    semantic_matrix = create_semantic_matrix(path_to_embeddings)
    diagonal = np.diag(semantic_matrix)
    # the diagonal is 1 and the matrix is in [-1, 1]
    assert np.allclose(diagonal, 1) and semantic_matrix.max() <= 1 + 1e-9 and semantic_matrix.min() >= -1 - 1e-9
    assert np.array_equal(create_semantic_matrix(path_to_embeddings, decimals=3), np.round(semantic_matrix, 3))

def test_normalized_edit_distance():
    w1 = "hello"
    w2 = "world"
    assert phonology_funcs.normalized_edit_distance(w1, w2) == 0.2

def test_wordbreak():
    w = "hello"
    assert phonology_funcs.wordbreak(w)[0] == ['HH', 'AH0', 'L', 'OW1']

def test_word_pronunciation_looks_up_each_word():
    pronounce = phonology_funcs.word_pronunciation
    assert ' '.join(pronounce('guinea pig')) == 'G IH1 N IY0 P IH1 G'
    assert ' '.join(pronounce('red deer')) == 'R EH1 D D IH1 R'
    assert pronounce('polar bear') == pronounce('polar') + pronounce('bear')
    # not in CMUdict: a compound of its words, or spelled out without vowels
    assert pronounce('treefrog') == pronounce('tree') + pronounce('frog')
    assert ' '.join(pronounce('kfc')) == 'K EY1 EH1 F S IY1'
    assert pronounce('123') is None

def test_word_pronunciation_predicts_unknown_words():
    pytest.importorskip('g2p_en')
    assert ' '.join(phonology_funcs.word_pronunciation('tern')) == 'T ER1 N'
    assert ' '.join(phonology_funcs.word_pronunciation('quokka')) == 'K W OW1 K AH0'

def test_pronounce_uses_the_named_method():
    # 'letters' is the method of the earlier vocabulary versions and must not change
    assert ' '.join(phonology_funcs.pronounce('guinea pig', 'letters')) == 'G IH1 N IY1 EY1 P IY1 AY1 JH IY1'
    assert ' '.join(phonology_funcs.pronounce('tern', 'letters')) == 'T IY1 AA1 R EH1 N'
    assert phonology_funcs.pronounce('guinea pig', 'words') == phonology_funcs.word_pronunciation('guinea pig')
    with pytest.raises(ValueError, match='letters'):
        phonology_funcs.pronounce('cat', 'syllables')

def test_create_phonological_matrix(tmp_path):
    phon_matrix = phonology_funcs.create_phonological_matrix(labels[:5], str(tmp_path))
    diagonal = np.diag(phon_matrix)
    # check that diagonal is 1 and range of matrix is [0,1]
    assert diagonal.sum() == len(diagonal) and np.all(phon_matrix) <= 1 and np.all(phon_matrix) >= 0


def test_get_labels_and_frequencies():
    labels_out, freq_matrix = get_labels_and_frequencies(path_to_frequencies)
    assert len(labels_out) == len(freq_matrix)
    assert np.all(freq_matrix >= 0)
