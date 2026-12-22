import importlib.util
import os
import subprocess
import sys
import zipfile
import pytest
import pandas as pd
import numpy as np
from forager.foraging import forage
from forager.cues import create_history_variables
from forager.lexicon import load_lexicon
from forager.switch import switch_simdrop

# Load current lexical data (animals domain)
parentfolder = os.path.join(os.path.dirname(__file__), "../../data/")
lexical_folder = parentfolder + "lexical_data/animals/"

lexicon = load_lexicon('animals', 'use', data_dir=parentfolder + "lexical_data")
sim_matrix = lexicon.semantic_matrix
phon_matrix = lexicon.phonological_matrix
labels = lexicon.labels
freq_matrix = lexicon.frequencies

# Example fluency list from animals_sample.txt (subject 51)
ex_list = ['dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'pig', 'goat',
           'sheep', 'chicken', 'duck', 'turkey', 'deer', 'bear', 'wolf',
           'fox', 'rabbit', 'mouse', 'rat', 'snake', 'frog', 'turtle']

# Create history variables
history_vars = create_history_variables(ex_list, labels, sim_matrix, freq_matrix, phon_matrix)
switches = switch_simdrop(ex_list, history_vars[0])


def test_model_static_untuned():
    """Untuned static model (beta=[0,0]) returns a finite positive NLL."""
    nll = forage.model_static([0, 0], history_vars[2], history_vars[3],
                               history_vars[0], history_vars[1])
    assert np.isfinite(nll)
    assert nll > 0


def test_model_static_deterministic():
    """Static model produces the same NLL for the same inputs."""
    nll1 = forage.model_static([0.5, 0.5], history_vars[2], history_vars[3],
                                history_vars[0], history_vars[1])
    nll2 = forage.model_static([0.5, 0.5], history_vars[2], history_vars[3],
                                history_vars[0], history_vars[1])
    assert nll1 == nll2


def test_model_dynamic_untuned():
    """Untuned dynamic model (beta=[0,0]) returns a finite positive NLL."""
    nll = forage.model_dynamic([0, 0], history_vars[2], history_vars[3],
                                history_vars[0], history_vars[1], switches)
    assert np.isfinite(nll)
    assert nll > 0


def test_model_dynamic_deterministic():
    """Dynamic model produces the same NLL for the same inputs."""
    nll1 = forage.model_dynamic([0.5, 0.5], history_vars[2], history_vars[3],
                                 history_vars[0], history_vars[1], switches)
    nll2 = forage.model_dynamic([0.5, 0.5], history_vars[2], history_vars[3],
                                 history_vars[0], history_vars[1], switches)
    assert nll1 == nll2


def test_model_static_phon():
    """Phonological static model returns a finite positive NLL."""
    nll = forage.model_static_phon([0.5, 0.5, 0.5], history_vars[2], history_vars[3],
                                    history_vars[0], history_vars[1],
                                    history_vars[4], history_vars[5])
    assert np.isfinite(nll)
    assert nll > 0


def test_model_dynamic_phon_global():
    """Phonological dynamic model (global) returns a finite positive NLL."""
    nll = forage.model_dynamic_phon([0.5, 0.5, 0.5], history_vars[2], history_vars[3],
                                     history_vars[0], history_vars[1],
                                     history_vars[4], history_vars[5],
                                     switches, 'global')
    assert np.isfinite(nll)
    assert nll > 0


def test_model_dynamic_phon_local():
    """Phonological dynamic model (local) returns a finite positive NLL."""
    nll = forage.model_dynamic_phon([0.5, 0.5, 0.5], history_vars[2], history_vars[3],
                                     history_vars[0], history_vars[1],
                                     history_vars[4], history_vars[5],
                                     switches, 'local')
    assert np.isfinite(nll)
    assert nll > 0


def test_model_dynamic_phon_switch():
    """Phonological dynamic model (switch) returns a finite positive NLL."""
    nll = forage.model_dynamic_phon([0.5, 0.5, 0.5], history_vars[2], history_vars[3],
                                     history_vars[0], history_vars[1],
                                     history_vars[4], history_vars[5],
                                     switches, 'switch')
    assert np.isfinite(nll)
    assert nll > 0


def test_model_dynamic_phon_invalid_cue():
    """Phonological dynamic model raises on invalid phoncue."""
    with pytest.raises(Exception):
        forage.model_dynamic_phon([0.5, 0.5, 0.5], history_vars[2], history_vars[3],
                                   history_vars[0], history_vars[1],
                                   history_vars[4], history_vars[5],
                                   switches, 'invalid')


def test_static_vs_dynamic_untuned():
    """With beta=[0,0] the static model equals the dynamic model (no similarity contribution)."""
    nll_static = forage.model_static([0, 0], history_vars[2], history_vars[3],
                                      history_vars[0], history_vars[1])
    nll_dynamic = forage.model_dynamic([0, 0], history_vars[2], history_vars[3],
                                        history_vars[0], history_vars[1], switches)
    assert nll_static == nll_dynamic


def test_report_matches_optimized():
    """The _report variants should return the same total NLL as the optimized versions."""
    beta = [0.3, 0.7]
    nll_opt = forage.model_static(beta, history_vars[2], history_vars[3],
                                   history_vars[0], history_vars[1])
    nll_rep, _ = forage.model_static_report(beta, history_vars[2], history_vars[3],
                                             history_vars[0], history_vars[1])
    assert np.isclose(nll_opt, nll_rep, rtol=1e-10)

    nll_dyn_opt = forage.model_dynamic(beta, history_vars[2], history_vars[3],
                                        history_vars[0], history_vars[1], switches)
    nll_dyn_rep, _ = forage.model_dynamic_report(beta, history_vars[2], history_vars[3],
                                                  history_vars[0], history_vars[1], switches)
    assert np.isclose(nll_dyn_opt, nll_dyn_rep, rtol=1e-10)


# ---------------------------------------------------------------- the command line and Colab scripts

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def run_cli(folder, *args):
    '''run_foraging.py in its own folder (it writes to output/), with the shipped data.'''
    os.symlink(os.path.join(repo_root, 'data'), folder / 'data')
    env = dict(os.environ, FORAGER_HOME=str(folder / 'home'))
    return subprocess.run([sys.executable, os.path.join(repo_root, 'run_foraging.py'), '--vocab', 'base', *args],
                          cwd=folder, env=env, input='e\n', capture_output=True, text=True)


def test_subject_ids_can_be_text(tmp_path):
    (tmp_path / 'lists.csv').write_text('SID,entry\n' + ''.join(
        f'{sid},{word}\n' for sid in ('a1', 'b2') for word in ('dog', 'cat', 'horse', 'cow', 'lion')))
    run = run_cli(tmp_path, '--data', 'lists.csv', '--domain', 'animals', '--pipeline', 'switches', '--switch', 'multimodal')
    assert run.returncode == 0, run.stderr
    with zipfile.ZipFile(tmp_path / 'output' / 'animals_forager_results.zip') as z:
        stats = pd.read_csv(z.open('individual_descriptive_stats.csv'))
    assert stats['Subject'].tolist() == ['a1'] * 11 + ['b2'] * 11
    # the statistics are in the first row of each subject
    assert stats['#_of_Items'].dropna().to_dict() == {0: 5, 11: 5}


def test_norms_methods_stop_for_domains_without_norms(tmp_path):
    (tmp_path / 'lists.csv').write_text('SID,entry\n1,nurse\n1,teacher\n')
    run = run_cli(tmp_path, '--data', 'lists.csv', '--domain', 'occupations', '--pipeline', 'switches',
                  '--switch', 'norms_categorical')
    assert run.returncode == 2 and "not for 'occupations'" in run.stderr


@pytest.mark.parametrize('subjects', [['a1', 'b2'], [1, 2]])
def test_colab_statistics_for_text_and_number_ids(subjects):
    spec = importlib.util.spec_from_file_location('run_colab', os.path.join(repo_root, 'run_colab.py'))
    run_colab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_colab)
    ids = [s for s in subjects for _ in range(3)]
    lexical = pd.DataFrame({'Subject': ids, 'Fluency_Item': ['dog', 'cat', 'cow'] * 2, 'Semantic_Similarity': [.0001, .8, .9] * 2,
                            'Frequency_Value': [4., 5., 6.] * 2, 'Phonological_Similarity': [.0001, .1, .2] * 2})
    switches = pd.concat([pd.DataFrame({'Subject': ids, 'Fluency_Item': lexical['Fluency_Item'], 'Switch_Value': [2, 1, 2] * 2,
                                        'Switch_Method': m}) for m in ('simdrop', 'delta')])
    stats = run_colab.indiv_desc_stats(lexical, switches)
    assert stats['Subject'].tolist() == [subjects[0]] * 2 + [subjects[1]] * 2
    assert stats['Frequency_Value_mean'].dropna().to_dict() == {0: 5, 2: 5}
