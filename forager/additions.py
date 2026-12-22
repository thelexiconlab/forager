'''
Vocabulary additions: words added to a domain's vocabulary on this computer.

When a cleaned entry has no match in the shipped (base) vocabulary and is a member of the domain's
category (forager.category), the CLI adds it: the word is embedded with the same model and template
as the base data, gets its wordfreq frequency and its phonological similarity to every word. The
shipped data are never changed. Additions are stored per user, outside the repository:

    $FORAGER_HOME, or by default
        Linux:   $XDG_DATA_HOME/forager (~/.local/share/forager)
        macOS:   ~/Library/Application Support/forager
        Windows: %APPDATA%\\forager
    additions/<domain>/<embeddings>/<base vocab fingerprint>[-<pronunciation method>]/
        words.csv          word, log_frequency, added (date), source_file, accepted_by, pronunciation,
                           pronunciation_found
        embeddings.npy     M x D float32, in words.csv order
        phonological.npy   M x (N + M): similarity of each added word to the N base words and the M added words
        meta.json          domain, embeddings, model, template, base vocab version and fingerprint, versions

        <fingerprint>.lock (next to the folder) lets one forager process at a time read or change it

A new base vocabulary (another fingerprint) or pronunciation method starts an empty set; older sets
are kept. The method is left out of the folder name when it is 'letters' (see forager.lexicon). No participant
IDs are stored. build() and Lexicon.extend() keep everything in memory, so the same code can expand
a vocabulary for one run without saving (forager-web, B5); save() writes the files.
'''
import contextlib
import datetime
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from forager.lexicon import (DEFAULT_DATA_DIR, MANIFEST, pronunciation_method, read_manifest,
                             read_pronunciations, read_vocab, removed_words, vocab_fingerprint)

HOME_ENV = 'FORAGER_HOME'
COLUMNS = ['word', 'log_frequency', 'added', 'source_file', 'accepted_by', 'pronunciation', 'pronunciation_found']
_FILES = ('words.csv', 'embeddings.npy', 'phonological.npy', 'meta.json')


def data_home():
    '''Folder for forager's per-user data: $FORAGER_HOME or the platform's user data folder.'''
    if os.environ.get(HOME_ENV):
        return os.environ[HOME_ENV]
    if sys.platform == 'win32':
        base = os.environ.get('APPDATA') or os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming')
    elif sys.platform == 'darwin':
        base = os.path.join(os.path.expanduser('~'), 'Library', 'Application Support')
    else:
        base = os.environ.get('XDG_DATA_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'share')
    return os.path.join(base, 'forager')


def additions_dir(domain, embeddings, base_fingerprint, home=None, method='letters'):
    '''Folder of the additions for a domain, embeddings name, base vocabulary and pronunciation method.'''
    name = base_fingerprint.replace(':', '-') + ('' if method == 'letters' else f'-{method}')
    return os.path.join(home or data_home(), 'additions', domain, embeddings, name)


def _try_lock(f):
    '''Lock an open file without waiting; raises OSError if another process holds the lock.'''
    if os.name == 'nt':
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f):
    if os.name == 'nt':
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def embedding_family(entry):
    ''''use' or 'gte': which forager.embeddings family made the embeddings of a manifest entry.'''
    return 'use' if 'universal-sentence-encoder' in str(entry.get('model', '')) else 'gte'


def can_embed(entry):
    '''(True, None) if new words can be embedded like this entry, else (False, the reason).'''
    family = embedding_family(entry)
    module, extra = ('tensorflow_hub', 'use') if family == 'use' else ('sentence_transformers', 'gte')
    try:
        __import__(module)
    except ImportError:
        return False, f"adding words with these embeddings needs {module} (pip install 'forager[{extra}]')"
    return True, None


def frequency_of(word):
    '''wordfreq Zipf frequency, 0 replaced by 0.0001, as in forager.frequency.get_frequencies.'''
    from wordfreq import zipf_frequency
    value = zipf_frequency(word, 'en')
    return value if value != 0 else 0.0001


class Additions:
    '''
        The added words of one domain, embeddings name and base vocabulary.

        table: DataFrame with COLUMNS; embeddings: M x D array; phonological: M x (N + M) array;
        meta: dict. words and frequencies give the columns as list and array.
    '''
    def __init__(self, table, embeddings, phonological, meta):
        self.table = table.reset_index(drop=True)
        self.embeddings = embeddings
        self.phonological = phonological
        self.meta = meta

    @property
    def words(self):
        return self.table['word'].tolist()

    @property
    def frequencies(self):
        return self.table['log_frequency'].to_numpy(dtype=float)

    def __len__(self):
        return len(self.table)

    @classmethod
    def empty(cls, n_base, dim, meta):
        return cls(pd.DataFrame(columns=COLUMNS), np.zeros((0, dim), dtype=np.float32),
                   np.zeros((0, n_base)), meta)


class AdditionsStore:
    '''
        The additions of one domain and embeddings on this computer: where they are, and the base
        data they extend.
    '''
    def __init__(self, domain, embeddings, data_dir=DEFAULT_DATA_DIR, home=None, vocab_version=None):
        self.domain = domain
        self.embeddings = embeddings
        self.data_dir = data_dir
        manifest = read_manifest(domain, data_dir)
        if embeddings not in manifest.get('embeddings', {}):
            raise ValueError(f"No '{embeddings}' embeddings for domain '{domain}'.")
        self.manifest = manifest
        self.entry = manifest['embeddings'][embeddings]
        # the base vocabulary of the version; a new version has a new fingerprint, so its own additions
        self.base_labels, self.base_frequencies, _, self.vocab_version = read_vocab(domain, vocab_version, data_dir)
        self.base_fingerprint = vocab_fingerprint(self.base_labels)
        # words this version removed as errors: never added back
        self.removed = set(removed_words(domain, self.vocab_version, data_dir)['word'])
        # added words are pronounced like the version's own words, so their similarities are comparable
        self.pronunciation_method = pronunciation_method(domain, self.vocab_version, data_dir)
        self.path = additions_dir(domain, embeddings, self.base_fingerprint, home, self.pronunciation_method)

    @contextlib.contextmanager
    def locked(self, timeout=600):
        '''
            Hold the lock of this set of additions, so that two forager runs (or a run and
            manage_vocab.py) do not read half-written files or overwrite each other's words. The
            operating system releases the lock if the process ends. Not reentrant. Raises
            TimeoutError after timeout seconds.
        '''
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        # next to the folder, not inside it: clear() deletes the folder
        with open(self.path + '.lock', 'a+') as f:
            start, told = time.monotonic(), False
            while True:
                try:
                    _try_lock(f)
                    break
                except OSError:
                    if time.monotonic() - start >= timeout:
                        raise TimeoutError(f"Another forager process has been using the vocabulary additions in "
                                           f"{self.path} for over {timeout:g} s. Try again when it has finished.")
                    if not told:
                        print("Waiting for another forager process to finish with the vocabulary additions ...")
                        told = True
                    time.sleep(0.2)
            try:
                yield self
            finally:
                _unlock(f)

    def meta(self):
        return {'domain': self.domain, 'embeddings': self.embeddings, 'model': self.entry.get('model'),
                'template': self.entry.get('template'), 'base_vocab_version': self.vocab_version,
                'base_vocab_fingerprint': self.base_fingerprint, 'base_vocab_size': len(self.base_labels),
                'pronunciation_method': self.pronunciation_method}

    def load(self):
        '''The saved additions, or an empty set if there are none.'''
        n, dim = len(self.base_labels), self.entry.get('dim') or 0
        if not os.path.exists(os.path.join(self.path, 'meta.json')):
            return Additions.empty(n, dim, self.meta())
        with open(os.path.join(self.path, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)
        table = pd.read_csv(os.path.join(self.path, 'words.csv'), keep_default_na=False,
                            dtype={'word': str, 'source_file': str, 'accepted_by': str, 'pronunciation': str})
        embeddings = np.load(os.path.join(self.path, 'embeddings.npy'))
        phonological = np.load(os.path.join(self.path, 'phonological.npy'))
        m = len(table)
        if embeddings.shape[0] != m or phonological.shape != (m, n + m):
            raise ValueError(f"The vocabulary additions in {self.path} are inconsistent ({m} words, embeddings "
                             f"{embeddings.shape}, phonological {phonological.shape}). Remove the folder or run "
                             f"manage_vocab.py clear.")
        if meta.get('model') != self.entry.get('model') or meta.get('template') != self.entry.get('template'):
            raise ValueError(f"The vocabulary additions in {self.path} were made with another model or template.")
        table['pronunciation_found'] = table['pronunciation_found'].astype(str).str.lower() == 'true'
        return Additions(table, embeddings, phonological, meta)

    def save(self, additions):
        '''Write the additions: each file goes to a temporary name first and is then renamed into place.'''
        os.makedirs(self.path, exist_ok=True)
        meta = dict(additions.meta)
        meta.update(self.meta())
        meta['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
        meta['count'] = len(additions)
        meta['fingerprint'] = vocab_fingerprint(self.base_labels + additions.words)
        writers = {
            'words.csv': lambda p: additions.table[COLUMNS].to_csv(p, index=False),
            'embeddings.npy': lambda p: np.save(p, np.asarray(additions.embeddings, dtype=np.float32)),
            'phonological.npy': lambda p: np.save(p, np.asarray(additions.phonological, dtype=np.float64)),
            'meta.json': lambda p: open(p, 'w', encoding='utf-8').write(json.dumps(meta, indent=2) + '\n'),
        }
        temporary = {}
        for name in _FILES:
            # keep the real extension so np.save does not add one
            stem, ext = os.path.splitext(name)
            temporary[name] = os.path.join(self.path, f'.{stem}.tmp{ext}')
            writers[name](temporary[name])
        for name in _FILES:   # meta.json last
            os.replace(temporary[name], os.path.join(self.path, name))
        additions.meta = meta
        return self.path

    def clear(self):
        if os.path.isdir(self.path):
            shutil.rmtree(self.path)

    # ------------------------------------------------------------ building

    def can_add(self):
        '''(True, None) if new words can be embedded and pronounced like the base words, else (False, the reason).'''
        ok, reason = can_embed(self.entry)
        if ok and self.pronunciation_method == 'words' and importlib.util.find_spec('g2p_en') is None:
            return False, "adding words needs g2p_en for their pronunciations (pip install 'forager[gte]')"
        return ok, reason

    def base_pronunciations(self):
        prons = read_pronunciations(self.domain, self.data_dir, self.vocab_version)
        return [prons[w] for w in self.base_labels]

    def build(self, words, current, source_file=None, accepted_by=None, embed=None):
        '''
            current Additions plus the new words. Nothing is saved.

            Args:
                words (list of str): new words, normalised, not in the base vocabulary or current.
                current (Additions): the additions so far.
                source_file (str): basename of the data file they came from (or 'manual').
                accepted_by (dict): {word: 'list', 'nli' or 'manual'}.
                embed (callable): words -> M x D array; default forager.embeddings.embed_words with
                    the base entry's model and template.
        '''
        from forager.cues import phonology_funcs
        words = [w for w in dict.fromkeys(words) if w not in set(self.base_labels) | set(current.words)]
        if not words:
            return current
        if embed is None:
            from forager.embeddings import embed_words
            family, entry = embedding_family(self.entry), self.entry

            def embed(ws):
                return embed_words(ws, family, model=entry.get('model'), template=entry.get('template'))
        vectors = np.asarray(embed(words))
        if vectors.shape[0] != len(words):
            raise ValueError(f"Got {vectors.shape[0]} embeddings for {len(words)} words.")

        old_prons = self.base_pronunciations() + [p.split(' ') for p in current.table['pronunciation']]
        new_prons, found = [], []
        for w in words:
            pron = phonology_funcs.pronounce(w, self.pronunciation_method)
            found.append(pron is not None)
            # no pronunciation: compare letters instead of phonemes
            new_prons.append(pron if pron is not None else list(w.replace(' ', '')))
        all_prons = old_prons + new_prons
        n_old = len(old_prons)
        rows = np.array([phonology_funcs.similarity_row(p, all_prons) for p in new_prons])
        rows[:, n_old:][np.diag_indices(len(words))] = 1.0
        # the current additions' rows gain columns for the new words
        old_rows = current.phonological
        if len(current):
            old_rows = np.hstack([old_rows, rows[:, len(self.base_labels):n_old].T])

        today = datetime.date.today().isoformat()
        accepted_by = accepted_by or {}
        new_table = pd.DataFrame({
            'word': words,
            'log_frequency': [frequency_of(w) for w in words],
            'added': today,
            'source_file': source_file or '',
            'accepted_by': [accepted_by.get(w, '') for w in words],
            'pronunciation': [' '.join(p) for p in new_prons],
            'pronunciation_found': found,
        })
        table = new_table if len(current) == 0 else pd.concat([current.table, new_table], ignore_index=True)
        embeddings = np.vstack([np.asarray(current.embeddings, dtype=np.float32).reshape(len(current), -1)
                                if len(current) else np.zeros((0, vectors.shape[1]), dtype=np.float32),
                                vectors.astype(np.float32)])
        phonological = np.vstack([old_rows, rows]) if len(current) else rows
        return Additions(table, embeddings, phonological, dict(current.meta))

    def remove(self, current, words):
        '''current Additions without the given words.'''
        drop = [i for i, w in enumerate(current.words) if w in set(words)]
        if not drop:
            return current
        keep = [i for i in range(len(current)) if i not in set(drop)]
        n = len(self.base_labels)
        columns = list(range(n)) + [n + i for i in keep]
        return Additions(current.table.iloc[keep], current.embeddings[keep],
                         current.phonological[np.ix_(keep, columns)], dict(current.meta))


# ---------------------------------------------------------------- one run of the CLI

class VocabSession:
    '''
        The vocabulary of one CLI run: the base vocabulary, plus the saved additions with
        mode 'expand'. review() is passed to forager.utils.prepareData: it checks the entries that
        match no vocabulary word, adds the category members (mode 'expand') and labels the rest.

        Args:
            domain, embeddings (str): as in load_lexicon.
            mode (str): 'expand' or 'base'. 'expand' falls back to 'base' (with a message in
                self.notes) if new words cannot be embedded.
            source_file (str): basename of the data file, recorded with the added words.
            checker (CategoryChecker): optional; default: one for the domain (the NLI model is
                used if installed; with mode 'base' only if it is already downloaded).
            embed (callable): optional replacement for embed_words (tests).
            vocab_version (str): version of the base vocabulary (default: the domain's default).
    '''
    def __init__(self, domain, embeddings, mode='expand', data_dir=DEFAULT_DATA_DIR, home=None,
                 source_file=None, checker=None, embed=None, vocab_version=None):
        from forager.category import CategoryChecker, category_entry
        self.store = AdditionsStore(domain, embeddings, data_dir, home, vocab_version)
        self.domain, self.embeddings, self.data_dir = domain, embeddings, data_dir
        self.requested_mode = mode
        self.notes = []
        self.mode = mode
        if mode == 'expand':
            ok, reason = self.store.can_add()
            if not ok:
                self.mode = 'base'
                self.notes.append(f"Running on the base vocabulary: {reason}.")
            elif category_entry(domain, data_dir) is None:
                self.mode = 'base'
                self.notes.append(f"Running on the base vocabulary: '{domain}' has no category settings in {MANIFEST}.")
        if self.mode == 'expand':
            with self.store.locked():
                self.additions = self.store.load()
        else:
            self.additions = Additions.empty(len(self.store.base_labels), self.store.entry.get('dim') or 0,
                                             self.store.meta())
        if checker is None and category_entry(domain, data_dir) is not None:
            checker = CategoryChecker(domain, data_dir, use_nli=True if self.mode == 'expand' else 'cached')
        self.checker = checker
        self.source_file = source_file
        self.embed = embed
        self.added = []          # words added in this run
        self.not_added = {}      # {word: reason} for unmatched entries that were not added
        self.check_results = {}

    def vocab(self):
        '''(words, log frequencies) of the vocabulary: base, then additions.'''
        return (self.store.base_labels + self.additions.words,
                np.concatenate([self.store.base_frequencies, self.additions.frequencies]))

    def sources(self):
        return ['base'] * len(self.store.base_labels) + ['addition'] * len(self.additions)

    def review(self, entries):
        '''
            Check unmatched entries. Returns a ReviewResult: the words added (mode 'expand'), the
            vocabulary after adding them, a reason for each entry not added, and lines to print.
            Reasons: 'new_word' (a category member, not added because the mode is 'base'),
            'intrusion' (a known English word that is not a category member) and 'not_recognised'
            (neither in the lists nor accepted by the NLI model). Words that the base vocabulary
            version removed as errors are never added.
        '''
        from forager.category import is_known_word
        result = ReviewResult()
        if self.checker is None or not entries:
            return result
        checked = self.checker.check(entries)
        # a word the vocabulary version removed as an error is not a member, whatever the check says
        checked = {w: ((False, None, c[2]) if w in self.store.removed else c) for w, c in checked.items()}
        self.check_results.update(checked)
        members = [w for w, (member, _, _) in checked.items() if member]
        if self.mode == 'expand' and members:
            with self.store.locked():
                # reload: another run may have added words since this one started
                current = self.store.load()
                new = [w for w in members if w not in set(current.words)]
                if new:
                    accepted_by = {w: checked[w][1] for w in new}
                    current = self.store.build(new, current, self.source_file, accepted_by, self.embed)
                    self.store.save(current)
                self.additions = current
            path = self.store.path
            self.added += members
            result.added = members
            result.lines.append(f"We added {len(members)} new word(s) to your local '{self.domain}' vocabulary: "
                                f"{', '.join(members)}. They are stored in {path}; list or remove them with "
                                f"manage_vocab.py, or rerun with --vocab base to leave them out.")
        for word, (member, _, _) in checked.items():
            if member and self.mode == 'expand':
                continue
            if member:
                reason = 'new_word'
            elif member is False and is_known_word(word, self.domain, self.data_dir):
                reason = 'intrusion'
            else:
                reason = 'not_recognised'
            result.reasons[word] = reason
            self.not_added[word] = reason
        not_added = [w for w in result.reasons if result.reasons[w] != 'new_word']
        if not_added:
            label = self.checker.label or self.domain
            how = "our lists or the category check" if self.checker.uses_nli else "our lists (the category check model is not available)"
            result.lines.append(f"{len(not_added)} item(s) without a vocabulary match were not added because "
                                f"{how} did not recognise them as {label}: {', '.join(not_added)}. To add one, run "
                                f"python manage_vocab.py add --domain {self.domain} --embeddings {self.embeddings} --force WORD")
        new_words = [w for w in result.reasons if result.reasons[w] == 'new_word']
        if new_words:
            result.lines.append(f"{len(new_words)} item(s) were recognised as {self.checker.label or 'category members'} "
                                f"but are not in the base vocabulary this run uses (--vocab base or no embedding "
                                f"library), so they were not added: {', '.join(new_words)}.")
        result.vocab = self.vocab()
        return result

    def describe(self):
        '''Fields for run_info.json.'''
        info = {'vocab_mode': self.mode, 'additions_count': len(self.additions),
                'additions_fingerprint': vocab_fingerprint(self.store.base_labels + self.additions.words),
                'added_this_run': list(self.added),
                'not_added_this_run': dict(self.not_added)}
        if self.mode == 'expand':
            info['additions_folder'] = self.store.path
        if self.checker is not None:
            info['category_check'] = self.checker.describe()
        versions = {}
        for module in ('sentence_transformers', 'torch', 'transformers'):
            if module in sys.modules:
                versions[module] = getattr(sys.modules[module], '__version__', None)
        if versions:
            info['library_versions'] = versions
        return info


class ReviewResult:
    def __init__(self):
        self.added = []
        self.reasons = {}
        self.lines = []
        self.vocab = None
