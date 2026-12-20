'''
List, add or remove the words added to a domain's vocabulary on this computer (see forager/additions.py).

    python manage_vocab.py list   --domain animals
    python manage_vocab.py add    --domain animals quokka "witchetty grub"
    python manage_vocab.py add    --domain animals --force shubunkin
    python manage_vocab.py remove --domain animals quokka
    python manage_vocab.py clear  --domain animals
    python manage_vocab.py export --domain animals additions_animals.csv

add checks each word like run_foraging.py does (the domain's lists of category members, then the
category check model) and adds only accepted words; --force adds them anyway. Adding needs the
embedding library of the chosen embeddings (pip install 'forager[gte]' for gte).
'''
import argparse
import os
import sys

from forager.additions import AdditionsStore, can_embed, data_home
from forager.category import CategoryChecker
from forager.lexicon import DEFAULT_DATA_DIR, vocab_fixes
from forager.utils import VocabMatcher, normalize_entry


def _print_table(table):
    if len(table) == 0:
        print("No added words.")
        return
    print(table[['word', 'log_frequency', 'added', 'source_file', 'accepted_by']].to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manage the words added to forager's vocabulary on this computer.")
    parser.add_argument('command', choices=['list', 'add', 'remove', 'clear', 'export'])
    parser.add_argument('words', nargs='*', help='words to add or remove, or the output file for export')
    parser.add_argument('--domain', required=True, help='domain, e.g. animals')
    parser.add_argument('--embeddings', default='gte', help="embeddings name in lexicon.json (default: gte)")
    parser.add_argument('--data_dir', default=DEFAULT_DATA_DIR, help='lexical data folder (default: data/lexical_data)')
    parser.add_argument('--vocab_version', default=None,
                        help="version of the shipped vocabulary the additions extend (default: the domain's default)")
    parser.add_argument('--force', action='store_true', help='add words even if the category check does not accept them')
    args = parser.parse_intermixed_args(argv)

    try:
        store = AdditionsStore(args.domain, args.embeddings, args.data_dir, vocab_version=args.vocab_version)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    with store.locked():
        current = store.load()

    if args.command == 'list':
        print(f"Added words for '{args.domain}' ({args.embeddings}, vocabulary {store.vocab_version}), in {store.path}:")
        _print_table(current.table)

    elif args.command == 'export':
        if len(args.words) != 1:
            parser.error("export takes one output file")
        current.table.to_csv(args.words[0], index=False)
        print(f"Wrote {len(current)} added word(s) to {args.words[0]}")

    elif args.command == 'clear':
        with store.locked():
            current = store.load()
            store.clear()
        print(f"Removed all {len(current)} added word(s) for '{args.domain}' ({args.embeddings}).")

    elif args.command == 'remove':
        words = [normalize_entry(w) for w in args.words]
        with store.locked():
            current = store.load()
            missing = [w for w in words if w not in current.words]
            updated = store.remove(current, words)
            store.save(updated)
        print(f"Removed {len(current) - len(updated)} word(s).")
        if missing:
            print(f"Not in the added words: {', '.join(missing)}")

    elif args.command == 'add':
        ok, reason = can_embed(store.entry)
        if not ok:
            sys.exit(f"Cannot add words: {reason}.")
        labels = store.base_labels + current.words
        matcher = VocabMatcher(labels, fixes=vocab_fixes(args.domain, store.vocab_version, args.data_dir))
        words, skipped = [], []
        for raw in args.words:
            word = normalize_entry(raw)
            match, how = matcher.match(word)
            if len(word) <= 1:
                skipped.append(f"{raw!r} (too short)")
            elif match is not None and how in ('exact', 'fixed', 'spacing', 'plural'):
                skipped.append(f"{raw!r} (already in the vocabulary as '{match}')")
            else:
                words.append(word)
        accepted_by = {}
        if words and not args.force:
            checker = CategoryChecker(args.domain, args.data_dir)
            checked = checker.check(words)
            rejected = [w for w in words if not checked[w][0]]
            for w in rejected:
                skipped.append(f"'{w}' (not recognised as {checker.label}; use --force to add it)")
            words = [w for w in words if checked[w][0]]
            accepted_by = {w: checked[w][1] for w in words}
        else:
            accepted_by = {w: 'manual' for w in words}
        if words:
            with store.locked():
                current = store.load()   # another run may have added some meanwhile
                words = [w for w in words if w not in set(current.words)]
                updated = store.build(words, current, source_file='manual', accepted_by=accepted_by)
                store.save(updated)
            print(f"Added {len(words)} word(s) to '{args.domain}' ({args.embeddings}): {', '.join(words)}")
        for line in skipped:
            print(f"Skipped {line}")


if __name__ == '__main__':
    main()
