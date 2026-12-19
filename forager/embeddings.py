'''
Compute word embeddings with GTE or the Universal Sentence Encoder (USE).

Only this module needs the embedding libraries, and it imports them when it is called:
    gte: sentence-transformers and PyTorch (pip install forager[gte], Python >= 3.9)
    use: tensorflow and tensorflow-hub (pip install forager[use])
Running forager on lexical data that are already embedded needs neither (see forager.lexicon).
'''
import numpy as np

# default model of each embedding family
MODELS = {
    'gte': 'thenlper/gte-large',
    'use': 'https://tfhub.dev/google/universal-sentence-encoder/4',
}


def apply_template(words, template=None):
    '''Put each word into the template, e.g. 'an animal: {}'. None or '{}' keeps the bare word.'''
    if template is None:
        return list(words)
    if '{}' not in template:
        raise ValueError(f"The template must contain '{{}}' where the word goes, got {template!r}.")
    return [template.replace('{}', w) for w in words]


def embed_words(words, embeddings='gte', model=None, template=None, batch_size=64, device=None):
    '''
        Embed words and return an N x D float32 array, one row per word, in the order given.

        Args:
            words (list of str): the words to embed.
            embeddings (str): 'gte' or 'use'.
            model (str): model name (a Hugging Face id for gte, a TF Hub URL for use).
                Default: MODELS[embeddings].
            template (str): text around each word, with '{}' for the word, e.g. 'an animal: {}'.
            batch_size (int): batch size for gte.
            device (str): device for gte ('cpu', 'cuda'); default: sentence-transformers' choice.
    '''
    if embeddings not in MODELS:
        raise ValueError(f"embeddings must be one of {sorted(MODELS)}, got {embeddings!r}")
    model = model or MODELS[embeddings]
    texts = apply_template(words, template)
    if embeddings == 'gte':
        return _embed_gte(texts, model, batch_size, device)
    return _embed_use(texts, model)


def _embed_gte(texts, model, batch_size, device):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError("GTE embeddings need sentence-transformers and PyTorch: "
                          "pip install 'forager[gte]' (Python 3.9 or newer).") from e
    encoder = SentenceTransformer(model, device=device)
    # compute in float32 on any device: recent sentence-transformers keep the checkpoint's float16,
    # and float16 results differ between CPU and GPU (pair similarities by up to 1e-3)
    encoder = encoder.float()
    vectors = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=len(texts) > 1000)
    return vectors.astype(np.float32)


def _embed_use(texts, model):
    try:
        import tensorflow_hub as hub
    except ImportError as e:
        raise ImportError("USE embeddings need tensorflow and tensorflow-hub: pip install 'forager[use]'.") from e
    encoder = hub.load(model)
    # one word at a time, as the shipped USE data were made
    return np.array([encoder([t]).numpy()[0] for t in texts], dtype=np.float32)
