import pandas as pd
from tqdm import tqdm
from wordfreq import zipf_frequency


def get_frequencies(words, path_for_lexical_data=None):
    '''
        Description:
            Word frequencies from the wordfreq package (Zipf scale, English). Words that wordfreq
            doesn't know get .0001.
        Args:
            (1) words: list of words, in vocab order
            (2) path_for_lexical_data: if given, the frequencies are also saved there as
                frequencies.csv (two columns, word and log count, no header)
        Returns:
            a DataFrame with columns 'item' and 'log_count'
    '''
    items_and_counts = [(item, zipf_frequency(item, 'en')) for item in tqdm(words)]
    item_counts_df = pd.DataFrame(items_and_counts, columns=['item', 'log_count'])
    item_counts_df.loc[item_counts_df['log_count'] == 0, 'log_count'] = .0001
    if path_for_lexical_data is not None:
        item_counts_df.to_csv(path_for_lexical_data + '/frequencies.csv', index=False, header=None)
    return item_counts_df
