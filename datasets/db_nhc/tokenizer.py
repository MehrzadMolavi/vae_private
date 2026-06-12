import numpy as np
import selfies as sf


def build_vocabulary(selfies_list):
    """Extract unique SELFIES tokens and build symbol <-> index mappings."""
    unique_symbols = set()
    for selfie in selfies_list:
        unique_symbols.update(sf.split_selfies(selfie))
    unique_symbols = sorted(unique_symbols)  # deterministic ordering
    symbol_to_index = {sym: idx for idx, sym in enumerate(unique_symbols)}
    index_to_symbol = {idx: sym for sym, idx in symbol_to_index.items()}
    return unique_symbols, symbol_to_index, index_to_symbol


def encode_selfies(selfies_list, symbol_to_index):
    """Convert SELFIES strings to one-hot matrices of shape (vocab_size, seq_len)."""
    vocab_size = len(symbol_to_index)
    one_hots = []
    for selfie in selfies_list:
        tokens = list(sf.split_selfies(selfie))
        one_hot = np.zeros((vocab_size, len(tokens)), dtype=int)
        for i, token in enumerate(tokens):
            if token in symbol_to_index:
                one_hot[symbol_to_index[token], i] = 1
        one_hots.append(one_hot)
    return one_hots


def decode_one_hot(one_hot_matrix, index_to_symbol):
    """Convert a one-hot matrix (vocab_size, seq_len) back to a SELFIES string."""
    indices = np.argmax(one_hot_matrix, axis=0)
    tokens = [index_to_symbol[i] for i in indices]
    return "".join(tokens)
