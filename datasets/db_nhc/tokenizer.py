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


def encode_selfies_to_indices(selfies_list, symbol_to_index):
    """Convert SELFIES strings straight to a padded (N, max_seq_len) index tensor.

    Produces exactly the same output as encode_selfies() + build_index_tensor()
    (int16, padding value = vocab_size), but never builds the per-molecule
    one-hot matrices, so peak memory stays at the size of the final tensor.
    """
    import torch

    vocab_size = len(symbol_to_index)
    max_seq_len = max(sf.len_selfies(s) for s in selfies_list)

    idx = np.full((len(selfies_list), max_seq_len), vocab_size, dtype=np.int16)
    for i, selfie in enumerate(selfies_list):
        tokens = [symbol_to_index[t] for t in sf.split_selfies(selfie)]
        idx[i, :len(tokens)] = tokens

    return torch.from_numpy(idx), max_seq_len


def decode_indices(index_row, index_to_symbol):
    """Convert one row of the index tensor back to a SELFIES string (padding skipped)."""
    vocab_size = len(index_to_symbol)
    return "".join(index_to_symbol[int(i)] for i in index_row if int(i) < vocab_size)
