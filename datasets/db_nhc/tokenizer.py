import numpy as np
import selfies as sf

from autoencoder.tokens import EOS_TOKEN, decode_tokens


def build_vocabulary(selfies_list):
    """Extract unique SELFIES tokens and build symbol <-> index mappings.

    Parameters
    ----------
    selfies_list : list[str]
        SELFIES strings to tokenize using the provided vocabulary.

    Returns
    -------
    tuple[list[str], dict[str, int], dict[int, str]]
        Sorted vocabulary, symbol-to-index mapping, and inverse mapping.
    """
    unique_symbols = set()
    for selfie in selfies_list:
        unique_symbols.update(sf.split_selfies(selfie))
    unique_symbols = sorted(unique_symbols) + [EOS_TOKEN]  # EOS is learned; PAD stays separate.
    symbol_to_index = {sym: idx for idx, sym in enumerate(unique_symbols)}
    index_to_symbol = {idx: sym for sym, idx in symbol_to_index.items()}
    return unique_symbols, symbol_to_index, index_to_symbol


def encode_selfies(selfies_list, symbol_to_index):
    """Convert SELFIES strings to one-hot matrices of shape (vocab_size, seq_len).

    Parameters
    ----------
    selfies_list : list[str]
        SELFIES strings to tokenize using the provided vocabulary.
    symbol_to_index : dict[str, int]
        Mapping from SELFIES token strings to integer vocabulary indices.

    Returns
    -------
    list[numpy.ndarray]
        One-hot matrices of shape (vocabulary, sequence length), without padding.
    """
    vocab_size = len(symbol_to_index)
    one_hots = []
    for selfie in selfies_list:
        tokens = list(sf.split_selfies(selfie)) + [EOS_TOKEN]
        one_hot = np.zeros((vocab_size, len(tokens)), dtype=int)
        for i, token in enumerate(tokens):
            if token in symbol_to_index:
                one_hot[symbol_to_index[token], i] = 1
        one_hots.append(one_hot)
    return one_hots


def decode_one_hot(one_hot_matrix, index_to_symbol):
    """Convert a one-hot matrix (vocab_size, seq_len) back to a SELFIES string.

    Parameters
    ----------
    one_hot_matrix : numpy.ndarray
        One-hot features with shape (vocabulary, sequence), as used by the legacy tokenizer.
    index_to_symbol : dict[int, str]
        Mapping from integer vocabulary indices to SELFIES token strings.

    Returns
    -------
    str
        SELFIES string obtained by taking the largest feature in each sequence column.
    """
    indices = np.argmax(one_hot_matrix, axis=0)
    return decode_indices(indices, index_to_symbol)


def encode_selfies_to_indices(selfies_list, symbol_to_index):
    """Convert SELFIES strings straight to a padded (N, max_seq_len) index tensor.

    Produces exactly the same output as encode_selfies() + build_index_tensor()
    (int16, padding value = vocab_size), but never builds the per-molecule
    one-hot matrices, so peak memory stays at the size of the final tensor.

    Parameters
    ----------
    selfies_list : list[str]
        SELFIES strings to tokenize using the provided vocabulary.
    symbol_to_index : dict[str, int]
        Mapping from SELFIES token strings to integer vocabulary indices.

    Returns
    -------
    tuple[torch.Tensor, int]
        Padded int16 matrix with shape (N, maximum sequence length), and its sequence
        length. Padding equals vocabulary size.

    Notes
    -----
    EOS is included in the vocabulary and loss. PAD equals vocabulary size and is ignored.
    """
    import torch

    vocab_size = len(symbol_to_index)
    if not selfies_list or vocab_size > np.iinfo(np.int16).max:
        raise ValueError("Expected nonempty SELFIES and a vocabulary that fits int16")
    eos_index = symbol_to_index[EOS_TOKEN]
    max_seq_len = max(sf.len_selfies(s) for s in selfies_list) + 1

    idx = np.full((len(selfies_list), max_seq_len), vocab_size, dtype=np.int16)
    for i, selfie in enumerate(selfies_list):
        tokens = [symbol_to_index[t] for t in sf.split_selfies(selfie)] + [eos_index]
        idx[i, : len(tokens)] = tokens

    return torch.from_numpy(idx), max_seq_len


def decode_indices(index_row, index_to_symbol):
    """Convert one row of the index tensor back to a SELFIES string (padding skipped).

    Parameters
    ----------
    index_row : array_like
        One sequence of integer token indices; entries at or above vocabulary size are
        skipped.
    index_to_symbol : dict[int, str]
        Mapping from integer vocabulary indices to SELFIES token strings.

    Returns
    -------
    str
        SELFIES tokens concatenated after skipping padding indices.
    """
    return decode_tokens(index_row, index_to_symbol)
