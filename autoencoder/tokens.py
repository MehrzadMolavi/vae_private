"""Shared sequence endings and tokenizer metadata."""

EOS_TOKEN = "<EOS>"
TOKENIZER_VERSION = 2


def decode_tokens(indices, index_to_symbol):
    """Remove padding and stop at EOS; an unterminated new sequence is invalid."""
    tokens = []
    for index in indices:
        symbol = index_to_symbol.get(int(index))
        if symbol == EOS_TOKEN:
            return "".join(tokens)
        if symbol not in (None, "[nop]"):
            tokens.append(symbol)
    # Old vocabularies had no EOS, so keep their original decoding behavior.
    return "" if EOS_TOKEN in index_to_symbol.values() else "".join(tokens)


def tokenizer_metadata(symbols, size_s):
    """Keep token IDs and sequence dimensions together in saved artifacts."""
    symbols = list(symbols)
    return {
        "unique_symbols": symbols,
        "symbol_to_index": {symbol: i for i, symbol in enumerate(symbols)},
        "size_s": size_s,
        "size_v": len(symbols),
        "padding_index": len(symbols),  # PAD has no decoder output channel.
        "eos_index": symbols.index(EOS_TOKEN) if EOS_TOKEN in symbols else None,
        "tokenizer_version": TOKENIZER_VERSION if EOS_TOKEN in symbols else 1,
    }


def validate_tokenizer(tokenizer):
    """Reject conflicting vocabulary IDs or tokenizer versions."""
    expected = tokenizer_metadata(tokenizer["unique_symbols"], tokenizer["size_s"])
    if len(set(expected["unique_symbols"])) != expected["size_v"]:
        raise ValueError("Tokenizer symbols must be unique")
    for key, value in expected.items():
        if key in tokenizer and tokenizer[key] != value:
            raise ValueError(f"Incompatible tokenizer {key}; regenerate the representations")
