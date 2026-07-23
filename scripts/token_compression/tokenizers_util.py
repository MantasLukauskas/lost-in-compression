"""Uniform token counting across tiktoken and HF tokenizers."""

from functools import lru_cache

from config import TARGET_TOKENIZERS


@lru_cache(maxsize=None)
def _get(name: str):
    kind, ident = TARGET_TOKENIZERS[name]
    if kind == "tiktoken":
        import tiktoken

        return ("tiktoken", tiktoken.get_encoding(ident))
    from transformers import AutoTokenizer

    return ("hf", AutoTokenizer.from_pretrained(ident))


def count_tokens(text: str, tokenizer_name: str) -> int:
    kind, tok = _get(tokenizer_name)
    if kind == "tiktoken":
        return len(tok.encode(text))
    return len(tok.encode(text, add_special_tokens=False))
