from dataclasses import dataclass

import regex

type Pair = tuple[int, int]

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

SPECIALS = [
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|endofprompt|>",
]


@dataclass
class Chunk:
    bytes: list[int]
    weight: int


def merge(tokens: list[int], pair: tuple[int, int], idx: int) -> list[int]:
    new_tokens: list[int] = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            new_tokens.append(idx)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens


def get_merges(chunks: list[Chunk], n_merges: int):
    merges: list[Pair] = []
    for i in range(n_merges):
        pair_counts: dict[Pair, int] = {}
        for chunk in chunks:
            for pair in zip(chunk.bytes, chunk.bytes[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + chunk.weight

        if not pair_counts:
            break
        max_pair = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))

        new_pair_idx = 256 + i
        merges.append(max_pair)

        for chunk in chunks:
            chunk.bytes = merge(chunk.bytes, max_pair, new_pair_idx)

    return merges


def train_from_chunks(chunk_count: dict[str, int], n_merges: int):
    chunks = [
        Chunk(list(chunk_bytes.encode("utf-8")), weight)
        for chunk_bytes, weight in chunk_count.items()
    ]
    return get_merges(chunks, n_merges)


class Tokenizer:
    """The reference implementation the C++ BPETokenizer is checked against.

    Same surface as BPETokenizer, minus the n_threads arguments: this one is
    single-threaded, and the split pattern and specials are given rather than
    hardcoded.
    """

    def __init__(
        self,
        merges: list[Pair],
        specials: list[str] = SPECIALS,
        split_regex: str = GPT4_SPLIT_PATTERN,
    ):
        self.merges = merges
        self.specials = specials
        self.split_pattern = regex.compile(split_regex)
        self.special_pattern = regex.compile(
            "(" + "|".join(regex.escape(k) for k in specials) + ")"
        )
        self.merge_table: dict[Pair, int] = {p: idx for idx, p in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for left, right in merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self.vocab.extend(special.encode("utf-8") for special in specials)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    def encode(self, text: str) -> list[int]:
        special_chunks = self.special_pattern.split(text) if self.specials else text
        ids: list[int] = []
        for part in special_chunks:
            if part in self.specials:
                ids.append(256 + len(self.merges) + self.specials.index(part))
                continue

            for text_chunk in self.split_pattern.findall(part):
                tokens = list(text_chunk.encode("utf-8"))
                while len(tokens) >= 2:
                    pairs = zip(tokens, tokens[1:])

                    pair = min(
                        pairs, key=lambda p: self.merge_table.get(p, float("inf"))
                    )
                    if pair not in self.merge_table:
                        break

                    tokens = merge(tokens, pair, 256 + self.merge_table[pair])

                ids.extend(tokens)
        return ids

    def decode_batch(self, batch: list[list[int]]) -> list[str]:
        return [self.decode(sequence) for sequence in batch]

    def decode(self, sequence: list[int]) -> str:
        return b"".join(self.vocab[token] for token in sequence).decode(
            "utf-8", errors="replace"
        )
