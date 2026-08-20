#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Token = uint32_t;
/// a (left, right) token pair packed into one key
using Pair = uint64_t;

std::vector<std::pair<Token, Token>> train_from_chunks(
  const std::unordered_map<std::string, uint64_t>& chunk_count,
  size_t n_merges
);

struct BPETokenizer {
  /// packed pair -> merge index; merge i produces token 256 + i
  std::unordered_map<Pair, uint32_t> merge_table;
  /// token id -> its bytes: the 256 single bytes, one entry per merge, then
  /// the special tokens
  std::vector<std::string> vocab;
};

/// The merge list is assumed well formed: merge i references only tokens below
/// 256 + i, and no pair repeats. Both hold for anything bpe_from_chunks
/// produced.
BPETokenizer
bpe_from_merges(const std::vector<std::pair<Token, Token>>& merges);

std::vector<std::pair<Token, Token>> bpe_get_merges(const BPETokenizer& self);

std::vector<std::vector<Token>> bpe_encode(
  const BPETokenizer& self,
  const std::vector<std::string>& texts,
  int n_threads
);

/// Returns the raw bytes of each sequence, which may be invalid utf-8 where a
/// sequence was sliced mid-character. lib.cpp does the str conversion.
std::vector<std::string> bpe_decode(
  const BPETokenizer& self,
  const std::vector<std::vector<Token>>& tokens,
  int n_threads
);
