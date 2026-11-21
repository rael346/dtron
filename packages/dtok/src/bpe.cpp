#include "carquet/error.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <queue>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <carquet/carquet.h>
#include <ctre-unicode.hpp>
#include <nanobind/nanobind.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
namespace fs = std::filesystem;

/// signed to match torch, whose embedding layers only index with int32 or
/// int64. ids run 0 .. 256 + n_merges + SPECIALS.size(), so they are always
/// non negative and the packing below never sees the sign bit
using Token = int32_t;
/// a (left, right) token pair packed into one key
using Pair = uint64_t;

inline Pair make_pair(Token l, Token r) {
  return (static_cast<Pair>(l) << 32) | static_cast<Pair>(r);
}

inline Token get_left(Pair pair) { return static_cast<Token>(pair >> 32); }

inline Token get_right(Pair pair) {
  return static_cast<Token>(pair & 0xFFFFFFFFULL);
}

typedef struct chunk {
  std::vector<Token> tokens;
  uint64_t weight;
} Chunk;

typedef struct pairInfo {
  std::unordered_set<uint32_t> loc;
  // signed, avoid overflow error since we are subtracting the delta
  int64_t count = 0;
} PairInfo;

/// item in the priority queue for getting the max count pair
struct PairItem {
  // count from PairInfo
  int64_t count;
  Pair pair;
  // unique id to check for stale item
  uint64_t id;
};

// max heap, tie breaker by pair alphabetically
struct ComparePairItem {
  bool operator()(const PairItem& a, const PairItem& b) const {
    if (a.count != b.count) return a.count < b.count;
    if (a.pair != b.pair) return a.pair > b.pair;
    return a.id < b.id;
  }
};

using MaxHeap =
  std::priority_queue<PairItem, std::vector<PairItem>, ComparePairItem>;

// Pair max heap
typedef struct pairHeap {
  MaxHeap heap;
  // pair -> unique id
  // stores the current active pair in the heap
  // the id is to mark an item as stale when a pair
  // with new count is added
  std::unordered_map<Pair, uint64_t> pair_to_id;
  // pair that are stale in the heap
  std::unordered_set<uint64_t> stale_items;
  // unique id counter
  uint64_t id_counter = 0;
} PairHeap;

void heapInit(PairHeap& self, const std::unordered_map<Pair, PairInfo>& pairs) {
  std::vector<PairItem> items;
  items.reserve(pairs.size());
  self.pair_to_id.reserve(pairs.size());

  for (const auto& [pair, info] : pairs) {
    self.pair_to_id.emplace(pair, self.id_counter);
    items.emplace_back(info.count, pair, self.id_counter);
    self.id_counter += 1;
  }

  self.heap = MaxHeap(ComparePairItem(), std::move(items));
}

// when a pair already in the heap is pushed to the heap
// instead of removing the pair from the heap, mark the current
// pair in the heap as stale and add the new pair
void heapPush(PairHeap& self, Pair new_pair, int64_t count) {
  if (const auto it = self.pair_to_id.find(new_pair);
      it != self.pair_to_id.end()) {
    self.stale_items.insert(it->second);
    self.pair_to_id.erase(it);
  }

  if (count == 0) return;

  self.heap.emplace(count, new_pair, self.id_counter);
  self.pair_to_id.emplace(new_pair, self.id_counter);
  self.id_counter += 1;
}

std::optional<Pair> heapPop(PairHeap& self) {
  while (!self.heap.empty()) {
    const PairItem item = self.heap.top();
    self.heap.pop();

    if (const auto stale = self.stale_items.find(item.id);
        stale != self.stale_items.end()) {
      self.stale_items.erase(stale);
      continue;
    }

    self.pair_to_id.erase(item.pair);
    return item.pair;
  }

  return std::nullopt;
}

using Deltas = std::vector<std::pair<Pair, int64_t>>;

void bump(Deltas& deltas, Pair pair, int64_t amount) {
  // linear scan is a bit better than hash here since Deltas is usually small
  for (auto& entry : deltas) {
    if (entry.first == pair) {
      entry.second += amount;
      return;
    }
  }
  deltas.emplace_back(pair, amount);
}

/// Replaces every occurrence of max_pair in chunk with new_token and reports
/// how each neighbouring pair's count changed.
Deltas
merge_inplace(std::vector<Token>& chunk, Pair max_pair, Token new_token) {
  const Token max_l = get_left(max_pair);
  const Token max_r = get_right(max_pair);
  const size_t size = chunk.size();

  Deltas deltas;
  size_t read_idx = 0;
  size_t write_idx = 0;
  while (read_idx < size) {
    // when at chunk end or current pair is not replaced
    if (!(read_idx + 1 < size && chunk[read_idx] == max_l
          && chunk[read_idx + 1] == max_r)) {
      chunk[write_idx] = chunk[read_idx];
      read_idx += 1;
      write_idx += 1;
      continue;
    }

    chunk[write_idx] = new_token;
    read_idx += 2;
    write_idx += 1;

    // Consider abcd -> aXd (bc -> X)
    // aXd
    //   _ write_idx
    if (write_idx >= 2) {
      // ab
      bump(deltas, make_pair(chunk[write_idx - 2], max_l), -1);
      // aX
      bump(deltas, make_pair(chunk[write_idx - 2], new_token), 1);
    }

    // aXd
    //   _ read_idx
    if (read_idx < size) {
      // cd
      bump(deltas, make_pair(max_r, chunk[read_idx]), -1);
      // Xd
      bump(deltas, make_pair(new_token, chunk[read_idx]), 1);
    }
  }

  chunk.resize(write_idx);
  return deltas;
}

bool chunk_contains(const std::vector<Token>& chunk, Pair pair) {
  const Token l = get_left(pair);
  const Token r = get_right(pair);
  for (size_t i = 0; i + 1 < chunk.size(); i++) {
    if (chunk[i] == l && chunk[i + 1] == r) {
      return true;
    }
  }
  return false;
}

/// Takes the chunk list by value so the caller can hand over its only copy:
/// train_from_dataset builds one straight from its count table and has no
/// reason to keep the chunk strings alive through training.
std::vector<std::pair<Token, Token>>
train_from_chunk_list(std::vector<Chunk> chunks, size_t n_merges) {
  // get each pair count and which Chunk they are in
  std::unordered_map<Pair, PairInfo> pairs;
  pairs.reserve(chunks.size());
  for (size_t i = 0; i < chunks.size(); i++) {
    const auto& bytes = chunks[i].tokens;
    for (size_t j = 0; j + 1 < bytes.size(); ++j) {
      const Pair pair = make_pair(bytes[j], bytes[j + 1]);
      pairs[pair].count += chunks[i].weight;
      pairs[pair].loc.insert(i);
    }
  }

  PairHeap pair_heap;
  heapInit(pair_heap, pairs);
  std::vector<std::pair<Token, Token>> merges;
  merges.reserve(n_merges);

  // this set is mostly to accumulate deltas
  // to add to the heap instead of adding every
  // delta (which avoid bloating the heap)
  std::unordered_set<Pair> changed_pairs;
  for (size_t i = 0; i < n_merges; ++i) {
    const auto popped = heapPop(pair_heap);
    if (!popped) break;
    const Pair max_pair = *popped;

    merges.emplace_back(get_left(max_pair), get_right(max_pair));

    std::unordered_set<uint32_t> locations;
    if (const auto pair = pairs.find(max_pair); pair != pairs.end()) {
      locations = std::move(pair->second.loc);
      pairs.erase(pair);
    }

    changed_pairs.clear();
    for (const uint32_t chunk_idx : locations) {
      std::vector<Token>& chunk = chunks[chunk_idx].tokens;
      const int64_t chunk_weight = chunks[chunk_idx].weight;
      Deltas deltas =
        merge_inplace(chunk, max_pair, static_cast<Token>(256 + i));

      for (const auto& [delta, count] : deltas) {
        // the only time when a count is 0 is when a non-existing pair is
        // created and then deleted immediately after, which is when two
        // max_pair are next to each other. in this case there is no reason to
        // keep those pairs
        if (count == 0 || delta == max_pair) continue;

        changed_pairs.insert(delta);

        auto& info = pairs[delta];
        info.count += count * chunk_weight;

        if (count > 0) {
          info.loc.insert(chunk_idx);
          continue;
        }

        if (info.count == 0) {
          pairs.erase(delta);
          continue;
        }

        if (!chunk_contains(chunk, delta)) {
          info.loc.erase(chunk_idx);
        }
      }
    }

    for (const Pair pair : changed_pairs) {
      const auto it = pairs.find(pair);
      heapPush(pair_heap, pair, it == pairs.end() ? 0 : it->second.count);
    }
  }

  return merges;
}

std::vector<std::pair<Token, Token>> train_from_chunks(
  const std::unordered_map<std::string, uint64_t>& chunk_count,
  size_t n_merges
) {
  std::vector<Chunk> chunks;
  chunks.reserve(chunk_count.size());
  for (const auto& [text, weight] : chunk_count) {
    std::vector<Token> bytes;
    bytes.reserve(text.size());
    for (const unsigned char byte : text) {
      bytes.push_back(static_cast<Token>(byte));
    }
    chunks.emplace_back(std::move(bytes), weight);
  }
  return train_from_chunk_list(std::move(chunks), n_merges);
}

/// The GPT-4 split pattern. Two deviations from the python source in
/// test_bpe.py, both required and both behaviour preserving: the VERBOSE
/// comments and whitespace are stripped, and `'(?i:[sdmt]|ll|ve|re)` is
/// expanded by hand because CTRE's grammar has no rule for scoped `(?i:...)`
/// mode groups, only bare `(?i)` switches.
#define DTOK_SPLIT_PATTERN                                                     \
  R"('(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}|[ ]?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)"

static constexpr ctll::fixed_string SPLIT_PATTERN{DTOK_SPLIT_PATTERN};
static constexpr std::string_view SPLIT_PATTERN_SRC{DTOK_SPLIT_PATTERN};

static constexpr std::array<std::string_view, 11> SPECIALS{
  "<|eos|>",

  // finetune specific tokens
  "<|system_start|>", // user messages
  "<|system_end|>",
  "<|user_start|>", // user messages
  "<|user_end|>",
  "<|assistant_start|>", // assistant messages
  "<|assistant_end|>",
  "<|python_start|>", // assistant invokes python REPL tool
  "<|python_end|>",
  "<|output_start|>", // python REPL outputs back to assistant
  "<|output_end|>",
};

consteval size_t special_pattern_size() {
  // the '|' separators
  size_t size = SPECIALS.size() - 1;
  for (const auto special : SPECIALS) {
    // 2 is for the escape character "\"
    size += special.size() + 2;
  }
  return size;
}

consteval auto make_special_pattern() {
  std::array<char, special_pattern_size()> buf{};

  size_t i = 0;
  for (const auto special : SPECIALS) {
    if (i > 0) buf[i++] = '|';
    for (const char c : special) {
      if (c == '|') buf[i++] = '\\';
      buf[i++] = c;
    }
  }
  return ctll::fixed_string{buf};
}

static constexpr auto SPECIAL_PATTERN = make_special_pattern();

struct Tokenizer {
  /// packed pair -> merge index; merge i produces token 256 + i
  std::unordered_map<Pair, uint32_t> merge_table;
  /// token id -> its bytes: the 256 single bytes, one entry per merge, then
  /// the special tokens
  std::vector<std::string> vocab;
  /// token id -> how many bytes of source text it stands for, for the 256
  /// single bytes and the merges. The specials are left out, since they mark a
  /// boundary instead of standing for any of the text.
  std::vector<uint32_t> byte_len;
  int n_threads = 1;
};

/// Builds a tokenizer from a well-formed merge list, as the only owner of it.
/// n_threads is validated before the object exists, so a bad one leaves
/// nothing half built behind, as make_bfdloader does.
std::unique_ptr<Tokenizer> make_tokenizer(
  const std::vector<std::pair<Token, Token>>& merges,
  int n_threads
) {
  if (n_threads < 1)
    throw std::invalid_argument("n_threads must be at least 1");

  auto owned = std::make_unique<Tokenizer>();
  Tokenizer& self = *owned;
  self.n_threads = n_threads;

  self.merge_table.reserve(merges.size() * 2);
  for (uint32_t i = 0; i < merges.size(); i++) {
    self.merge_table.emplace(make_pair(merges[i].first, merges[i].second), i);
  }

  // 256 single bytes, one entry per merge, then the specials
  self.vocab.reserve(256 + merges.size() + SPECIALS.size());
  for (uint32_t i = 0; i < 256; i++) {
    self.vocab.emplace_back(1, static_cast<char>(i));
  }

  // merge i produces token 256 + i out of two tokens that already exist, so a
  // single forward pass has both halves available
  for (const auto& [l, r] : merges) {
    self.vocab.emplace_back(self.vocab[l] + self.vocab[r]);
  }

  for (const auto special : SPECIALS) {
    self.vocab.emplace_back(special);
  }

  // the same shape as the head of vocab, folded bottom-up the same way
  self.byte_len.reserve(256 + merges.size());
  self.byte_len.assign(256, 1);
  for (const auto& [l, r] : merges) {
    self.byte_len.push_back(self.byte_len[l] + self.byte_len[r]);
  }

  return owned;
}

/// Appends the tokens of chunk to out. The merges run in place on the tail of
/// out, so encoding a whole text needs no vector per chunk.
void _encode_chunk(
  const Tokenizer& self,
  std::string_view chunk,
  std::vector<Token>& out
) {
  const size_t start = out.size();
  for (const unsigned char c : chunk) {
    out.push_back(static_cast<Token>(c));
  }

  // the merges below only ever shrink the tail, so out does not move again and
  // every index stays relative to start
  size_t size = out.size() - start;
  while (size >= 2) {
    uint32_t best_rank = UINT32_MAX;
    Pair best_pair = 0;
    for (size_t i = 0; i + 1 < size; i++) {
      const auto pair = make_pair(out[start + i], out[start + i + 1]);
      if (const auto it = self.merge_table.find(pair);
          it != self.merge_table.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pair = pair;
      }
    }

    if (best_rank == UINT32_MAX) break;

    // merge every occurrence left to right, as merge_inplace does
    const Token left = get_left(best_pair);
    const Token right = get_right(best_pair);
    const Token new_token = static_cast<Token>(256 + best_rank);

    size_t write_idx = 0;
    for (size_t read_idx = 0; read_idx < size;) {
      if (read_idx + 1 < size && out[start + read_idx] == left
          && out[start + read_idx + 1] == right) {
        out[start + write_idx] = new_token;
        read_idx += 2;
      } else {
        out[start + write_idx] = out[start + read_idx];
        read_idx += 1;
      }
      write_idx += 1;
    }
    size = write_idx;
  }

  out.resize(start + size);
}

/// Encodes text with the specials left as ordinary text, so `<|eos|>` comes
/// back as the bytes that spell it rather than as its token id. This is the
/// pretraining path, where the specials are inserted by the caller.
std::vector<Token>
encode_no_special(const Tokenizer& self, std::string_view text) {
  const auto* base = reinterpret_cast<const char8_t*>(text.data());

  std::vector<Token> out;
  out.reserve(text.size() / 4);

  const std::u8string_view u8_text(base, text.size());
  for (const auto match : ctre::search_all<SPLIT_PATTERN>(u8_text)) {
    // utf8_iterator converts back to the byte pointer it is built on, so the
    // match maps straight onto a view of the original utf-8 bytes
    const size_t offset = static_cast<size_t>(match.begin() - base);
    const size_t size = static_cast<size_t>(match.end() - match.begin());
    _encode_chunk(self, text.substr(offset, size), out);
  }

  return out;
}

std::vector<Token> encode(const Tokenizer& self, std::string_view text) {
  const auto* base = reinterpret_cast<const char8_t*>(text.data());

  std::vector<Token> out;
  out.reserve(text.size() / 4);

  size_t pos = 0;
  while (true) {
    const std::u8string_view rest(base + pos, text.size() - pos);
    const auto special = ctre::search<SPECIAL_PATTERN>(rest);
    const size_t segment_end =
      special ? static_cast<size_t>(special.begin() - base) : text.size();

    const std::u8string_view segment(base + pos, segment_end - pos);
    for (const auto match : ctre::search_all<SPLIT_PATTERN>(segment)) {
      // utf8_iterator converts back to the byte pointer it is built on, so the
      // match maps straight onto a view of the original utf-8 bytes
      const size_t offset = static_cast<size_t>(match.begin() - base);
      const size_t size = static_cast<size_t>(match.end() - match.begin());
      _encode_chunk(self, text.substr(offset, size), out);
    }

    if (!special) break;

    const size_t offset = static_cast<size_t>(special.begin() - base);
    const size_t size = static_cast<size_t>(special.end() - special.begin());
    const std::string_view matched = text.substr(offset, size);
    for (size_t i = 0; i < SPECIALS.size(); i++) {
      if (SPECIALS[i] == matched) {
        out.push_back(static_cast<Token>(256 + self.merge_table.size() + i));
        break;
      }
    }

    pos = static_cast<size_t>(special.end() - base);
  }

  return out;
}

std::vector<std::vector<Token>> encode_batch(
  const Tokenizer& self,
  const std::vector<std::string_view>& batch,
  bool no_special
) {
  if (batch.empty())
    throw std::invalid_argument("batch must have at least 1 text");

  const auto encode_one = no_special ? &encode_no_special : &encode;

  // sized up front, so every worker writes its own element and nothing resizes
  std::vector<std::vector<Token>> out(batch.size());

  std::atomic<size_t> next{0};
  const auto run = [&] {
    for (size_t i = next.fetch_add(1); i < batch.size();
         i = next.fetch_add(1)) {
      out[i] = encode_one(self, batch[i]);
    }
  };

  {
    std::vector<std::jthread> pool;
    pool.reserve(self.n_threads - 1);
    for (int i = 1; i < self.n_threads; i++) {
      pool.emplace_back(run);
    }
    // the caller is the last worker, so n_threads is honoured exactly. pool
    // joins as it leaves this scope, which is what makes out safe to return
    run();
  }

  return out;
}

/// (tokens written, bytes of the input tokens, bytes of the target tokens)
///
/// The bytes are those of the tokens a packed row takes the sequence as: the
/// target drops the first token, which nothing predicts, and when the sequence
/// fills out the input drops the last, which is only ever the final target.
using CappedSize = std::tuple<size_t, size_t, size_t>;

/// Encodes text into out, stopping as soon as out is full. With special, text
/// that spells a special token is encoded as its token id, as encode does;
/// otherwise it is left as ordinary bytes, as encode_no_special does. The
/// specials stand for none of the text, so they add no bytes.
/// scratch belongs to the caller, so a whole batch allocates once per worker
/// rather than once per chunk.
CappedSize encode_capped(
  const Tokenizer& self,
  std::string_view text,
  std::span<Token> out,
  std::vector<Token>& scratch,
  bool special
) {
  const auto* base = reinterpret_cast<const char8_t*>(text.data());

  size_t written = 0;
  const auto encode_segment = [&](std::u8string_view segment) {
    for (const auto match : ctre::search_all<SPLIT_PATTERN>(segment)) {
      if (written == out.size()) break;

      // utf8_iterator converts back to the byte pointer it is built on, so the
      // match maps straight onto a view of the original utf-8 bytes
      const size_t offset = static_cast<size_t>(match.begin() - base);
      const size_t size = static_cast<size_t>(match.end() - match.begin());

      scratch.clear();
      _encode_chunk(self, text.substr(offset, size), scratch);

      const size_t take = std::min(scratch.size(), out.size() - written);
      std::copy_n(scratch.begin(), take, out.begin() + written);
      written += take;
    }
  };

  if (!special) {
    encode_segment(std::u8string_view(base, text.size()));
  } else {
    size_t pos = 0;
    while (written < out.size()) {
      const std::u8string_view rest(base + pos, text.size() - pos);
      const auto match = ctre::search<SPECIAL_PATTERN>(rest);
      const size_t segment_end =
        match ? static_cast<size_t>(match.begin() - base) : text.size();
      encode_segment(std::u8string_view(base + pos, segment_end - pos));

      if (!match || written == out.size()) break;

      const size_t offset = static_cast<size_t>(match.begin() - base);
      const size_t size = static_cast<size_t>(match.end() - match.begin());
      const std::string_view matched = text.substr(offset, size);
      for (size_t i = 0; i < SPECIALS.size(); i++) {
        if (SPECIALS[i] == matched) {
          out[written++] =
            static_cast<Token>(256 + self.merge_table.size() + i);
          break;
        }
      }

      pos = static_cast<size_t>(match.end() - base);
    }
  }

  if (written == 0) return {0, 0, 0};

  // the specials sit past the end of byte_len
  const auto byte_len = [&](Token token) -> size_t {
    return static_cast<size_t>(token) < self.byte_len.size()
           ? self.byte_len[token]
           : 0;
  };

  size_t n_bytes = 0;
  for (size_t i = 0; i < written; i++) {
    n_bytes += byte_len(out[i]);
  }

  const size_t last = written == out.size() ? byte_len(out[written - 1]) : 0;
  return {written, n_bytes - last, n_bytes - byte_len(out[0])};
}

/// Encodes batch[i] into row i of out, cut off at the row length, and returns
/// the CappedSize of each row. Rows past the batch are left as they are.
/// special is passed on to encode_capped.
/// out holds the rows back to back, cap tokens each.
std::vector<CappedSize> encode_batch_capped(
  const Tokenizer& self,
  std::span<const std::string_view> batch,
  std::span<Token> tokens,
  size_t cap,
  bool special
) {
  std::vector<CappedSize> sizes(batch.size());

  std::atomic<size_t> next{0};
  const auto run = [&] {
    std::vector<Token> scratch;
    for (size_t i = next.fetch_add(1); i < batch.size();
         i = next.fetch_add(1)) {
      sizes[i] = encode_capped(
        self, batch[i], tokens.subspan(i * cap, cap), scratch, special
      );
    }
  };

  {
    std::vector<std::jthread> pool;
    pool.reserve(self.n_threads - 1);
    for (int i = 1; i < self.n_threads; i++) {
      pool.emplace_back(run);
    }
    run();
  }

  return sizes;
}

/// The 256 bytes, the merges and the specials; the loader pads with this id.
size_t get_vocab_size(const Tokenizer& self) { return self.vocab.size(); }

Token get_special_token(const Tokenizer& self, std::string_view special) {
  for (size_t i = 0; i < SPECIALS.size(); i++) {
    if (SPECIALS[i] == special) {
      return static_cast<Token>(256 + self.merge_table.size() + i);
    }
  }
  throw std::invalid_argument(
    std::format("{} is not a special token", special)
  );
}

std::string decode(const Tokenizer& self, const std::vector<Token>& tokens) {
  std::string raw;
  raw.reserve(tokens.size() * 4);
  for (const Token token : tokens) {
    raw += self.vocab[token];
  }
  return raw;
}

/// Returns the raw bytes of each sequence, which may be invalid utf-8 where a
/// sequence was sliced mid-character. The NB_MODULE below does the str
/// conversion.
std::vector<std::string> decode_batch(
  const Tokenizer& self,
  const std::vector<std::vector<Token>>& batch
) {
  if (batch.empty()) throw std::invalid_argument("tokens must be at least 1");

  std::vector<std::string> out(batch.size());

  std::atomic<size_t> next{0};
  const auto run = [&] {
    for (size_t i = next.fetch_add(1); i < batch.size();
         i = next.fetch_add(1)) {
      // the specials sit at the tail of the vocab, so they need no special
      // case here; this is one flat lookup per token
      std::string& raw = out[i];
      raw.reserve(batch[i].size() * 4);
      for (const Token token : batch[i]) {
        raw += self.vocab[token];
      }
    }
  };

  {
    std::vector<std::jthread> pool;
    pool.reserve(self.n_threads - 1);
    for (int i = 1; i < self.n_threads; i++) {
      pool.emplace_back(run);
    }
    run();
  }

  return out;
}

struct CarquetReaderClose {
  void operator()(carquet_reader_t* reader) const {
    carquet_reader_close(reader);
  }
};

struct CarquetBatchReaderFree {
  void operator()(carquet_batch_reader_t* batch_reader) const {
    carquet_batch_reader_free(batch_reader);
  }
};

struct CarquetRowBatchFree {
  void operator()(carquet_row_batch_t* batch) const {
    carquet_row_batch_free(batch);
  }
};

/// A batch reader borrows the reader it was created from, so wherever both are
/// held the reader is declared first and therefore destroyed last.
using ReaderPtr = std::unique_ptr<carquet_reader_t, CarquetReaderClose>;
using BatchReaderPtr =
  std::unique_ptr<carquet_batch_reader_t, CarquetBatchReaderFree>;
/// A row batch owns the bytes its columns point at, so it has to outlive every
/// view taken out of it.
using RowBatchPtr = std::unique_ptr<carquet_row_batch_t, CarquetRowBatchFree>;

/// chunk -> how many times it occurred.
///
/// Keyed on u8string because that is what the split pattern matches in, so the
/// whole counting path stays in utf-8 and the bytes are reinterpreted just
/// once, where a row is handed to ctre. Deliberately a plain map: split chunks
/// are short enough to live in the small-string buffer, so a transparent-hash
/// map keyed by a view would save no allocation.
using ChunkCount = std::unordered_map<std::u8string, uint64_t>;

[[nodiscard]] std::optional<std::string>
count_chunks(const fs::path& path, ChunkCount& out) {
  carquet_error_t err = CARQUET_ERROR_INIT;

  carquet_reader_options_t opts;
  carquet_reader_options_init(&opts);
  opts.use_mmap = true;
  opts.verify_checksums = false;
  opts.num_threads = 1;

  ReaderPtr reader(carquet_reader_open(path.c_str(), &opts, &err));
  if (!reader) return "could not open " + path.string() + ": " + err.message;

  carquet_batch_reader_config_t cfg;
  carquet_batch_reader_config_init(&cfg);
  const char* const columns[] = {"text"};
  cfg.column_names = columns;
  cfg.num_column_names = 1;
  cfg.use_mmap = true;
  cfg.num_threads = 1;

  BatchReaderPtr br(carquet_batch_reader_create(reader.get(), &cfg, &err));
  if (!br) return "could not batch read " + path.string() + ": " + err.message;

  carquet_row_batch_t* next = nullptr;
  while (carquet_batch_reader_next(br.get(), &next) == CARQUET_OK && next) {
    const RowBatchPtr batch(std::exchange(next, nullptr));

    const void* data;
    const uint8_t* nulls;
    int64_t count;
    if (carquet_row_batch_column(batch.get(), 0, &data, &nulls, &count)
        != CARQUET_OK) {
      return "could not read the `text` column of " + path.string();
    }

    const auto* texts = static_cast<const carquet_byte_array_t*>(data);
    for (int64_t i = 0; i < count; i++) {
      // skips nulls and empty rows
      if (texts[i].length == 0) continue;

      // carquet hands out uint8_t,
      // and ctre only walks utf-8 through a u8string_view
      const std::u8string_view row(
        reinterpret_cast<const char8_t*>(texts[i].data),
        static_cast<size_t>(texts[i].length)
      );

      for (const auto match : ctre::search_all<SPLIT_PATTERN>(row)) {
        out.try_emplace(std::u8string(match), 0).first->second += 1;
      }
    }
  }

  return std::nullopt;
}

/// Builds the chunk -> count table from the shards of dataset_path, then trains
/// on it. shards is a half open [first, last) range of indices, each naming a
/// file `shard_{index:05}.parquet` that must have a `text` column.
///
/// Reading and splitting are spread over n_threads workers, one file per unit
/// of work; the result does not depend on n_threads.
std::vector<std::pair<Token, Token>> train_from_dataset(
  const std::string& dataset_path,
  std::pair<size_t, size_t> shard_range,
  size_t n_merges,
  int n_threads
) {
  const auto [first, last] = shard_range;
  if (first >= last)
    throw std::invalid_argument(
      "shards must be a non empty [first, last) range, got ["
      + std::to_string(first) + ", " + std::to_string(last) + ")"
    );

  std::error_code code;
  if (!fs::is_directory(dataset_path, code))
    throw std::invalid_argument(dataset_path + " is not a directory");

  std::vector<fs::path> files;
  files.reserve(last - first);
  for (size_t i = first; i < last; i++) {
    fs::path shard =
      fs::path(dataset_path) / std::format("shard_{:05}.parquet", i);
    if (!fs::is_regular_file(shard, code))
      throw std::invalid_argument(shard.string() + " is not a file");
    files.push_back(std::move(shard));
  }

  std::vector<ChunkCount> counts(n_threads);
  std::atomic<size_t> next{0};
  std::atomic<bool> stop{false};
  std::vector<std::optional<std::string>> errors(n_threads);

  const auto run = [&](ChunkCount& out, std::optional<std::string>& error) {
    for (size_t i = next.fetch_add(1); i < files.size();
         i = next.fetch_add(1)) {
      if (stop.load(std::memory_order_relaxed)) break;

      if (auto failure = count_chunks(files[i], out)) {
        error = std::move(failure);
        stop.store(true, std::memory_order_relaxed);
        break;
      }
    }
  };

  {
    std::vector<std::jthread> pool;
    pool.reserve(n_threads - 1);
    for (int i = 1; i < n_threads; i++) {
      pool.emplace_back(run, std::ref(counts[i]), std::ref(errors[i]));
    }
    run(counts[0], errors[0]);
  }

  std::vector<std::string> failed;
  for (auto& error : errors) {
    if (error) failed.push_back(std::move(*error));
  }

  if (!failed.empty()) {
    std::ranges::sort(failed);
    std::string report =
      std::format("{} shard(s) could not be counted:", failed.size());
    for (const auto& message : failed) {
      report += "\n  " + message;
    }
    throw std::runtime_error(report);
  }

  // merge all local ChunkCount into the first one
  ChunkCount& merged_count = counts[0];
  for (size_t i = 1; i < counts.size(); i++) {
    for (const auto& [chunk, count] : counts[i]) {
      merged_count[chunk] += count;
    }
    // deallocate the map early
    counts[i] = ChunkCount();
  }

  // Convert string into tokens for training
  std::vector<Chunk> chunks;
  chunks.reserve(merged_count.size());
  for (const auto& [chunk, count] : merged_count) {
    std::vector<Token> bytes;
    bytes.reserve(chunk.size());
    for (const char8_t byte : chunk) {
      bytes.push_back(static_cast<Token>(byte));
    }
    chunks.emplace_back(std::move(bytes), count);
  }
  // deallocate the map early
  merged_count = ChunkCount();

  return train_from_chunk_list(std::move(chunks), n_merges);
}

NB_MODULE(bpe, m) {
  m.attr("SPLIT_PATTERN") = SPLIT_PATTERN_SRC;

  m.attr("SPECIALS") = std::apply(
    [](const auto... specials) { return nb::make_tuple(specials...); }, SPECIALS
  );

  m.def(
    "train_from_chunks",
    &train_from_chunks,
    "chunk_count"_a,
    "n_merges"_a,
    nb::call_guard<nb::gil_scoped_release>(),
    "Train a tokenizer from a chunk -> weight table."
  );

  m.def(
    "train_from_dataset",
    &train_from_dataset,
    "dataset_path"_a,
    "shard_range"_a,
    "n_merges"_a,
    "n_threads"_a = 1,
    nb::call_guard<nb::gil_scoped_release>(),
    "Train a tokenizer from the shards of dataset_path."
  );

  nb::class_<Tokenizer>(m, "Tokenizer")
    .def(
      nb::new_(&make_tokenizer),
      "merges"_a,
      "n_threads"_a = 1,
      "Build a tokenizer from a well-formed merge list. n_threads is how many "
      "workers every batched call on it spreads itself over."
    )

    .def(
      "encode",
      &encode,
      "text"_a,
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode a single text, returning its tokens."
    )

    .def(
      "encode_batch",
      &encode_batch,
      // forced to be list instead of sequence
      // mostly for string_view to work correctly in nanobind
      nb::sig(
        "def encode_batch(self, batch: list[str], "
        "no_special: bool = False) -> list[list[int]]"
      ),
      "batch"_a,
      "no_special"_a = false,
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode a batch of texts, returning the tokens of each. With "
      "no_special, text that spells a special token is encoded as ordinary "
      "bytes rather than as its token id."
    )

    .def(
      "encode_batch_capped",
      [](
        const Tokenizer& self,
        const std::vector<std::string_view>& batch,
        nb::ndarray<Token, nb::ndim<2>, nb::device::cpu, nb::c_contig> out,
        bool special
      ) {
        return encode_batch_capped(
          self, batch, std::span(out.data(), out.size()), out.shape(1), special
        );
      },
      nb::sig(
        "def encode_batch_capped(self, batch: list[str], out: torch.Tensor, "
        "special: bool = False) -> list[tuple[int, int, int]]"
      ),
      "batch"_a,
      "out"_a,
      "special"_a = false,
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode batch[i] into row i of out, an int32 tensor of at least "
      "len(batch) rows, cut off at the row length. Returns the (tokens, "
      "input bytes, target bytes) of each row, the bytes being those a packed "
      "row stands for: the target drops the first token, and a full row's "
      "input drops the last. The rest of a row is left as it was. With "
      "special, text that spells a special token is encoded as its token id, "
      "which adds no bytes; otherwise it is encoded as ordinary bytes."
    )

    .def(
      "get_vocab_size",
      &get_vocab_size,
      "How many token ids there are: the 256 bytes, one per merge, then the "
      "specials."
    )

    .def(
      "get_special_token",
      &get_special_token,
      "special"_a,
      "The token id of special, one of SPECIALS."
    )

    .def(
      "decode",
      [](const Tokenizer& self, const std::vector<Token>& tokens) {
        std::string raw;
        {
          nb::gil_scoped_release guard;
          raw = decode(self, tokens);
        }

        // see decode_batch below for why the decoding is done here
        return nb::steal<nb::str>(
          PyUnicode_DecodeUTF8(raw.data(), raw.size(), "replace")
        );
      },
      "tokens"_a,
      "Decode a single token sequence. Bytes that are not valid utf-8 are "
      "replaced with U+FFFD as bytes.decode(\"utf-8\", errors=\"replace\") "
      "would."
    )

    .def(
      "decode_batch",
      [](const Tokenizer& self, const std::vector<std::vector<Token>>& tokens) {
        std::vector<std::string> raw;
        {
          nb::gil_scoped_release guard;
          raw = decode_batch(self, tokens);
        }

        // a sequence can be sliced mid-character, so the bytes are not always
        // valid utf-8. this is the function bytes.decode(errors="replace")
        // itself dispatches to, which is cheaper and more faithful than
        // sanitising in C++ and then letting nanobind validate all over again.
        // vector<nb::str> rather than nb::list so the stub says list[str]
        std::vector<nb::str> out;
        out.reserve(raw.size());
        for (const auto& entry : raw) {
          out.push_back(
            nb::steal<nb::str>(
              PyUnicode_DecodeUTF8(entry.data(), entry.size(), "replace")
            )
          );
        }
        return out;
      },
      "tokens"_a,
      "Decode a batch of token sequences. Bytes that are not valid utf-8 are"
      "replaced with U+FFFD as bytes.decode(\"utf-8\", errors=\"replace\") "
      "would."
    );
}
