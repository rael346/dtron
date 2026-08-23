#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <queue>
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

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

using Token = uint32_t;
/// a (left, right) token pair packed into one key
using Pair = uint64_t;

struct Tokenizer {
  /// packed pair -> merge index; merge i produces token 256 + i
  std::unordered_map<Pair, uint32_t> merge_table;
  /// token id -> its bytes: the 256 single bytes, one entry per merge, then
  /// the special tokens
  std::vector<std::string> vocab;
};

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
  for (size_t i = 0; i < chunk.size() - 1; i++) {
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
  R"('(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}|[ ]?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)"

static constexpr ctll::fixed_string SPLIT_PATTERN{DTOK_SPLIT_PATTERN};
static constexpr std::string_view SPLIT_PATTERN_SRC{DTOK_SPLIT_PATTERN};

static constexpr std::array<std::string_view, 5> SPECIALS{
  "<|endoftext|>",
  "<|fim_prefix|>",
  "<|fim_middle|>",
  "<|fim_suffix|>",
  "<|endofprompt|>",
};

consteval size_t special_pattern_size() {
  // the '|' separators
  size_t size = SPECIALS.size() - 1;
  for (const auto special : SPECIALS) {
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

/// Applies the merges to a single chunk by repeatedly taking the
/// lowest-ranked adjacent pair.
///
/// Equivalent to the python encode, which instead walks every merge in index
/// order: merge i produces token 256+i, and a merge j can only combine tokens
/// that already existed when it ran, all below 256+j. So a pair containing
/// 256+i can only come from some j > i, meaning a merge never creates a pair
/// ranked lower than itself and both orders visit ranks increasing.
std::vector<Token> encode_chunk(
  std::string_view chunk,
  const std::unordered_map<Pair, uint32_t>& ranks
) {
  std::vector<Token> tokens;
  tokens.reserve(chunk.size());
  for (const unsigned char c : chunk) {
    tokens.push_back(static_cast<Token>(c));
  }

  while (tokens.size() >= 2) {
    uint32_t best_rank = UINT32_MAX;
    Pair best_pair = 0;
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
      const auto pair = make_pair(tokens[i], tokens[i + 1]);
      if (const auto it = ranks.find(pair);
          it != ranks.end() && it->second < best_rank) {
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
    for (size_t read_idx = 0; read_idx < tokens.size();) {
      if (read_idx + 1 < tokens.size() && tokens[read_idx] == left
          && tokens[read_idx + 1] == right) {
        tokens[write_idx] = new_token;
        read_idx += 2;
      } else {
        tokens[write_idx] = tokens[read_idx];
        read_idx += 1;
      }
      write_idx += 1;
    }
    tokens.resize(write_idx);
  }

  return tokens;
}

std::vector<Token> encode_one(
  const Tokenizer& self,
  std::string_view text,
  std::unordered_map<std::string_view, std::vector<Token>>& cache
) {
  const auto* base = reinterpret_cast<const char8_t*>(text.data());

  std::vector<Token> out;
  out.reserve(text.size() / 3 + 8);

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
      const std::string_view chunk = text.substr(offset, size);

      auto it = cache.find(chunk);
      if (it == cache.end()) {
        it = cache.emplace(chunk, encode_chunk(chunk, self.merge_table)).first;
      }
      out.insert(out.end(), it->second.begin(), it->second.end());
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
  const std::vector<std::string>& batch,
  int n_threads
) {
  if (n_threads < 1)
    throw std::invalid_argument("n_threads must be at least 1");

  if (batch.empty()) throw std::invalid_argument("text must be at least 1");

  if (self.merge_table.empty())
    throw std::invalid_argument("the tokenizer has no merges");

  std::vector<std::vector<Token>> out(batch.size());

  std::atomic<size_t> next{0};
  const auto run = [&] {
    std::unordered_map<std::string_view, std::vector<Token>> cache;
    for (size_t i = next.fetch_add(1); i < batch.size();
         i = next.fetch_add(1)) {
      out[i] = encode_one(self, batch[i], cache);
    }
  };

  {
    std::vector<std::jthread> pool;
    pool.reserve(n_threads - 1);
    for (int i = 1; i < n_threads; i++) {
      pool.emplace_back(run);
    }
    // the caller is the last worker, so n_threads is honoured exactly. pool
    // joins as it leaves this scope, which is what makes out safe to read below
    run();
  }

  return out;
}

std::vector<Token> encode(const Tokenizer& self, std::string_view text) {
  if (self.merge_table.empty())
    throw std::invalid_argument("the tokenizer has no merges");

  std::unordered_map<std::string_view, std::vector<Token>> cache;
  return encode_one(self, text, cache);
}

/// Returns the raw bytes of each sequence, which may be invalid utf-8 where a
/// sequence was sliced mid-character. The NB_MODULE below does the str
/// conversion.
std::vector<std::string> decode_batch(
  const Tokenizer& self,
  const std::vector<std::vector<Token>>& batch,
  int n_threads
) {
  if (n_threads < 1)
    throw std::invalid_argument("n_threads must be at least 1");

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
    pool.reserve(n_threads - 1);
    for (int i = 1; i < n_threads; i++) {
      pool.emplace_back(run);
    }
    run();
  }

  return out;
}

std::string decode(const Tokenizer& self, const std::vector<Token>& tokens) {
  std::string raw;
  raw.reserve(tokens.size() * 4);
  for (const Token token : tokens) {
    raw += self.vocab[token];
  }
  return raw;
}

void init_tokenizer(
  Tokenizer& self,
  const std::vector<std::pair<Token, Token>>& merges
) {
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
}

/// chunk -> how many times it occurred.
///
/// Keyed on u8string because that is what the split pattern matches in, so the
/// whole counting path stays in utf-8 and the bytes are reinterpreted just
/// once, where a row is handed to ctre. Deliberately a plain map: split chunks
/// are short enough to live in the small-string buffer, so a transparent-hash
/// map keyed by a view would save no allocation.
using ChunkCount = std::unordered_map<std::u8string, uint64_t>;

[[nodiscard]] std::optional<std::string>
count_chunks(const std::filesystem::path& path, ChunkCount& out) {
  carquet_error_t err = CARQUET_ERROR_INIT;

  carquet_reader_options_t opts;
  carquet_reader_options_init(&opts);
  opts.use_mmap = true;
  opts.verify_checksums = false;
  opts.num_threads = 1;

  carquet_reader_t* reader = carquet_reader_open(path.c_str(), &opts, &err);
  if (!reader) return "could not open " + path.string() + ": " + err.message;

  carquet_batch_reader_config_t cfg;
  carquet_batch_reader_config_init(&cfg);
  const char* const columns[] = {"text"};
  cfg.column_names = columns;
  cfg.num_column_names = 1;
  cfg.use_mmap = true;
  cfg.num_threads = 1;

  carquet_batch_reader_t* br = carquet_batch_reader_create(reader, &cfg, &err);
  if (!br) {
    carquet_reader_close(reader);
    return "could not batch read " + path.string() + ": " + err.message;
  }

  carquet_row_batch_t* batch = NULL;
  while (carquet_batch_reader_next(br, &batch) == CARQUET_OK && batch) {
    const void* data;
    const uint8_t* nulls;
    int64_t count;
    if (carquet_row_batch_column(batch, 0, &data, &nulls, &count)
        != CARQUET_OK) {
      carquet_row_batch_free(batch);
      carquet_batch_reader_free(br);
      carquet_reader_close(reader);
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

    carquet_row_batch_free(batch);
    batch = NULL;
  }

  carquet_batch_reader_free(br);
  carquet_reader_close(reader);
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
  std::pair<size_t, size_t> shards,
  size_t n_merges,
  int n_threads
) {
  if (n_threads < 1)
    throw std::invalid_argument("n_threads must be at least 1");

  const auto [first, last] = shards;
  if (first >= last)
    throw std::invalid_argument(
      "shards must be a non empty [first, last) range, got ["
      + std::to_string(first) + ", " + std::to_string(last) + ")"
    );

  namespace fs = std::filesystem;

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
      "__init__",
      [](Tokenizer* self, const std::vector<std::pair<Token, Token>>& merges) {
        new (self) Tokenizer();
        init_tokenizer(*self, merges);
      },
      "merges"_a,
      "Build a tokenizer from a well-formed merge list."
    )

    .def(
      "encode",
      &encode,
      "text"_a,
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode a single text, returning its tokens."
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
      "encode_batch",
      &encode_batch,
      "texts"_a,
      "n_threads"_a = 1,
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode a batch of texts, returning the tokens of each."
    )

    .def(
      "decode_batch",
      [](
        const Tokenizer& self,
        const std::vector<std::vector<Token>>& tokens,
        int n_threads
      ) {
        std::vector<std::string> raw;
        {
          nb::gil_scoped_release guard;
          raw = decode_batch(self, tokens, n_threads);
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
      "n_threads"_a = 1,
      "Decode a batch of token sequences. Bytes that are not valid utf-8 are"
      "replaced with U+FFFD as bytes.decode(\"utf-8\", errors=\"replace\") "
      "would."
    );
}
