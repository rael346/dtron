#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include "bpe.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(lib, m) {
  nb::class_<BPETokenizer>(m, "BPETokenizer")
    .def_static(
      "from_chunks",
      &bpe_from_chunks,
      "chunk_count"_a,
      "n_merges"_a,
      // arguments are cast before the guard takes effect, so releasing here is
      // safe and keeps the training loop off the GIL
      nb::call_guard<nb::gil_scoped_release>(),
      "Train a tokenizer from a chunk -> weight table."
    )

    .def_static(
      "from_merges",
      &bpe_from_merges,
      "merges"_a,
      "Build a tokenizer from an already trained merge list, which is assumed "
      "well formed."
    )

    .def(
      "get_merges",
      &bpe_get_merges,
      "The merges in order; merge i produces token 256 + i."
    )

    .def(
      "encode",
      &bpe_encode,
      "texts"_a,
      "n_threads"_a = 1,
      // without this the worker threads would serialise behind the GIL
      nb::call_guard<nb::gil_scoped_release>(),
      "Encode a batch of texts, returning the tokens of each. The split "
      "pattern and the special tokens are hardcoded. n_threads is the worker "
      "count, used as given; it must be at least 1."
    )

    .def(
      "decode",
      // not a call_guard: the str conversion below needs the GIL, so the
      // release is scoped by hand around the parallel section only
      [](
        const BPETokenizer& self,
        const std::vector<std::vector<Token>>& tokens,
        int n_threads
      ) {
        std::vector<std::string> raw;
        {
          nb::gil_scoped_release guard;
          raw = bpe_decode(self, tokens, n_threads);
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
      "Decode a batch of token sequences. Bytes that are not valid utf-8, "
      "which is what slicing a sequence mid-character produces, are replaced "
      "with U+FFFD as bytes.decode(\"utf-8\", errors=\"replace\") would."
    );
}
