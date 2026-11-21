import dataclasses
import pathlib
import typing

import dtok.bpe
import pyarrow.parquet as pq
import torch

# (dataset_idx, shard_idx, group_idx, row indices of the buffered docs)
ResumeState = tuple[int, int, int, list[int]]


@dataclasses.dataclass(frozen=True)
class Dataset:
    repo_id: str
    subset: str
    split: str
    shard_range: tuple[int, int]
    preprocess: typing.Callable[[dict[str, typing.Any]], str]
    # parse text that spells a special token as its token id, for the
    # finetune datasets whose preprocess writes the chat specials
    special: bool


@dataclasses.dataclass
class Doc:
    # the row within its row group the doc came from, for the resume state;
    # the buffer only ever holds one group, so this is enough
    row_idx: int = 0
    # the doc's tokens are arena[slot, :size], cut off at max_context_len + 1;
    # a size of 0 means the slot is free
    slot: int = 0
    size: int = 0
    # the bytes the doc's input and target tokens stand for once packed
    n_input_bytes: int = 0
    n_target_bytes: int = 0


@typing.final
class BFDLoader:
    """Best fit decreasing packing over the shard ranges of a list of
    datasets, one after the other, buffering one parquet row group at a time.
    """

    def __init__(
        self,
        dataset_path: str,
        tokenizer: dtok.bpe.Tokenizer,
        datasets: list[Dataset],
        n_batch: int,
        max_context_len: int,
    ):
        root = pathlib.Path(dataset_path)
        if not root.is_dir():
            raise ValueError(f"{dataset_path} is not a directory")
        if n_batch < 1:
            raise ValueError("n_batch must be at least 1")
        if max_context_len < 1:
            raise ValueError("max_context_len must be at least 1")

        if not datasets:
            raise ValueError("datasets must not be empty")

        self.dataset_path = root
        self.datasets = datasets
        # within a dataset every row group of every shard has the same number
        # of rows, so the buffer holds the largest group of any dataset
        buffer_cap = 0
        for dataset_idx, dataset in enumerate(datasets):
            first, last = dataset.shard_range
            if first >= last:
                raise ValueError(
                    f"shards must be a non empty [first, last) range, got [{first}, {last})"
                )
            for i in range(first, last):
                shard = self._shard_path(dataset_idx, i)
                if not shard.is_file():
                    raise ValueError(f"missing shard {shard}")

            metadata = pq.ParquetFile(self._shard_path(dataset_idx, first)).metadata
            if metadata.num_row_groups < 1 or metadata.row_group(0).num_rows < 1:
                raise ValueError(f"shard {first} of {dataset.repo_id} has no rows")
            buffer_cap = max(buffer_cap, metadata.row_group(0).num_rows)

        self.tokenizer = tokenizer
        self.n_batch = n_batch
        self.max_context_len = max_context_len

        self.eos = tokenizer.get_special_token("<|eos|>")
        self.pad = tokenizer.get_vocab_size()

        self.dataset_idx = 0
        self.shard_idx = datasets[0].shard_range[0]
        self.group_idx = 0
        self.buffer = [Doc() for _ in range(buffer_cap)]
        self.buffer_live_size = 0
        # a row of max_context_len + 1 tokens per buffered doc, which the
        # capped encode writes straight into
        self.arena = torch.empty(buffer_cap, max_context_len + 1, dtype=torch.int32)
        self.batch_cap: list[int] = [max_context_len for _ in range(n_batch)]
        self._open_shard()

    def _shard_path(self, dataset_idx: int, shard_idx: int) -> pathlib.Path:
        d = self.datasets[dataset_idx]
        return (
            self.dataset_path / d.repo_id / f"{d.subset}_{d.split}_{shard_idx}.parquet"
        )

    def _open_shard(self):
        self.file = pq.ParquetFile(self._shard_path(self.dataset_idx, self.shard_idx))

    def _read_group(self, group_idx: int) -> list[str]:
        preprocess = self.datasets[self.dataset_idx].preprocess
        rows = self.file.read_row_group(group_idx).to_pylist()
        return [preprocess(row) for row in rows]

    def _fill(self, rows: list[int], texts: list[str]):
        # every slot outside the batch is freed, and the dataset has no empty
        # rows, so the slots filled here are all the live documents there are
        special = self.datasets[self.dataset_idx].special
        sizes = (
            self.tokenizer.encode_batch_capped(texts, self.arena, special=special)
            if texts
            else []
        )

        # every slot is free, so each doc takes the arena row of its position
        for i, doc in enumerate(self.buffer):
            doc.row_idx = rows[i] if i < len(rows) else 0
            doc.slot = i
            doc.size, doc.n_input_bytes, doc.n_target_bytes = (
                sizes[i] if i < len(rows) else (0, 0, 0)
            )
        self.buffer_live_size = len(rows)

    def _refill(self) -> bool:
        if self.group_idx == self.file.num_row_groups:
            return False

        texts = self._read_group(self.group_idx)
        self._fill(list(range(len(texts))), texts)
        self.group_idx += 1
        # stable, so docs of equal length keep their dataset order; the free
        # slots land at the tail
        self.buffer.sort(key=lambda doc: doc.size, reverse=True)
        return True

    def _pack_batch(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        doc_ids: torch.Tensor,
        first_doc: int,
    ) -> tuple[int, int, int]:
        """One best fit pass, numbering the docs it places from first_doc.
        Returns how many it placed and the input and target bytes they add."""
        packed, input_bytes, target_bytes = 0, 0, 0
        for doc in self.buffer:
            if doc.size == 0:
                continue

            # a doc cut off at row_len + 1 tokens can never fit a row
            if doc.size > self.max_context_len:
                doc.row_idx, doc.size = 0, 0
                self.buffer_live_size -= 1
                continue

            # best fit: the row left with the least free space after the doc
            best, best_pad = None, None
            for i, cap in enumerate(self.batch_cap):
                if doc.size <= cap and (best_pad is None or cap - doc.size < best_pad):
                    best, best_pad = i, cap - doc.size

            # no row has the capacity, keep the doc for the next batch
            if best is None:
                continue

            # the doc predicts its own next token, and its end predicts eos
            at = self.max_context_len - self.batch_cap[best]
            end = at + doc.size
            tokens = self.arena[doc.slot, : doc.size]
            input[best, at:end] = tokens
            target[best, at : end - 1] = tokens[1:]
            target[best, end - 1] = self.eos
            doc_ids[best, at:end] = first_doc + packed

            self.batch_cap[best] -= doc.size

            packed += 1
            input_bytes += doc.n_input_bytes
            target_bytes += doc.n_target_bytes
            doc.row_idx, doc.size = 0, 0
            self.buffer_live_size -= 1

        return packed, input_bytes, target_bytes

    def next(
        self, input: torch.Tensor, target: torch.Tensor, doc_ids: torch.Tensor
    ) -> tuple[int, int, int]:
        """Pack one pass of n_batch rows into the tensors and return the (non
        padding tokens, bytes of those input tokens, bytes of those target
        tokens) of the batch. input is int32, target and doc_ids are int64."""
        for i in range(len(self.batch_cap)):
            self.batch_cap[i] = self.max_context_len

        packed, input_bytes, target_bytes = 0, 0, 0
        while True:
            if self.buffer_live_size == 0 and not self._refill():
                # the next shard, or the first shard of the next dataset
                if self.shard_idx + 1 < self.datasets[self.dataset_idx].shard_range[1]:
                    self.shard_idx += 1
                elif self.dataset_idx + 1 < len(self.datasets):
                    self.dataset_idx += 1
                    self.shard_idx = self.datasets[self.dataset_idx].shard_range[0]
                else:
                    # every range is spent: an all padding batch until a reset
                    break

                self._open_shard()
                self.group_idx = 0

                if packed > 0:
                    break
                continue

            n, n_input, n_target = self._pack_batch(input, target, doc_ids, packed)
            packed += n
            input_bytes += n_input
            target_bytes += n_target

            # leftovers mean the rows are as full as best fit can make them
            if self.buffer_live_size != 0:
                break

        n_tokens = 0
        for row, pad in enumerate(self.batch_cap):
            size = self.max_context_len - pad
            n_tokens += size

            input[row, size:] = self.pad
            target[row, size:] = self.pad
            doc_ids[row, size:] = -1

        return n_tokens, input_bytes, target_bytes

    def state(self) -> ResumeState:
        """The (dataset_idx, shard_idx, group_idx, buffered row indices) a
        loader needs to resume from right after the last pass."""
        rows = [doc.row_idx for doc in self.buffer if doc.size > 0]
        return self.dataset_idx, self.shard_idx, self.group_idx, rows

    def load_state(self, state: ResumeState):
        """Pick up exactly where the state was taken, dropping whatever the
        loader held before."""
        dataset_idx, shard_idx, group_idx, rows = state
        if not 0 <= dataset_idx < len(self.datasets):
            raise ValueError(
                f"the saved dataset {dataset_idx} is outside the "
                f"{len(self.datasets)} datasets"
            )
        first, last = self.datasets[dataset_idx].shard_range
        if not first <= shard_idx < last:
            raise ValueError(
                f"the saved shard {shard_idx} is outside the shard range "
                f"[{first}, {last})"
            )

        self.dataset_idx = dataset_idx
        self.shard_idx = shard_idx
        self.group_idx = group_idx
        self._open_shard()

        if self.group_idx > self.file.num_row_groups:
            raise ValueError(
                f"shard {self.shard_idx} has fewer than {self.group_idx} groups "
            )

        # the buffered rows come from the group before group_idx, the one the
        # buffer held when the state was taken
        texts: list[str] = []
        if rows:
            if self.group_idx == 0:
                raise ValueError("a state with buffered rows has a group_idx of 0")
            group = self._read_group(self.group_idx - 1)
            texts = [group[row] for row in rows]

        # the state was taken in buffer order, so no resort is needed
        self._fill(rows, texts)

    def reset(self):
        """Go back to the start of the first dataset."""
        self.load_state((0, self.datasets[0].shard_range[0], 0, []))
