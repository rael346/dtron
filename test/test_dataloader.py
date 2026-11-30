import pathlib

import dtok.bpe
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import dtron.loader

# with no merges the tokenizer is byte level: every token id is the byte it
# stands for, so a doc is exactly as long as its text
MERGES: list[tuple[int, int]] = []

# fmt: off
SHARDS = [
    [
        "a" * 8, "b" * 6, "c" * 6, "d" * 4,
        "e" * 3, "f" * 2, "g" * 1, "h" * 2,
        "i" * 9, "j" * 7, "k" * 3, 
    ],
    [
        "l" * 1, "m" * 6, "n" * 12, "o" * 3, 
        "p" * 8, "q" * 5, 
    ],
    [
        "r" * 4 , "t" * 7, "u" * 1, "v" * 3, 
        "w" * 10,  "x" * 9, "y" * 5, "z" * 6,
    ],
]
# fmt: on

TEXT = lambda row: row["text"]

# the same docs as one dataset, or split over two at a shard boundary, pack
# into the same batches
SINGLE = [
    dtron.loader.Dataset("test/a", "default", "train", (0, len(SHARDS)), TEXT, False)
]
SPLIT = [
    dtron.loader.Dataset("test/a", "default", "train", (0, 2), TEXT, False),
    dtron.loader.Dataset("test/b", "default", "train", (2, len(SHARDS)), TEXT, False),
]
DATASETS = pytest.mark.parametrize("datasets", [SINGLE, SPLIT], ids=["single", "split"])

# with no merges the eos is the first id past the bytes
EOS = 256

BATCHES = [
    [["a" * 8], ["b" * 6, "f" * 2], ["c" * 6, "h" * 2], ["d" * 4, "e" * 3, "g"]],
    [["j" * 7], ["k" * 3], [], []],
    [["m" * 6, "l"], ["o" * 3, "q" * 5], ["p" * 8], []],
    [["t" * 7, "u"], ["r" * 4, "v" * 3], ["z" * 6], ["y" * 5]],
]


@pytest.fixture(scope="session")
def write_shards(tmp_path_factory: pytest.TempPathFactory):
    temp_dir = tmp_path_factory.mktemp("dataset")
    for repo_id in ["test/a", "test/b"]:
        repo_dir = temp_dir / repo_id
        repo_dir.mkdir(parents=True)

        for i, docs in enumerate(SHARDS):
            # the loader buffers one row group at a time
            pq.write_table(
                pa.table({"text": docs}),
                repo_dir / f"default_train_{i}.parquet",
                row_group_size=4,
            )

    return temp_dir


def expected_batch(
    rows: list[list[str]], T: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size = 256 + len(MERGES) + len(dtok.bpe.SPECIALS)

    input: list[list[int]] = []
    target: list[list[int]] = []
    doc_ids: list[list[int]] = []
    for docs in rows:
        row_input: list[int] = []
        row_target: list[int] = []
        row_ids: list[int] = []
        for doc in docs:
            doc_id = len(row_ids) and row_ids[-1] + 1
            for i, char in enumerate(doc):
                row_input.append(ord(char))
                row_target.append(ord(doc[i + 1]) if i + 1 < len(doc) else EOS)
                row_ids.append(doc_id)

        pad = T - len(row_input)
        input.append(row_input + [vocab_size] * pad)
        target.append(row_target + [vocab_size] * pad)
        # the tail no doc reached is marked with -1
        doc_ids.append(row_ids + [-1] * pad)

    return (
        torch.tensor(input, dtype=torch.int32),
        torch.tensor(target, dtype=torch.int64),
        torch.tensor(doc_ids, dtype=torch.int64),
    )


def assert_doc_ids(doc_ids: torch.Tensor, exp_ids: torch.Tensor):
    """The loader numbers docs across the batch in packing order, so compare
    the docs each id marks rather than the ids themselves."""
    real = doc_ids[doc_ids != -1]
    assert (doc_ids == -1).equal(exp_ids == -1)
    assert sorted(set(real.tolist())) == list(range(len(set(real.tolist()))))

    relabeled = torch.full_like(doc_ids, -1)
    for r, row in enumerate(doc_ids.tolist()):
        seen: dict[int, int] = {}
        for i, doc_id in enumerate(row):
            if doc_id != -1:
                relabeled[r, i] = seen.setdefault(doc_id, len(seen))
    torch.testing.assert_close(relabeled, exp_ids)
    # an id belongs to a single row
    rows_per_id = {
        (r, d) for r, row in enumerate(doc_ids.tolist()) for d in row if d != -1
    }
    assert len(rows_per_id) == len(set(real.tolist()))


@DATASETS
def test_bfdloader_batch(
    write_shards: pathlib.Path, datasets: list[dtron.loader.Dataset]
):
    B, T = len(BATCHES), 8
    loader = dtron.loader.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        datasets=datasets,
        n_batch=B,
        max_context_len=T,
    )

    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B, T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    # two epochs
    for i in range(len(BATCHES) * 2):
        if i == len(BATCHES):
            # the pass is spent, so every call is an all padding batch until a
            # reset starts over from the first shard
            for _ in range(2):
                assert loader.next(input, target, doc_ids) == (0, 0, 0)
                assert (doc_ids == -1).all()
            loader.reset()
            assert loader.state() == (0, 0, 0, [])

        n_tokens, n_input_bytes, n_target_bytes = loader.next(input, target, doc_ids)

        batch = BATCHES[i % B]
        # with no merges every token is one ascii byte, so the input bytes match the tokens.
        # the target drops each doc's first token and ends on a 0 byte eos
        exp_tokens = sum(len(doc) for row in batch for doc in row)
        n_docs = sum(len(row) for row in batch)
        assert (n_tokens, n_input_bytes) == (exp_tokens, exp_tokens)
        assert n_target_bytes == exp_tokens - n_docs

        exp_input, exp_target, exp_ids = expected_batch(batch, T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target, exp_target)


@DATASETS
@pytest.mark.parametrize("n_batch_stop", [1, 2, 3])
def test_bfdloader_resume(
    write_shards: pathlib.Path, n_batch_stop: int, datasets: list[dtron.loader.Dataset]
):
    B, T = len(BATCHES), 8
    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B, T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    loader = dtron.loader.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        datasets=datasets,
        n_batch=B,
        max_context_len=T,
    )

    for _ in range(n_batch_stop):
        loader.next(input, target, doc_ids)
    state = loader.state()

    resume_loader = dtron.loader.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        datasets=datasets,
        n_batch=B,
        max_context_len=T,
    )
    resume_loader.load_state(state)

    for i in range(n_batch_stop, len(BATCHES)):
        resume_loader.next(input, target, doc_ids)

        exp_input, exp_target, exp_ids = expected_batch(BATCHES[i], T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target, exp_target)


@DATASETS
def test_bfdloader_resume_spent(
    write_shards: pathlib.Path, datasets: list[dtron.loader.Dataset]
):
    """A state taken once the range is spent holds no buffered rows, but the
    groups already read still have to be skipped rather than read again."""
    B, T = len(BATCHES), 8
    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B, T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    def make_loader():
        return dtron.loader.BFDLoader(
            dataset_path=str(write_shards),
            tokenizer=dtok.bpe.Tokenizer(MERGES),
            datasets=datasets,
            n_batch=B,
            max_context_len=T,
        )

    loader = make_loader()
    for _ in range(len(BATCHES)):
        loader.next(input, target, doc_ids)
    state = loader.state()
    assert state[0] == len(datasets) - 1
    assert state[2] > 0 and state[3] == []

    resume_loader = make_loader()
    resume_loader.load_state(state)
    assert resume_loader.next(input, target, doc_ids) == (0, 0, 0)
    assert (doc_ids == -1).all()
