import pathlib

import dtok.bpe
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import regex
import torch

from . import bpe_naive

TEST_CORPUS = [
    r"""
Shipment & Transport-Sea, Air, Rail, Road, Pipeline
The mode of transportation is an important consideration when planning the shipment process. Besides the costs, the urgency of the shipment, the value of the goods being shipped as well as the size and weight of the goods need to be evaluated when determining the form of transportation.
""",
    r"""
Seaborne trade accounts for about 90% of the global trade, and as per UNCTAD, 1687 million tons (2015 estimate) were carried in around 177.6 million containers (2015 estimate) covering 998 billion ton-miles (2016 estimate).
Because of size or volume, there are several types of cargoes that cannot be or is economically unviable to move by other modes of transport than the sea.
Ocean freight is a less expensive method of shipping goods, but the drawback is a longer transit time. Another benefit for ocean freight is while size and weight may be an issue for air; it is not for ocean freight.
""",
    r"""
Ocean freight is used quite extensively for the movement of bulk commodities such as agri-products (wheat, maize, soya, etc.), coal, iron ore or for wet bulk products such as crude oil and petroleum. Also, larger, odd-shaped items including engines and propellers may move via this mode as well, depending on how sensitive the delivery time is.
Ocean freight is also a preferred mode of transport for the movement of high volume and heavy cargo such as minerals, metals, ores, steel coils, etc. which would be impossible to move by air freight.
""",
    r"""
Additionally, businesses are placing more of an emphasis on the environmental impact on shipping. An air freight service emits a higher amount of polluting gases with less space capacity compared to sea freight services which are considered a much greener transportation mode with a higher carrying capacity.
Key benefits of ocean freight include
""",
    r"""
- Suitable for wide range of products with long lead times
- Large volumes. A single, ultra-large container ship can carry +/-20,000 twenty-foot equivalent units (TEU)
- Most environmental friendly among all modes of transport
- Liner shipping is the most efficient mode of transport for goods
- Extensive coverage around the world
- Multiple carrier options for the shippers
""",
    r"""
Over the next 15 years, as the world GDP grows, there will be a demand for higher value goods. As per Boeing’s 2016 – 2017 world air cargo forecast, there will be a proportionate growth in the value per ton of total traded goods around the world.
To meet the demand for growth, world air cargo traffic is forecasted to grow an average 4.2 percent per year.
""",
    r"""
Air freight is a critical mode of transport. It serves markets and supply chains that demand speed. One of greatest examples goes back to 1997 when Apple began innovating on the nitty-gritty details of supply-chain management. Almost immediately upon Steve Jobs’ return. At the time, most computer manufacturers transported products by sea, a far cheaper option than air freight.
""",
    r"""
Steve Jobs took advantage of the benefit of air freight and used an innovative strategy. He paid $50 million to buy up all the available holiday air freight space to ensure that the company’s new, translucent blue iMacs would be widely available during Christmas season giving them a massive competitive advantage over their rivals. – “It was an ‘Oh s—’ moment,” recalls former HP supply chain chief Mike Fawkes.”
""",
    r"""
Other industries such as the automotive and retail industry also utilize air freight to achieve ‘just-in-time’ (JIT) inventory replenishment. JIT option allows stores, production lines to place order fulfillment based on demand as, and when required. It provides greater flexibility and reduces inventory and storage costs.
""",
    r"""
Also, perishable goods such as foods, flowers, and some pharmaceuticals also take advantage of shorter transit time. Another positive for air freight is that there’s less handling of cargo overall, so the likelihood of damage or theft is less likely when utilizing air.
But air freight also has its own disadvantages such as being one of the most expensive due to the requirement of speed and the fuel that is used.
It also has its size and weight limitations. Regulatory bodies limit what can and cannot be transported by air, and as such, oddly shaped or very large items may be more suitable for other modes of transport.
Key benefits of air freight include
""",
    r"""
- Quick transit
- Less handling of cargo
- Less documentation
- Reliable arrival and departures
- Enhanced level of security for your cargo
Another mode of transport which is also considered a ‘green’ option is rail. Trains burn less fuel per ton-mile than road vehicles and a train, which can have as many than 100 wagons, only needs one driver. There are, however, some additional costs which are incurred in a rail journey: at each end of the rail transit, a road delivery will be needed, and there will be a lift cost to transfer the container between the train and the road vehicle.
""",
    r"""
On average, longer journeys tend to be less expensive by rail, and shorter journeys are less costly by road. Where the point of cost neutrality comes is governed by many factors which are route and commodity specific, but in general, the point of cost neutrality can be expected to lie in the range of 130 to 150 miles.
In 2015, the first freight train carrying ISO freight containers from China arrived in the Port of Rotterdam in 18 days as against the normal 44 odd days by the sea.
This movement of containerized cargo by rail from China to logistics hubs in Europe such as in the Netherlands, UK is seen as a significant step in the development of trade between the two continents. It has encouraged multinationals such as Hewlett-Packard and Ricoh to use the route from Europe to China for their cargoes.
The Manager of European Transport at Ricoh notes that if one can set up an effective planning, rail is a relatively quick mode of transport taking only 20 days to China. In addition, the move by rail also has some advantages such as all containers being transported to the location in one go, while being environmentally friendly as a train releases far less CO2 than a plane.
""",
    r"""
Key benefits of rail freight include
- Reliable transit times and schedules
- Railroads are the most efficient form of land transportation. One train can haul the equivalent of over 400 trucks
- Fast and cost-effective deliveries over long distances. Typically over 500 miles
- Traditionally, rail has a strong safety record.
- Helps in alleviating road congestion, thus lowering emissions
Road freight is one of the most common of all modes of transportation. It is widely used in continents such as Europe, Africa, and North America. The single customs document process provides a seamless movement of goods even across various states and countries.
Road freight provides several advantages over other modes of transportation such as
- Quick and scheduled delivery
- Local, over border, long or short haul deliveries even in rural areas
- Flexible service
- Saving in Packing Cost compared to other modes
- Track and trace of cargo and truck
- Complete door-to-door service and it is one of the more economical means of transport.
However, truck transport is limited somewhat as to what it can carry by the size of the vehicles used and by size and weight restrictions. Another limitation is that it is affected by weather, road conditions and traffic.
""",
    r"""
Pipeline transport is the long-distance transportation of a liquid or gas through a system of pipes—a pipeline—typically to a market area for consumption. The latest data from 2014 gives a total of slightly less than 2,175,000 miles (3,500,000 km) of pipeline in 120 countries of the world. The United States had 65%, Russia had 8%, and Canada had 3%, thus 75% of all pipeline were in these three countries.
Pipeline and Gas Journal’s worldwide survey figures indicate that 118,623 miles (190,905 km) of pipelines are planned and under construction. Of these, 88,976 miles (143,193 km) represent projects in the planning and design phase; 29,647 miles (47,712 km) reflect pipelines in various stages of construction. Liquids and gases are transported in pipelines and any chemically stable substance can be sent through a pipeline. Pipelines exist for the transport of crude and refined petroleum, fuels – such as oil, natural gas and biofuels – and other fluids including sewage, slurry, water, beer, hot water or steam for shorter distances. Pipelines are useful for transporting water for drinking or irrigation over long distances when it needs to move over hills, or where canals or channels are poor choices due to considerations of evaporation, pollution, or environmental impact.
""",
]

TEST_CORPUS_SINGLE = r"\n".join(TEST_CORPUS)


def corpus_chunk_count() -> dict[str, int]:
    split_pattern = regex.compile(dtok.bpe.SPLIT_PATTERN)

    chunk_count: dict[str, int] = {}
    for chunk in split_pattern.findall(TEST_CORPUS_SINGLE):
        chunk_count[chunk] = 1 + chunk_count.get(chunk, 0)

    return chunk_count


@pytest.mark.parametrize("n_merges", [10, 100, 1000, 2000])
def test_bpe_train_cpp(n_merges: int):
    chunk_count = corpus_chunk_count()

    expected = bpe_naive.train_from_chunks(chunk_count, n_merges)
    actual = dtok.bpe.train_from_chunks(chunk_count, n_merges)

    assert [tuple(pair) for pair in actual] == [tuple(pair) for pair in expected]


@pytest.mark.parametrize("n_merges", [10, 100, 1000, 2000])
def test_bpe_encode_batch_cpp(n_merges: int):
    chunk_count = corpus_chunk_count()
    merges = bpe_naive.train_from_chunks(chunk_count, n_merges)
    naive_tok = bpe_naive.Tokenizer(merges, dtok.bpe.SPECIALS, dtok.bpe.SPLIT_PATTERN)

    expected = naive_tok.encode_batch(TEST_CORPUS)
    actual = dtok.bpe.Tokenizer(merges, 4).encode_batch(TEST_CORPUS)

    assert len(actual) == len(expected)
    for exp, act in zip(expected, actual):
        assert exp == act


@pytest.mark.parametrize("n_merges", [10, 100, 1000, 2000])
def test_bpe_encode_cpp(n_merges: int):
    chunk_count = corpus_chunk_count()
    merges = bpe_naive.train_from_chunks(chunk_count, n_merges)
    naive_tok = bpe_naive.Tokenizer(merges, dtok.bpe.SPECIALS, dtok.bpe.SPLIT_PATTERN)

    expected = naive_tok.encode(TEST_CORPUS_SINGLE)
    actual = dtok.bpe.Tokenizer(merges).encode(TEST_CORPUS_SINGLE)

    assert expected == actual


@pytest.mark.parametrize("n_merges", [10, 100, 1000, 2000])
def test_bpe_decode_batch_cpp(n_merges: int):
    chunk_count = corpus_chunk_count()
    merges = bpe_naive.train_from_chunks(chunk_count, n_merges)
    naive_tok = bpe_naive.Tokenizer(merges, dtok.bpe.SPECIALS, dtok.bpe.SPLIT_PATTERN)

    tokenizer = dtok.bpe.Tokenizer(merges, 4)
    tokens = naive_tok.encode_batch(TEST_CORPUS)

    assert tokenizer.decode_batch(tokens) == naive_tok.decode_batch(tokens)


@pytest.mark.parametrize("n_merges", [10, 100, 1000, 2000])
def test_bpe_decode_cpp(n_merges: int):
    chunk_count = corpus_chunk_count()
    merges = bpe_naive.train_from_chunks(chunk_count, n_merges)
    naive_tok = bpe_naive.Tokenizer(merges, dtok.bpe.SPECIALS, dtok.bpe.SPLIT_PATTERN)

    tokenizer = dtok.bpe.Tokenizer(merges)
    tokens = naive_tok.encode(TEST_CORPUS_SINGLE)

    assert tokenizer.decode(tokens) == naive_tok.decode(tokens)


@pytest.mark.parametrize("n_threads", [1, 4])
def test_bpe_batch_roundtrip(n_threads: int):
    chunk_count = corpus_chunk_count()
    merges = dtok.bpe.train_from_chunks(chunk_count, 500)
    tokenizer = dtok.bpe.Tokenizer(merges, n_threads)

    tokens = tokenizer.encode_batch(TEST_CORPUS)

    # the corpus is valid utf-8 and the split is lossless, so this is exact
    assert tokenizer.decode_batch(tokens) == TEST_CORPUS


def test_bpe_decode_replacement():
    """A character can straddle two tokens, so a truncated sequence decodes to
    invalid utf-8. Every prefix has to match what python replaces it with."""
    chunk_count = corpus_chunk_count()
    merges = bpe_naive.train_from_chunks(chunk_count, 200)

    naive_tok = bpe_naive.Tokenizer(merges, dtok.bpe.SPECIALS, dtok.bpe.SPLIT_PATTERN)
    tokenizer = dtok.bpe.Tokenizer(merges)

    tokens = naive_tok.encode("h\u00e9llo \u2013 w\u00f6rld \U0001f600")
    prefixes = [tokens[:i] for i in range(1, len(tokens) + 1)]

    assert tokenizer.decode_batch(prefixes) == naive_tok.decode_batch(prefixes)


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

# with no merges the eos is the first id past the bytes
EOS = 256

BATCHES = [
    [["a" * 8], ["b" * 6, "f" * 2], ["c" * 6, "h" * 2], ["d" * 4, "e" * 3, "g"]],
    [["j" * 7], ["k" * 3], [], []],
    [["m" * 6, "l"], ["o" * 3, "q" * 5], ["p" * 8], []],
    [["t" * 7, "u"], ["r" * 4, "v" * 3], ["z" * 6], ["y" * 5]],
]

# the same shards read with max_doc, where a doc longer than T is cut off at
# T + 1 tokens and takes a whole row instead of being dropped. those rows push
# the rest of the packing along, so a pass is one batch longer than above
BATCHES_MAX_DOC = [
    [["a" * 8], ["b" * 6, "f" * 2], ["c" * 6, "h" * 2], ["d" * 4, "e" * 3, "g"]],
    [["i" * 9], ["j" * 7], ["k" * 3], []],
    [["n" * 12], ["m" * 6, "l"], ["o" * 3, "q" * 5], ["p" * 8]],
    [["t" * 7, "u"], ["r" * 4, "v" * 3], ["w" * 10], ["x" * 9]],
    [["z" * 6], ["y" * 5], [], []],
]


@pytest.fixture(scope="session")
def write_shards(tmp_path_factory: pytest.TempPathFactory):
    temp_dir = tmp_path_factory.mktemp("dataset")

    for i, docs in enumerate(SHARDS):
        pq.write_table(pa.table({"text": docs}), temp_dir / f"shard_{i:05}.parquet")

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
            # a doc the loader cut off fills the row by itself: its T + 1'th
            # token is only the last target, so no eos is appended
            if len(doc) > T:
                row_input = [ord(char) for char in doc[:T]]
                row_target = [ord(char) for char in doc[1 : T + 1]]
                row_ids = [0] * T
                continue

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
    rows_per_id = {(r, d) for r, row in enumerate(doc_ids.tolist()) for d in row if d != -1}
    assert len(rows_per_id) == len(set(real.tolist()))


def test_bfdloader_batch(write_shards: pathlib.Path):
    B, T = len(BATCHES), 8
    loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
    )

    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B * T, dtype=torch.int64, device="cpu")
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
            assert loader.state() == (0, 0, [])

        n_tokens, n_input_bytes, n_target_bytes = loader.next(
            input, target, doc_ids
        )

        batch = BATCHES[i % B]
        # a doc cut off at T + 1 tokens only fills T of them; with no merges
        # every token is one ascii byte, so the input bytes match the tokens.
        # the target drops each doc's first token and ends on a 0 byte eos
        exp_tokens = sum(min(len(doc), T) for row in batch for doc in row)
        n_docs = sum(len(row) for row in batch)
        assert (n_tokens, n_input_bytes) == (exp_tokens, exp_tokens)
        assert n_target_bytes == exp_tokens - n_docs

        exp_input, exp_target, exp_ids = expected_batch(batch, T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target.view(B, T), exp_target)



def test_bfdloader_max_doc(write_shards: pathlib.Path):
    B, T = 4, 8
    loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
        max_doc=True,
    )

    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B * T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    # two epochs
    for i in range(len(BATCHES_MAX_DOC) * 2):
        if i == len(BATCHES_MAX_DOC):
            # the pass is spent, so every call is an all padding batch until a
            # reset starts over from the first shard
            for _ in range(2):
                assert loader.next(input, target, doc_ids) == (0, 0, 0)
                assert (doc_ids == -1).all()
            loader.reset()
            assert loader.state() == (0, 0, [])

        n_tokens, n_input_bytes, n_target_bytes = loader.next(
            input, target, doc_ids
        )

        batch = BATCHES_MAX_DOC[i % len(BATCHES_MAX_DOC)]
        exp_tokens = sum(min(len(doc), T) for row in batch for doc in row)
        # a doc that takes a whole row ends on a real token rather than the
        # eos, so its target covers a byte the shorter docs' targets do not
        n_docs = sum(len(row) for row in batch)
        n_cut = sum(len(doc) > T for row in batch for doc in row)
        assert (n_tokens, n_input_bytes) == (exp_tokens, exp_tokens)
        assert n_target_bytes == exp_tokens - n_docs + n_cut

        exp_input, exp_target, exp_ids = expected_batch(batch, T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target.view(B, T), exp_target)


@pytest.mark.parametrize("n_batch_stop", [1, 2, 3, 4])
def test_bfdloader_max_doc_resume(write_shards: pathlib.Path, n_batch_stop: int):
    B, T = 4, 8
    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B * T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    # stopping after the first batch leaves a cut off doc in the buffer, so the
    # rebuild has to cut it off again to give the same batch back
    loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
        max_doc=True,
    )
    for _ in range(n_batch_stop):
        loader.next(input, target, doc_ids)
    state = loader.state()

    resume_loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
        max_doc=True,
    )
    resume_loader.load_state(state)
    for i in range(n_batch_stop, len(BATCHES_MAX_DOC)):
        resume_loader.next(input, target, doc_ids)

        exp_input, exp_target, exp_ids = expected_batch(BATCHES_MAX_DOC[i], T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target.view(B, T), exp_target)


@pytest.mark.parametrize("n_batch_stop", [1, 2, 3])
def test_bfdloader_resume(write_shards: pathlib.Path, n_batch_stop: int):
    B, T = len(BATCHES), 8
    input = torch.empty(B, T, dtype=torch.int32, device="cpu")
    target = torch.empty(B * T, dtype=torch.int64, device="cpu")
    doc_ids = torch.empty(B, T, dtype=torch.int64, device="cpu")

    loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
    )

    for _ in range(n_batch_stop):
        loader.next(input, target, doc_ids)
    state = loader.state()

    resume_loader = dtok.bpe.BFDLoader(
        dataset_path=str(write_shards),
        tokenizer=dtok.bpe.Tokenizer(MERGES),
        shard_range=(0, len(SHARDS)),
        buffer_cap=4,
        n_batch=B,
        max_context_len=T,
    )
    resume_loader.load_state(state)

    for i in range(n_batch_stop, len(BATCHES)):
        resume_loader.next(input, target, doc_ids)

        exp_input, exp_target, exp_ids = expected_batch(BATCHES[i], T)
        assert_doc_ids(doc_ids, exp_ids)
        torch.testing.assert_close(input, exp_input)
        torch.testing.assert_close(target.view(B, T), exp_target)
