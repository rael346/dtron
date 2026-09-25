import pathlib

import dtok.bpe


def main():
    # merges = dtok.bpe.train_from_dataset("./dataset", (0, 240), 2**16, 24)

    path = pathlib.Path("cache/merges.txt")
    # path.parent.mkdir(parents=True, exist_ok=True)
    # with open(path, "w") as f:
    #     for m in merges:
    #         f.write(f"{m[0]} {m[1]}\n")

    def read_merge(line: str):
        splits = line.split(" ")
        return (int(splits[0]), int(splits[1]))

    with open(path, "r") as f:
        merges = [read_merge(line) for line in f]

    lengths = dtok.bpe.encoded_count("./dataset", (0, 2), merges, 24)

    # one line per shard, the encoded length of each of its documents in row
    # order
    count_path = pathlib.Path("cache/doc_len.txt")
    with open(count_path, "w") as f:
        for shard in lengths:
            for l in shard:
                f.write(f"{l}\n")


if __name__ == "__main__":
    main()
