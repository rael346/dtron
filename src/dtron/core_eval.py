import dataclasses
import json
import random
import typing

import dtok.bpe
import torch
import yaml


@dataclasses.dataclass
class BaseTask:
    label: str
    num_fewshot: int
    continuation_delimiter: str

    def _get_fewshots(self, exclude_idx: int, bound: int, rng: random.Random):
        fewshots = set[int]()
        while len(fewshots) < self.num_fewshot:
            num = rng.randrange(bound)
            if num != exclude_idx:
                fewshots.add(num)

        return fewshots

    def _item_rng(self, seed: int, idx: int):
        # one rng per item: its prompt is the same whatever subset or shard
        # it is evaluated in
        return random.Random(f"{seed}:{self.label}:{idx}")


@dataclasses.dataclass
class TaskSchema(BaseTask):
    @dataclasses.dataclass
    class Item:
        context_options: tuple[str, ...]
        continuation: str
        gold: int

    items: list[Item]
    n_options: int
    type: typing.Literal["schema"] = dataclasses.field(default="schema", init=False)

    def get_prompts(self, idx: int, rng: random.Random):
        fewshot_items = [
            self.items[i] for i in self._get_fewshots(idx, len(self.items), rng)
        ]
        fewshots = "".join(
            f"{item.context_options[item.gold]}{self.continuation_delimiter}{item.continuation}\n\n"
            for item in fewshot_items
        )

        item = self.items[idx]
        return tuple(
            f"{fewshots}{context_option}{self.continuation_delimiter}{item.continuation}"
            for context_option in item.context_options
        )

    def to_seqs(
        self,
        tokenizer: dtok.bpe.Tokenizer,
        item_indices: list[int],
        seed: int,
    ):
        prompts = [
            prompt
            for i in item_indices
            for prompt in self.get_prompts(i, self._item_rng(seed, i))
        ]
        seqs = tokenizer.encode_batch(prompts, no_special=True)

        prefix_lens: list[int] = []
        for i in range(len(item_indices)):
            item_seqs = seqs[i * self.n_options : (i + 1) * self.n_options]
            # keep at least one context token per option
            suffix_len = min(
                get_common_length(item_seqs, "suffix"),
                min(len(t) for t in item_seqs) - 1,
            )
            prefix_lens.extend(len(t) - suffix_len for t in item_seqs)

        return seqs, prefix_lens


@dataclasses.dataclass
class TaskLM(BaseTask):
    @dataclasses.dataclass
    class Item:
        context: str
        continuation: str

    items: list[Item]
    type: typing.Literal["LM"] = dataclasses.field(default="LM", init=False)

    def get_prompts(self, idx: int, rng: random.Random):
        fewshot_items = [
            self.items[i] for i in self._get_fewshots(idx, len(self.items), rng)
        ]
        fewshots = "".join(
            f"{item.context.strip()}{self.continuation_delimiter}{item.continuation}\n\n"
            for item in fewshot_items
        )

        item = self.items[idx]
        return (
            f"{fewshots}{item.context.strip()}{self.continuation_delimiter.rstrip()}",
            f"{fewshots}{item.context.strip()}{self.continuation_delimiter}{item.continuation}",
        )

    def to_seqs(
        self,
        tokenizer: dtok.bpe.Tokenizer,
        item_indices: list[int],
        seed: int,
    ):
        prompts_with: list[str] = []
        prompts_without: list[str] = []

        for i in item_indices:
            p_without, p_with = self.get_prompts(i, self._item_rng(seed, i))
            prompts_without.append(p_without)
            prompts_with.append(p_with)

        seqs = tokenizer.encode_batch(prompts_with, no_special=True)
        seqs_without = tokenizer.encode_batch(prompts_without, no_special=True)

        prefix_lens: list[int] = []
        for seq_with, seq_without in zip(seqs, seqs_without):
            prefix_len = len(seq_without)

            assert seq_without == seq_with[:prefix_len], (
                f"prompt without is supposed to be a prefix of prompt with"
            )
            prefix_lens.append(prefix_len)

        return seqs, prefix_lens


@dataclasses.dataclass
class TaskMC(BaseTask):
    @dataclasses.dataclass
    class Item:
        query: str
        choices: tuple[str, ...]
        gold: int

    items: list[Item]
    n_choices: int
    type: typing.Literal["MC"] = dataclasses.field(default="MC", init=False)

    def get_prompts(self, idx: int, rng: random.Random):
        fewshot_items = [
            self.items[i] for i in self._get_fewshots(idx, len(self.items), rng)
        ]
        fewshots = "".join(
            f"{item.query}{self.continuation_delimiter}{item.choices[item.gold]}\n\n"
            for item in fewshot_items
        )

        item = self.items[idx]
        return tuple(
            f"{fewshots}{item.query}{self.continuation_delimiter}{choice}"
            for choice in item.choices
        )

    def to_seqs(
        self,
        tokenizer: dtok.bpe.Tokenizer,
        item_indices: list[int],
        seed: int,
    ):
        prompts = [
            prompt
            for i in item_indices
            for prompt in self.get_prompts(i, self._item_rng(seed, i))
        ]
        seqs = tokenizer.encode_batch(prompts, no_special=True)

        prefix_lens: list[int] = []
        for i in range(len(item_indices)):
            item_seqs = seqs[i * self.n_choices : (i + 1) * self.n_choices]
            # a choice may be a prefix of another, keep at least one scored token
            prefix_len = min(
                get_common_length(item_seqs, "prefix"),
                min(len(t) for t in item_seqs) - 1,
            )
            prefix_lens.extend(prefix_len for _ in range(self.n_choices))

        return seqs, prefix_lens


type Task = TaskSchema | TaskLM | TaskMC


def load_tasks(eval_path: str) -> list[Task]:
    with open(f"{eval_path}/core.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tasks: list[Task] = []
    for yaml_task in config["icl_tasks"]:
        task_label = yaml_task["label"]
        task_type = yaml_task["icl_task_type"]
        path = f"{eval_path}/eval_data/{yaml_task['dataset_uri']}"
        with open(path, "r", encoding="utf-8") as f:
            raw_items = [json.loads(line.strip()) for line in f]

        match task_type:
            case "multiple_choice":
                items = [
                    TaskMC.Item(item["query"], tuple(item["choices"]), item["gold"])
                    for item in raw_items
                ]
                assert all(
                    len(item.choices) == len(items[0].choices) for item in items
                ), f"Task {task_label} (MC) has item with different number of choice"

                task = TaskMC(
                    label=task_label,
                    num_fewshot=yaml_task["num_fewshot"][0],
                    continuation_delimiter=yaml_task.get("continuation_delimiter", " "),
                    items=items,
                    n_choices=len(items[0].choices),
                )
                tasks.append(task)

            case "language_modeling":
                items = [
                    TaskLM.Item(item["context"], item["continuation"])
                    for item in raw_items
                ]
                task = TaskLM(
                    label=task_label,
                    num_fewshot=yaml_task["num_fewshot"][0],
                    continuation_delimiter=yaml_task.get("continuation_delimiter", " "),
                    items=items,
                )
                tasks.append(task)

            case "schema":
                items = [
                    TaskSchema.Item(
                        tuple(item["context_options"]),
                        item["continuation"],
                        item["gold"],
                    )
                    for item in raw_items
                ]

                assert all(
                    len(item.context_options) == len(items[0].context_options)
                    for item in items
                ), (
                    f"Task {task_label} (Schema) has items with different number of context options"
                )

                task = TaskSchema(
                    label=task_label,
                    num_fewshot=yaml_task["num_fewshot"][0],
                    continuation_delimiter=yaml_task.get("continuation_delimiter", " "),
                    items=items,
                    n_options=len(items[0].context_options),
                )
                tasks.append(task)

            case _:
                raise RuntimeError(
                    f"Task {task_label} with {task_type} is not supported"
                )

    return tasks


def get_common_length(
    tokens: list[list[int]], direction: typing.Literal["prefix", "suffix"]
):
    min_len = min(len(seq) for seq in tokens)
    indices = range(min_len) if direction == "prefix" else range(-1, -min_len - 1, -1)
    for i, idx in enumerate(indices):
        token = tokens[0][idx]
        if not all(seq[idx] == token for seq in tokens):
            return i
    return min_len


def crop_prompts(
    seqs: list[list[int]],
    prefix_lens: list[int],
    max_context_len: int,
):
    assert len(seqs) == len(prefix_lens)

    for i, (seq, prefix_len) in enumerate(zip(seqs, prefix_lens)):
        if len(seq) <= max_context_len:
            continue

        seqs[i] = seq[-max_context_len:]

        num_to_crop = len(seq) - max_context_len
        prefix_lens[i] = prefix_len - num_to_crop

        # this assert should never fail
        # since the fewshots + context should be long enough
        # that s is never in the cropped zone
        assert prefix_len - num_to_crop >= 1, "start index is being cropped"


def select_items(
    n_total: int, max_items: int, seed: int, label: str, rank: int, world_size: int
) -> list[int]:
    """The rank's contiguous share of a seeded random subset of max_items items
    (-1 for all), so the evaluated items can be recovered from the seed."""
    rng = random.Random(f"{seed}:{label}")
    k = n_total if max_items == -1 else min(max_items, n_total)
    # kept in sampled order: a contiguous share is still a random sample
    subset = rng.sample(range(n_total), k)
    return subset[k * rank // world_size : k * (rank + 1) // world_size]


@dataclasses.dataclass
class EncodedTask:
    task: Task
    # original index of each evaluated item, in eval order
    item_indices: list[int]
    # seqs per item: 1 for LM, one per choice / option otherwise
    n_per_item: int
    seq_lens: list[int]
    prefix_lens: list[int]
    # every seq back to back
    seq_tensors: torch.Tensor
    # (n_items,) on device, None for LM
    gold: torch.Tensor | None

    @property
    def seq_to_item(self) -> list[int]:
        return [i for i in self.item_indices for _ in range(self.n_per_item)]


def encode_task(
    task: Task,
    item_indices: list[int],
    seed: int,
    tokenizer: dtok.bpe.Tokenizer,
    max_context_len: int,
    device: str,
) -> EncodedTask:
    seqs, prefix_lens = task.to_seqs(tokenizer, item_indices, seed)

    assert all(
        0 < prefix_len < len(seq) for prefix_len, seq in zip(prefix_lens, seqs)
    )

    crop_prompts(seqs, prefix_lens, max_context_len)

    gold = None
    match task.type:
        case "LM":
            n_per_item = 1
        case "MC":
            n_per_item = task.n_choices
        case "schema":
            n_per_item = task.n_options
    if task.type != "LM":
        gold = torch.tensor(
            [task.items[i].gold for i in item_indices], device=device
        )

    return EncodedTask(
        task=task,
        item_indices=item_indices,
        n_per_item=n_per_item,
        seq_lens=[len(seq) for seq in seqs],
        prefix_lens=prefix_lens,
        seq_tensors=torch.tensor(
            [t for seq in seqs for t in seq], dtype=torch.int32, device="cpu"
        ),
        gold=gold,
    )


@typing.final
class TaskLoader:
    def __init__(
        self,
        n_batch: int,
        max_context_len: int,
        vocab_size: int,
    ) -> None:
        self.n_batch = n_batch
        self.max_context_len = max_context_len
        self.vocab_size = vocab_size

        self.batch_cap: list[int] = [self.max_context_len for _ in range(self.n_batch)]
        self.seq_idx: int = 0
        self.tensor_idx: int = 0
        self.seq_lens: list[int] = []
        self.seq_tensors: torch.Tensor = torch.empty(0)
        self.prefix_lens: list[int] = []

    def load(self, encoded: EncodedTask):
        self.seq_lens = encoded.seq_lens
        self.prefix_lens = encoded.prefix_lens
        self.seq_tensors = encoded.seq_tensors

        self.seq_idx = 0
        self.tensor_idx = 0

    def next(self, input: torch.Tensor, target: torch.Tensor, doc_ids: torch.Tensor):
        if self.seq_idx == len(self.seq_lens):
            return False

        input.fill_(self.vocab_size)
        target.fill_(self.vocab_size)
        doc_ids.fill_(-1)
        for i in range(self.n_batch):
            self.batch_cap[i] = self.max_context_len

        while self.seq_idx < len(self.seq_lens):
            prefix_len = self.prefix_lens[self.seq_idx]
            seq_len = self.seq_lens[self.seq_idx]
            seq = self.seq_tensors[self.tensor_idx : self.tensor_idx + seq_len]

            best_idx = -1
            best = float("inf")
            for i, batch_cap in enumerate(self.batch_cap):
                if 0 <= batch_cap - seq_len < best:
                    best_idx = i
                    best = batch_cap - seq_len

            if best_idx == -1:
                break

            s = self.max_context_len - self.batch_cap[best_idx]

            input[best_idx, s : s + seq_len] = seq
            doc_ids[best_idx, s : s + seq_len] = self.seq_idx
            at = best_idx * self.max_context_len + s
            target[at + prefix_len - 1 : at + seq_len - 1] = seq[prefix_len:]

            self.batch_cap[best_idx] -= seq_len
            self.tensor_idx += seq_len
            self.seq_idx += 1

        return True
