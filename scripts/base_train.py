import dataclasses
import gc
import json
import os
import pathlib
import re
import typing

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import dtok.bpe
import torch
from torch.nn.attention.flex_attention import create_block_mask

import dtron.core_eval
import dtron.gpt
import dtron.loader


def load_tokenizer(
    merge_path: str, vocab_size: int, n_threads: int
) -> dtok.bpe.Tokenizer:
    def read_merge(line: str):
        splits = line.split(" ")
        return (int(splits[0]), int(splits[1]))

    with open(merge_path, "r") as f:
        merges = [read_merge(line) for line in f]
    merges = merges[: vocab_size - 256 - len(dtok.bpe.SPECIALS)]

    return dtok.bpe.Tokenizer(merges, n_threads=n_threads)


def fineweb(row: dict[str, typing.Any]) -> str:
    return row["text"]


def mmlu(row: dict[str, typing.Any]) -> str:
    letters = ("A", "B", "C", "D")
    question = row["question"]  # the question text
    choices = row["choices"]  # the text of each choice
    answer = row["answer"]  # index of the answer, e.g. 0,1,2,3 (for A,B,C,D)
    subject = row["subject"]  # e.g. "college_biology", "college_chemistry", etc.

    choices_prompt = "\n".join(
        f"- {choice}={letter}" for choice, letter in zip(choices, letters)
    )

    return (
        "<|user_start|>"
        f"Multiple Choice question: {question}\n"
        f"{choices_prompt}\n"
        "Respond only with the letter of the correct answer."
        "<|user_end|>"
        "<|assistant_start|>"
        f"{letters[answer]}"
        "<|assistant_end|>"
    )


def gsm8k(row: dict[str, typing.Any]) -> str:
    question = row["question"]
    answer = row["answer"]
    assistant_message: list[str] = []
    parts = re.split(r"(<<[^>]+>>)", answer)
    for part in parts:
        if part.startswith("<<") and part.endswith(">>"):
            # This is a calculator tool call
            inner = part[2:-2]  # Remove << >>
            # Split on = to get expression and result
            if "=" in inner:
                expr, result = inner.rsplit("=", 1)
            else:
                expr, result = inner, ""
            assistant_message.append("")

            assistant_message.append("<|python_start|>")
            assistant_message.append(expr)
            assistant_message.append("<|python_end|>")

            assistant_message.append("<|output_start|>")
            assistant_message.append(result)
            assistant_message.append("<|output_end|>")
        else:
            # Regular text in between tool calls
            assistant_message.append(part)

    return (
        f"<|user_start|>{question}<|user_end|>"
        f"<|assistant_start|>{''.join(assistant_message)}<|assistant_end|>"
    )


def smoltalk(row: dict[str, typing.Any]) -> str:
    messages = row["messages"]

    prompt: list[str] = []
    for message in messages:
        content = message["content"]
        role = message["role"]

        if role == "system":
            prompt.append("<|system_start|>")
            prompt.append(content)
            prompt.append("<|system_end|>")

        elif role == "assistant":
            prompt.append("<|assistant_start|>")
            prompt.append(content)
            prompt.append("<|assistant_end|>")

        elif role == "user":
            prompt.append("<|user_start|>")
            prompt.append(content)
            prompt.append("<|user_end|>")

        else:
            raise ValueError(f"smoltalk unknown role {role}")

    return "".join(prompt)


def full_eval(
    config: dtron.gpt.GPTTrainConfig,
    model_config: dtron.gpt.GPTConfig,
    tokenizer: dtok.bpe.Tokenizer,
    model: dtron.gpt.GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., typing.Any],
    step: int,
    total_input_bytes: int,
):
    """bpb over the whole of config's eval datasets and CORE over every item,
    appended to full_eval.jsonl in config's save path. Skipped if that file
    already exists, so a resume doesn't redo a finished eval."""
    path = pathlib.Path(config.save_path) / "full_eval.jsonl"
    if path.exists():
        return

    gc.collect()
    torch.cuda.empty_cache()

    eval_batch = dtron.gpt.PinnedBatch(32, model_config.max_context_len)
    eval_loader = dtron.loader.BFDLoader(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        datasets=config.eval_datasets,
        n_batch=32,
        max_context_len=model_config.max_context_len,
    )
    encoded_tasks = [
        dtron.core_eval.encode_task(
            task=task,
            seed=config.eval_core_seed,
            max_items=-1,
            tokenizer=tokenizer,
            max_context_len=model_config.max_context_len,
            device=model_config.device,
            rank=0,
            world_size=1,
        )
        for task in dtron.core_eval.load_tasks(config.core_eval_path)
    ]
    core_loader = dtron.core_eval.TaskLoader(
        32, model_config.max_context_len, model_config.vocab_size
    )
    bpb = dtron.gpt.eval_bpb(
        model_config,
        model,
        compiled_model,
        create_mask,
        eval_batch,
        None,
        eval_loader,
    )
    core = dtron.gpt.eval_core(
        model_config,
        model,
        compiled_model,
        create_mask,
        eval_batch,
        encoded_tasks,
        core_loader,
    )
    record = {
        "step": step,
        "total_input_bytes": total_input_bytes,
        "bpb": bpb,
        "core": core,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    model_config = dtron.gpt.GPTConfig(
        max_context_len=2048,
        vocab_size=2**15,
        emb_dim=768,
        n_layers=12,
        n_head=6,
        gqa_ratio=1,
        window_period=4,
        window_size=512,
        rope_base=10000,
        device="cuda",
        dtype=torch.bfloat16,
    )
    pretrain_train = [
        dtron.loader.Dataset(
            repo_id="karpathy/fineweb-edu-100b-shuffle",
            subset="default",
            split="train",
            shard_range=(0, 238),
            preprocess=fineweb,
            special=False,
        )
    ]
    pretrain_eval = [
        dtron.loader.Dataset(
            repo_id="karpathy/fineweb-edu-100b-shuffle",
            subset="default",
            split="train",
            shard_range=(238, 240),
            preprocess=fineweb,
            special=False,
        )
    ]

    train_config = dtron.gpt.GPTTrainConfig(
        save_path="./experiments/base",
        save_every=256,
        dataset_path="./dataset",
        train_datasets=pretrain_train,
        eval_datasets=pretrain_eval,
        n_batch=8,
        learning_rate=0.001,
        train_steps=1024 * 35,
        grad_accum_every=4,
        core_eval_path="./dataset/eval",
        eval_core_every=256,
        eval_core_max_items=512,
        eval_core_seed=42,
        eval_bpb_every=64,
        eval_bpb_steps=64,
    )

    tokenizer = load_tokenizer("cache/merges.txt", model_config.vocab_size, 8)
    with torch.device("meta"):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_config.dtype)
        model = dtron.gpt.GPT(model_config)
        torch.set_default_dtype(prev_dtype)

    model.to_empty(device=model_config.device)

    model_path = pathlib.Path(train_config.save_path) / "model.pt"
    if model_path.exists():
        # the checkpoint holds every weight; only the rope tables are not in it
        model.rope_tables()
        model_weights = torch.load(
            model_path,
            map_location=model_config.device,
            weights_only=True,
        )
        model.load_state_dict(model_weights, strict=True, assign=True)
        del model_weights
    else:
        torch_rng = torch.Generator(device=model_config.device)
        torch_rng.manual_seed(0)
        model.init_weights(torch_rng)

    compiled_model = torch.compile(model, dynamic=False, fullgraph=True)
    create_mask = torch.compile(create_block_mask)

    step, total_input_bytes = dtron.gpt.train(
        train_config,
        model_config,
        tokenizer,
        model,
        compiled_model,
        create_mask,
    )

    full_eval(
        train_config,
        model_config,
        tokenizer,
        model,
        compiled_model,
        create_mask,
        step,
        total_input_bytes,
    )

    finetune_train = [
        dtron.loader.Dataset(
            repo_id="openai/gsm8k",
            subset="main",
            split="train",
            shard_range=(0, 1),
            preprocess=gsm8k,
            special=True,
        ),
        dtron.loader.Dataset(
            repo_id="cais/mmlu",
            subset="all",
            split="auxiliary_train",
            shard_range=(0, 1),
            preprocess=mmlu,
            special=True,
        ),
        dtron.loader.Dataset(
            repo_id="HuggingFaceTB/smol-smoltalk",
            subset="default",
            split="train",
            shard_range=(0, 4),
            preprocess=smoltalk,
            special=True,
        ),
    ]

    finetune_test = [
        dtron.loader.Dataset(
            repo_id="openai/gsm8k",
            subset="main",
            split="test",
            shard_range=(0, 1),
            preprocess=gsm8k,
            special=True,
        ),
        dtron.loader.Dataset(
            repo_id="cais/mmlu",
            subset="all",
            split="test",
            shard_range=(0, 1),
            preprocess=mmlu,
            special=True,
        ),
        dtron.loader.Dataset(
            repo_id="HuggingFaceTB/smol-smoltalk",
            subset="default",
            split="test",
            shard_range=(0, 1),
            preprocess=smoltalk,
            special=True,
        ),
    ]

    # finetune the pretrained model with the same setup, saving to its own
    # path so a resume picks up the finetune state rather than the pretrain one
    finetune_config = dataclasses.replace(
        train_config,
        train_steps=1024 * 8,
        save_path="./experiments/finetune",
        train_datasets=finetune_train,
        eval_datasets=finetune_test,
    )
    finetune_model_path = pathlib.Path(finetune_config.save_path) / "model.pt"
    if finetune_model_path.exists():
        model_weights = torch.load(
            finetune_model_path,
            map_location=model_config.device,
            weights_only=True,
        )
        model.load_state_dict(model_weights, strict=True, assign=True)
        del model_weights

    step, total_input_bytes = dtron.gpt.train(
        finetune_config,
        model_config,
        tokenizer,
        model,
        compiled_model,
        create_mask,
    )
    full_eval(
        finetune_config,
        model_config,
        tokenizer,
        model,
        compiled_model,
        create_mask,
        step,
        total_input_bytes,
    )


if __name__ == "__main__":
    main()
