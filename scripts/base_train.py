import gc
import json
import os
import pathlib

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import dtok.bpe
import torch
from torch.nn.attention.flex_attention import create_block_mask

import dtron.core_eval
import dtron.gpt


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

    train_config = dtron.gpt.GPTTrainConfig(
        save_path="./experiments/base",
        save_every=128,
        dataset_path="./dataset/pretrain",
        train_shard_range=(0, 12),
        eval_shard_range=(12, 14),
        loader_buffer_cap=1024,
        n_batch=8,
        learning_rate=0.001,
        train_steps=512,
        grad_accum_every=1,
        core_eval_path="./dataset/eval",
        eval_core_every=128,
        eval_core_max_items=512,
        eval_core_seed=42,
        eval_bpb_every=64,
        eval_bpb_steps=16,
    )

    tokenizer = load_tokenizer("cache/merges.txt", model_config.vocab_size, 8)
    with torch.device("meta"):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_config.dtype)
        model = dtron.gpt.GPT(model_config)
        torch.set_default_dtype(prev_dtype)

    model.to_empty(device=model_config.device)
    torch_rng = torch.Generator(device=model_config.device)
    torch_rng.manual_seed(0)
    model.init_weights(torch_rng)

    model_path = pathlib.Path(train_config.save_path) / "model.pt"
    if model_path.exists():
        model_weights = torch.load(
            model_path,
            map_location=model_config.device,
            weights_only=True,
        )
        model.load_state_dict(model_weights, strict=True, assign=True)
        del model_weights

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

    gc.collect()
    torch.cuda.empty_cache()

    eval_batch = dtron.gpt.PinnedBatch(32, model_config.max_context_len)
    eval_loader = dtok.bpe.BFDLoader(
        dataset_path=train_config.dataset_path,
        tokenizer=tokenizer,
        shard_range=train_config.eval_shard_range,
        buffer_cap=train_config.loader_buffer_cap,
        n_batch=32,
        max_context_len=model_config.max_context_len,
    )
    encoded_tasks = [
        dtron.core_eval.encode_task(
            task=task,
            seed=train_config.eval_core_seed,
            max_items=-1,
            tokenizer=tokenizer,
            max_context_len=model_config.max_context_len,
            device=model_config.device,
            rank=0,
            world_size=1,
        )
        for task in dtron.core_eval.load_tasks(train_config.core_eval_path)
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
    path = pathlib.Path(train_config.save_path) / "full_eval.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
