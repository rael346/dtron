import gc
import json
import pathlib

import dtok.bpe
import torch
from torch.nn.attention.flex_attention import create_block_mask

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
        save_path="./experiments/base2",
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

    compiled_model = torch.compile(model, dynamic=False, fullgraph=True)
    create_mask = torch.compile(create_block_mask)

    trainer = dtron.gpt.GPTTrainer(
        train_config,
        model_config,
        tokenizer,
        model,
        compiled_model,
        create_mask,
    )
    if pathlib.Path(train_config.save_path).exists():
        trainer.load_state()
    trainer.train()
    step, total_input_bytes = trainer.step, trainer.total_input_bytes

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    eval_config = dtron.gpt.GPTEvalConfig(
        n_batch=32,
        dataset_path="./dataset/pretrain",
        eval_shard_range=(12, 14),
        loader_buffer_cap=1024,
        core_eval_path="./dataset/eval",
        core_max_items=-1,
        core_seed=train_config.eval_core_seed,
    )

    evaluator = dtron.gpt.GPTEvaluator(
        model=model,
        model_config=model_config,
        config=eval_config,
        tokenizer=tokenizer,
        compiled_model=compiled_model,
        create_mask=create_mask,
    )

    eval_batch = dtron.gpt.PinnedBatch(
        eval_config.n_batch, model_config.max_context_len
    )

    bpb = evaluator.eval_bpb(eval_batch, None)
    core = evaluator.eval_core(eval_batch)
    record = {
        "step": step,
        "total_input_bytes": total_input_bytes,
        "pbp_full": bpb,
        "core_full": core,
    }
    path = pathlib.Path(train_config.save_path) / "full_eval.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
