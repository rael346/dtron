import torch

import dtron.gpt


def main():
    model_config = dtron.gpt.GPTConfig(
        n_batch=2,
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
        merge_path="cache/merges.txt",
        tokenizer_threads=8,
        dataset_path="./dataset",
        train_shard_range=(0, 2),
        eval_shard_range=(2, 3),
        loader_buffer_cap=1024,
        learning_rate=0.001,
        train_steps=2**8,
        eval_every=2**7,
        eval_steps=2**5,
    )

    trainer = dtron.gpt.GPTTrainer(train_config, model_config)
    trainer.train()


if __name__ == "__main__":
    main()
