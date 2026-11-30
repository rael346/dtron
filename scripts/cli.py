"""Chat with a trained model in the terminal.

Single GPU. Edit the configs in main, then run:
pixi run -e linux-cuda-dev python scripts/cli.py
"""

import dataclasses
import pathlib
import warnings

import torch
from base_train import load_tokenizer
from torch.nn.attention.flex_attention import create_block_mask

import dtron.gpt


@dataclasses.dataclass(frozen=True)
class ChatConfig:
    model_path: str
    merges_path: str
    # answer this one prompt and exit; empty for an interactive chat
    prompt: str
    # 0 is greedy
    temperature: float
    top_k: int | None
    # per response, and never past the room left in the context
    max_new_tokens: int
    seed: int
    # compile the decode step; the first response pays the compile time
    compile: bool


def load_model(config: ChatConfig, model_config: dtron.gpt.GPTConfig) -> dtron.gpt.GPT:
    model_path = pathlib.Path(config.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"no model at {model_path}")

    with torch.device("meta"):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(model_config.dtype)
        model = dtron.gpt.GPT(model_config)
        torch.set_default_dtype(prev_dtype)
    model.to_empty(device=model_config.device)
    model.rope_tables()

    weights = torch.load(
        model_path, map_location=model_config.device, weights_only=True
    )
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    return model


def chat(config: ChatConfig, model_config: dtron.gpt.GPTConfig):
    # the prefill runs flex_attention eager on purpose, see generate_stream
    warnings.filterwarnings("ignore", message="flex_attention called without")

    tokenizer = load_tokenizer(config.merges_path, model_config.vocab_size, 1)
    model = load_model(config, model_config)
    compiled_model = (
        torch.compile(model, dynamic=False, fullgraph=True) if config.compile else model
    )
    rng = torch.Generator(device=model_config.device).manual_seed(config.seed)

    user_start = tokenizer.get_special_token("<|user_start|>")
    user_end = tokenizer.get_special_token("<|user_end|>")
    assistant_start = tokenizer.get_special_token("<|assistant_start|>")
    assistant_end = tokenizer.get_special_token("<|assistant_end|>")
    stops = {assistant_end, tokenizer.get_special_token("<|eos|>")}

    if not config.prompt:
        print("\ndtron chat")
        print("-" * 50)
        print("Type 'quit' or 'exit' to end the conversation")
        print("Type 'clear' to start a new conversation")
        print("-" * 50)

    # the whole conversation so far is tokens[:n_tokens]; the finetune docs
    # open straight on the first message, with no bos
    tokens = torch.empty(
        model_config.max_context_len, dtype=torch.int64, device=model_config.device
    )
    n_tokens = 0
    while True:
        if config.prompt:
            user_input = config.prompt
        else:
            try:
                user_input = input("\nUser: ").strip()
            except EOFError, KeyboardInterrupt:
                print("\nGoodbye!")
                break

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if user_input.lower() == "clear":
            n_tokens = 0
            print("Conversation cleared.")
            continue
        if not user_input:
            continue

        # no_special: a user typing <|assistant_end|> gets bytes, not the token
        turn = [
            user_start,
            *tokenizer.encode_batch([user_input], no_special=True)[0],
            user_end,
            assistant_start,
        ]
        # one slot is kept for the assistant_end that closes the turn
        room = model_config.max_context_len - n_tokens - len(turn) - 1
        if room <= 0:
            print("The conversation fills the context. Type 'clear' to start over.")
            if config.prompt:
                break
            continue
        tokens[n_tokens : n_tokens + len(turn)] = torch.tensor(turn)
        n_tokens += len(turn)

        print("\nAssistant: ", end="", flush=True)
        response: list[int] = []
        printed = ""
        for token in dtron.gpt.generate_stream(
            model,
            compiled_model,
            # eager: each prompt length would be a new shape to compile
            create_block_mask,
            # a view: the response is written past it, so it never changes
            tokens[:n_tokens],
            min(config.max_new_tokens, room),
            config.temperature,
            config.top_k,
            rng,
        ):
            # device to device; a stop token written here is overwritten by
            # the assistant_end that closes the turn
            tokens[n_tokens] = token
            token = int(token)
            if token in stops:
                break
            response.append(token)
            n_tokens += 1
            # a character cut between tokens decodes as U+FFFD until its last
            # byte arrives, so hold those back rather than print them
            text = tokenizer.decode(response).rstrip("�")
            print(text[len(printed) :], end="", flush=True)
            printed = text
        print(tokenizer.decode(response)[len(printed) :])

        # close the turn even when generation ran out of tokens, so the next
        # user message follows a finished assistant message
        tokens[n_tokens] = assistant_end
        n_tokens += 1

        if config.prompt:
            break


def main():
    # must match the model the checkpoint was trained as, see base_train.py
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
    config = ChatConfig(
        model_path="./experiments/finetune/model.pt",
        merges_path="cache/merges.txt",
        prompt="",
        temperature=0.6,
        top_k=50,
        max_new_tokens=256,
        seed=0,
        compile=True,
    )
    chat(config, model_config)


if __name__ == "__main__":
    main()
