import contextlib
import dataclasses
import itertools
import json
import math
import os
import pathlib
import signal
import typing

import dtok.bpe
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.progress import Progress
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    and_masks,
    flex_attention,
)

import dtron.core_eval
import dtron.loader


@typing.final
class PinnedBatch:
    """Pinned host buffers a loader packs into, copied to the device async."""

    def __init__(self, n_batch: int, max_context_len: int) -> None:
        self.input = torch.empty(
            n_batch, max_context_len, dtype=torch.int32, pin_memory=True
        )
        self.target = torch.empty(
            n_batch, max_context_len, dtype=torch.int64, pin_memory=True
        )
        self.doc_ids = torch.empty(
            n_batch, max_context_len, dtype=torch.int64, pin_memory=True
        )
        self.copy_done = torch.cuda.Event()

    def wait(self):
        """Block until the last copy has read the buffers, so they can be
        written again."""
        self.copy_done.synchronize()

    def to(self, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input = self.input.to(device, non_blocking=True)
        target = self.target.to(device, non_blocking=True)
        doc_ids = self.doc_ids.to(device, non_blocking=True)
        self.copy_done.record()
        return input, target, doc_ids


def causal(b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor):
    return q >= kv


def windowed(window_size: int):
    def f(b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, kv: torch.Tensor):
        return q - kv < window_size

    return f


def make_masks(
    doc_ids: torch.Tensor,
    window_size: int,
    create_mask: typing.Callable[..., BlockMask],
) -> tuple[BlockMask, BlockMask]:
    n_batch, context_len = doc_ids.shape

    def same_doc(b, h, q, kv):
        return doc_ids[b, q] == doc_ids[b, kv]

    def kv_not_pad(b, h, q, kv):
        return doc_ids[b, kv] >= 0

    full = create_mask(
        mask_mod=and_masks(causal, same_doc, kv_not_pad),
        B=n_batch,
        H=None,
        Q_LEN=context_len,
        KV_LEN=context_len,
        device=doc_ids.device,
    )
    window = create_mask(
        mask_mod=and_masks(causal, same_doc, kv_not_pad, windowed(window_size)),
        B=n_batch,
        H=None,
        Q_LEN=context_len,
        KV_LEN=context_len,
        device=doc_ids.device,
    )
    return window, full


def progress_bar(progress: Progress | None):
    """progress itself if given, so an eval inside train adds its bar to the
    train display, as rich allows only one live display at a time; otherwise
    a new Progress."""
    if progress is not None:
        return contextlib.nullcontext(progress)
    return Progress()


@torch.no_grad()
def eval_bpb(
    model_config: GPTConfig,
    model: GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., BlockMask],
    batch: PinnedBatch,
    n_steps: int | None,
    loader: dtron.loader.BFDLoader,
    progress: Progress | None = None,
) -> float:
    was_training = model.training
    model.eval()

    total_nats = torch.zeros((), dtype=torch.float32, device=model_config.device)
    total_bytes = 0
    first_special = model_config.vocab_size - len(dtok.bpe.SPECIALS)

    with progress_bar(progress) as bar:
        task = bar.add_task("eval bpb", total=n_steps)
        for _ in itertools.count() if n_steps is None else range(n_steps):
            batch.wait()
            n_tokens, _, n_bytes = loader.next(batch.input, batch.target, batch.doc_ids)
            if n_tokens == 0:
                if n_steps is None:
                    break
                loader.reset()
                n_tokens, _, n_bytes = loader.next(
                    batch.input, batch.target, batch.doc_ids
                )

            total_bytes += n_bytes

            input_gpu, target_gpu, doc_ids_gpu = batch.to(model_config.device)
            target_gpu = target_gpu.view(-1)
            window_mask, full_mask = make_masks(
                doc_ids_gpu, model_config.window_size, create_mask
            )
            logits = compiled_model(input_gpu, window_mask, full_mask)

            # reduction="none" because each token is weighted by its own
            # byte length; ignored slots already come back as 0.
            loss = F.cross_entropy(
                logits.view(-1, model_config.vocab_size),
                target_gpu,
                ignore_index=model_config.vocab_size,
                reduction="none",
            )

            total_nats += (loss.float() * (target_gpu < first_special)).sum()
            bar.advance(task)
        bar.remove_task(task)

    bpb = total_nats.item() / (math.log(2) * total_bytes)

    model.train(was_training)
    return bpb


@torch.no_grad()
def eval_core(
    model_config: GPTConfig,
    model: GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., BlockMask],
    batch: PinnedBatch,
    core_encoded: list[dtron.core_eval.EncodedTask],
    core_loader: dtron.core_eval.TaskLoader,
    progress: Progress | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()

    # (n_tasks, 2) of [n_correct, n_items]: summed across ranks under ddp
    tallies = torch.zeros(len(core_encoded), 2, device=model_config.device)
    with progress_bar(progress) as bar:
        task = bar.add_task("eval core", total=len(core_encoded))
        for t, encoded in enumerate(core_encoded):
            n_items = len(encoded.item_indices)
            core_loader.load(encoded)
            n_seqs = len(core_loader.seq_lens)

            # the last bucket collects padding and is never read as a prompt
            sums = torch.zeros(
                n_seqs + 1, dtype=torch.float32, device=model_config.device
            )
            counts = torch.zeros(
                n_seqs + 1, dtype=torch.float32, device=model_config.device
            )
            misses = torch.zeros(
                n_seqs + 1, dtype=torch.float32, device=model_config.device
            )

            while True:
                # the loader writes the pinned buffers a prior H2D may still read
                batch.wait()
                if not core_loader.next(batch.input, batch.target, batch.doc_ids):
                    break

                input_gpu, target_gpu, doc_ids_gpu = batch.to(model_config.device)
                target_gpu = target_gpu.view(-1)
                window_mask, full_mask = make_masks(
                    doc_ids_gpu, model_config.window_size, create_mask
                )
                logits = compiled_model(input_gpu, window_mask, full_mask)
                logits = logits.view(-1, model_config.vocab_size)

                loss = F.cross_entropy(
                    logits,
                    target_gpu,
                    ignore_index=model_config.vocab_size,
                    reduction="none",
                )
                valid = (target_gpu != model_config.vocab_size).float()
                ids = doc_ids_gpu.view(-1)
                seg = torch.where(ids < 0, n_seqs, ids)

                sums.scatter_add_(0, seg, loss.float())
                counts.scatter_add_(0, seg, valid)
                misses.scatter_add_(
                    0, seg, (logits.argmax(-1) != target_gpu).float() * valid
                )

            if encoded.gold is None:
                correct = misses[:n_seqs] == 0
            else:
                mean = (sums[:n_seqs] / counts[:n_seqs]).view(n_items, -1)
                correct = mean.argmin(-1) == encoded.gold

            tallies[t, 0] = correct.float().sum()
            tallies[t, 1] = n_items
            bar.advance(task)
        bar.remove_task(task)

    tallies = tallies.tolist()
    core_metrics = {
        encoded.task.label: n_correct / max(n_total, 1)
        for encoded, (n_correct, n_total) in zip(core_encoded, tallies)
    }

    model.train(was_training)
    return core_metrics


@dataclasses.dataclass(frozen=True)
class GPTTrainConfig:
    save_path: str
    # optimizer steps between state saves
    save_every: int

    dataset_path: str
    train_datasets: list[dtron.loader.Dataset]
    eval_datasets: list[dtron.loader.Dataset]
    n_batch: int

    learning_rate: float
    # optimizer steps, as are eval_core_every and eval_bpb_every
    train_steps: int
    # micro batches whose gradients are summed into one optimizer step
    grad_accum_every: int

    core_eval_path: str
    eval_core_every: int
    # items scored per task, a seeded random subset, -1 for all of them
    eval_core_max_items: int
    # picks the subset and the fewshots: log it to recover what was evaluated
    eval_core_seed: int
    eval_bpb_every: int
    eval_bpb_steps: int


def save_checkpoint(
    save_path: pathlib.Path,
    model_state: dict[str, typing.Any],
    optim_state: dict[str, typing.Any],
    state: dict[str, typing.Any],
):
    """Save model.pt, optim.pt and state.json so a crash never leaves them
    corrupt or out of step with each other.

    Each is written to a .tmp file beside it and synced first, which is the
    slow part and leaves the last save untouched if interrupted. The renames
    then swap all three in with SIGINT held off, so ctrl C cannot land between
    them; it is raised once they are done.
    """
    names = ["model.pt", "optim.pt", "state.json"]
    tmps = [save_path / f"{name}.tmp" for name in names]

    for tmp, obj in zip(tmps[:2], [model_state, optim_state]):
        with open(tmp, "wb") as file:
            torch.save(obj, file)
            file.flush()
            os.fsync(file.fileno())
    with open(tmps[2], "w", encoding="utf-8") as file:
        json.dump(state, file)
        file.flush()
        os.fsync(file.fileno())

    interrupted = False

    def defer(signum: int, frame: typing.Any):
        nonlocal interrupted
        interrupted = True

    prev_handler = signal.signal(signal.SIGINT, defer)
    try:
        for tmp, name in zip(tmps, names):
            os.replace(tmp, save_path / name)
        # the renames themselves reach the disk once the directory is synced
        dir_fd = os.open(save_path, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    if interrupted:
        raise KeyboardInterrupt


def train(
    config: GPTTrainConfig,
    model_config: GPTConfig,
    tokenizer: dtok.bpe.Tokenizer,
    model: GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., BlockMask],
) -> tuple[int, int]:
    save_path = pathlib.Path(config.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    batch = PinnedBatch(config.n_batch, model_config.max_context_len)

    start_step = 0
    epoch = 0
    total_input_bytes = 0
    train_loader = dtron.loader.BFDLoader(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        datasets=config.train_datasets,
        n_batch=config.n_batch,
        max_context_len=model_config.max_context_len,
    )
    eval_loader = dtron.loader.BFDLoader(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        datasets=config.eval_datasets,
        n_batch=config.n_batch,
        max_context_len=model_config.max_context_len,
    )
    state_path = save_path / "state.json"
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as file:
            state = json.load(file)
        start_step = state["step"]
        epoch = state["epoch"]
        total_input_bytes = state["total_input_bytes"]
        train_loader.load_state(tuple(state["train_loader"]))
        eval_loader.load_state(tuple(state["eval_loader"]))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    optim_path = save_path / "optim.pt"
    if optim_path.exists():
        optim_state = torch.load(
            save_path / "optim.pt",
            map_location=model_config.device,
            weights_only=True,
        )

        # adamw keeps its scalar step counts on cpu, the rest stays on device
        for param_state in optim_state["state"].values():
            param_state["step"] = param_state["step"].cpu()
        optimizer.load_state_dict(optim_state)

        del optim_state

    encoded_tasks = [
        dtron.core_eval.encode_task(
            task=task,
            seed=config.eval_core_seed,
            max_items=config.eval_core_max_items,
            tokenizer=tokenizer,
            max_context_len=model_config.max_context_len,
            device=model_config.device,
            rank=0,
            world_size=1,
        )
        for task in dtron.core_eval.load_tasks(config.core_eval_path)
    ]
    core_loader = dtron.core_eval.TaskLoader(
        config.n_batch, model_config.max_context_len, model_config.vocab_size
    )

    model.train()
    with Progress() as progress:
        # starts at start_step, so a resumed run shows where it left off
        train_task = progress.add_task(
            "train", total=config.train_steps, completed=start_step
        )
        # step 0 only evaluates the initial model, with no optimizer step; a
        # resumed run already did its start_step, evals included
        first_step = 0 if start_step == 0 else start_step + 1
        for opt_step in range(first_step, config.train_steps + 1):
            if opt_step > 0:
                for _ in range(config.grad_accum_every):
                    batch.wait()
                    n_tokens, n_input_bytes, _ = train_loader.next(
                        batch.input, batch.target, batch.doc_ids
                    )

                    # the shards are spent: an all padding batch has no loss to
                    # train on, so start the next epoch
                    if n_tokens == 0:
                        train_loader.reset()
                        epoch += 1
                        _, n_input_bytes, _ = train_loader.next(
                            batch.input, batch.target, batch.doc_ids
                        )
                    total_input_bytes += n_input_bytes

                    input_gpu, target_gpu, doc_ids_gpu = batch.to(model_config.device)

                    window_mask, full_mask = make_masks(
                        doc_ids_gpu, model_config.window_size, create_mask
                    )

                    logits = compiled_model(input_gpu, window_mask, full_mask)
                    loss = F.cross_entropy(
                        logits.view(-1, model_config.vocab_size),
                        target_gpu.view(-1),
                        ignore_index=model_config.vocab_size,
                    )
                    # scaled so the summed gradient is the mean over the micro batches
                    (loss / config.grad_accum_every).backward()

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if opt_step % config.eval_bpb_every == 0:
                bpb = eval_bpb(
                    model_config,
                    model,
                    compiled_model,
                    create_mask,
                    batch,
                    config.eval_bpb_steps,
                    eval_loader,
                    progress,
                )

                record = {
                    "step": opt_step,
                    "total_input_bytes": total_input_bytes,
                    "bpb": bpb,
                }
                with open(save_path / "bpb.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")

            if opt_step % config.eval_core_every == 0:
                core = eval_core(
                    model_config,
                    model,
                    compiled_model,
                    create_mask,
                    batch,
                    encoded_tasks,
                    core_loader,
                    progress,
                )
                record = {
                    "step": opt_step,
                    "total_input_bytes": total_input_bytes,
                    "core": core,
                }
                with open(save_path / "core.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")

            if opt_step > 0 and opt_step % config.save_every == 0:
                save_checkpoint(
                    save_path,
                    model.state_dict(),
                    optimizer.state_dict(),
                    {
                        "step": opt_step,
                        "epoch": epoch,
                        "total_input_bytes": total_input_bytes,
                        "train_loader": train_loader.state(),
                        "eval_loader": eval_loader.state(),
                    },
                )

            if opt_step > 0:
                progress.advance(train_task)

    return max(start_step, config.train_steps), total_input_bytes


@dataclasses.dataclass(frozen=True)
class GPTConfig:
    dtype: torch.dtype
    device: typing.Literal["cpu", "cuda", "mps"]

    max_context_len: int
    vocab_size: int
    emb_dim: int
    n_layers: int
    n_head: int
    gqa_ratio: int
    # Every `window_period`-th layer is full attention
    # the rest are windowed.
    window_period: int
    window_size: int
    rope_base: float

    @property
    def head_dim(self) -> int:
        return self.emb_dim // self.n_head

    @property
    def n_kv_head(self) -> int:
        return self.n_head // self.gqa_ratio

    @property
    def is_fulls(self) -> list[bool]:
        return [(i + 1) % self.window_period == 0 for i in range(self.n_layers)]

    def __post_init__(self):
        if self.emb_dim % self.n_head != 0:
            raise ValueError(
                f"emb_dim {self.emb_dim} is not divisible by n_head {self.n_head}"
            )

        if self.n_head % self.gqa_ratio != 0:
            raise ValueError(
                f"n_head {self.n_head} is not divisible by gqa_ratio {self.gqa_ratio}"
            )


@typing.final
class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # Full-attention layers get no positional signal; windowed layers get rope.
        self.is_fulls = config.is_fulls

        self.tok_embs = nn.Embedding(
            config.vocab_size + 1, config.emb_dim, padding_idx=config.vocab_size
        )
        self.attns = nn.ModuleList(
            Attention(config, use_rope=not full) for full in self.is_fulls
        )
        self.ffns = nn.ModuleList(FeedForward(config) for _ in range(config.n_layers))
        self.lm_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

        # placeholder, filled in by rope_tables
        shape = (1, config.max_context_len, 1, config.head_dim // 2)
        self.register_buffer(
            "rope_cos", torch.empty(shape, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "rope_sin", torch.empty(shape, dtype=torch.float32), persistent=False
        )

    @torch.no_grad()
    def rope_tables(self):
        """Fill the rope buffers. They are not in the checkpoint, so a model
        loaded from one needs this, not the whole of init_weights."""
        c = self.config
        channel_range = torch.arange(
            0, c.head_dim, 2, dtype=torch.float32, device=c.device
        )
        inv_freq = 1.0 / (c.rope_base ** (channel_range / c.head_dim))
        pos = torch.arange(c.max_context_len, dtype=torch.float32, device=c.device)
        freqs = torch.outer(pos, inv_freq)
        shape = (1, c.max_context_len, 1, c.head_dim // 2)
        self.rope_cos.copy_(torch.cos(freqs).view(shape))
        self.rope_sin.copy_(torch.sin(freqs).view(shape))

    @torch.no_grad()
    def init_weights(self, rng: torch.Generator):
        # gotten from nanochat
        torch.nn.init.normal_(self.tok_embs.weight, mean=0.0, std=0.8, generator=rng)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001, generator=rng)

        s = 3**0.5 * self.config.emb_dim**-0.5
        for attn, ffn in zip(self.attns, self.ffns):
            torch.nn.init.uniform_(attn.wqkv.weight, -s, s, generator=rng)
            torch.nn.init.zeros_(attn.wo.weight)
            torch.nn.init.zeros_(attn.sinks)

            torch.nn.init.uniform_(ffn.up_proj.weight, -s * 0.4, s * 0.4, generator=rng)
            torch.nn.init.zeros_(ffn.down_proj.weight)

        self.rope_tables()

    @typing.override
    def forward(
        self,
        idx: torch.Tensor,
        window_mask: BlockMask,
        full_mask: BlockMask,
        cache: KVCache | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """With a cache, idx holds the tokens at [pos, pos + T) and their keys
        and values are written into it. The masks must be KVCache.masks(pos, T).

        pos is a 0-d int64 tensor on the device, so a compiled forward does not
        specialize on it and recompile every decode step.
        """
        out: torch.Tensor = self.tok_embs(idx)

        context_len = idx.shape[1]
        if cache is None:
            cos = self.rope_cos[:, :context_len]
            sin = self.rope_sin[:, :context_len]
            positions = None
        else:
            assert pos is not None
            positions = pos + torch.arange(context_len, device=idx.device)
            cos = self.rope_cos[:, positions]
            sin = self.rope_sin[:, positions]

        for i, (is_full, attn, ffn) in enumerate(
            zip(self.is_fulls, self.attns, self.ffns)
        ):
            mask = full_mask if is_full else window_mask
            kv_cache = None if cache is None else (cache.k[i], cache.v[i])

            out = out + attn(mask, norm(out), cos, sin, kv_cache, positions)
            out = out + ffn(norm(out))

        out = self.lm_head(norm(out))
        return out


@typing.final
class KVCache:
    """Per layer keys and values, after rope and norm.

    Full layers keep every position. Windowed layers only ever see the last
    window_size positions, so they keep a ring of that many slots: position p
    lives in slot p % ring_len.
    """

    def __init__(
        self,
        config: GPTConfig,
        n_batch: int,
        create_mask: typing.Callable[..., BlockMask],
    ) -> None:
        self.config = config
        self.create_mask = create_mask
        self.ring_len = min(config.window_size, config.max_context_len)
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        for is_full in config.is_fulls:
            cache_len = config.max_context_len if is_full else self.ring_len
            shape = (n_batch, config.n_kv_head, cache_len, config.head_dim)
            self.k.append(torch.zeros(shape, dtype=config.dtype, device=config.device))
            self.v.append(torch.zeros(shape, dtype=config.dtype, device=config.device))

        # the causal mask over the whole cache, sliced a row at a time for
        # decoding; a batch of 1 broadcasts over n_batch
        self.full_mask = create_mask(
            causal,
            1,
            None,
            config.max_context_len,
            config.max_context_len,
            device=config.device,
        )

        # every block of the ring is listed as partial, so flex evaluates the
        # ring mask_mod on every slot rather than trusting a block layout
        block_size = self.full_mask.BLOCK_SIZE[1]
        n_ring_blocks = (self.ring_len - 1) // block_size + 1
        self.ring_num_blocks = torch.full(
            (1, 1, 1), n_ring_blocks, dtype=torch.int32, device=config.device
        )
        self.ring_indices = torch.arange(
            n_ring_blocks, dtype=torch.int32, device=config.device
        ).view(1, 1, 1, n_ring_blocks)

    def masks(self, pos: torch.Tensor, context_len: int) -> tuple[BlockMask, BlockMask]:
        """The window and full masks for the tokens at [pos, pos + context_len).

        Several tokens are a prefill, which must start at pos 0: it attends
        over its own keys with the training masks, as a ring cannot hold a
        prompt longer than the window while that prompt still reads from it.
        A single token decodes against the caches.
        """
        if context_len > 1:
            if int(pos) != 0:
                raise ValueError(
                    f"{context_len} tokens at pos {int(pos)}: only a prefill at "
                    "pos 0 may hold several tokens"
                )
            window_mod = and_masks(causal, windowed(self.config.window_size))
            window = self.create_mask(
                window_mod, 1, None, context_len, context_len, device=self.config.device
            )
            full = self.create_mask(
                causal, 1, None, context_len, context_len, device=self.config.device
            )
            return window, full

        return self._ring_row(pos), self._full_row(pos)

    def _full_row(self, pos: torch.Tensor) -> BlockMask:
        """Row pos of the full mask; the block row holding it, with mask_mod
        shifted, since the query indices flex passes are relative to it."""
        block = (pos // self.full_mask.BLOCK_SIZE[0]).view(1)
        row = self.full_mask[:, :, block]
        base_mod = self.full_mask.mask_mod

        def offset_mod(b, h, q, kv):
            return base_mod(b, h, q + pos, kv)

        row.mask_mod = offset_mod
        row.seq_lengths = (1, self.full_mask.seq_lengths[1])
        return row

    def _ring_row(self, pos: torch.Tensor) -> BlockMask:
        """The query at pos over the ring. Slot s holds the latest position at
        or before pos that is s mod ring_len, which is causal and inside the
        window by construction, so a slot is only masked if not written yet:
        slots fill in order, so slot s is written once pos reaches s."""

        def ring_mod(b, h, q, kv):
            return kv <= q + pos

        return BlockMask.from_kv_blocks(
            self.ring_num_blocks,
            self.ring_indices,
            BLOCK_SIZE=self.full_mask.BLOCK_SIZE,
            mask_mod=ring_mod,
            seq_lengths=(1, self.ring_len),
        )


@torch.no_grad()
def generate_stream(
    model: GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., BlockMask],
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    rng: torch.Generator | None = None,
) -> typing.Iterator[torch.Tensor]:
    """Extend prompt, a 1D tensor of token ids, by up to max_new_tokens, each
    picked by argmax at temperature 0, otherwise drawn from the softmax of
    logits / temperature cut to the top_k most likely, and yielded as a 0-d
    tensor as soon as it is drawn; stop iterating to stop early. rng, on the
    prompt's device, makes the draws reproducible.

    The prompt is prefilled by model, eager, since every prompt length would
    be a new shape to compile; each one token decode step has the same shapes
    and runs on compiled_model. A compiled prefill would also hit a torch
    2.13/2.14 flex_attention bug: with gqa, prompts of 128 / gqa_ratio to 127
    tokens pick the flex decoding kernel, which then finds no valid config.
    """
    prompt_len = prompt.shape[0]
    if prompt_len + max_new_tokens > model.config.max_context_len:
        raise ValueError(
            f"prompt {prompt_len} + max_new_tokens {max_new_tokens} exceeds "
            f"max_context_len {model.config.max_context_len}"
        )
    if temperature < 0.0:
        raise ValueError(f"temperature {temperature} is negative")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k {top_k} is less than 1")

    cache = KVCache(model.config, n_batch=1, create_mask=create_mask)

    # prefill the whole prompt at once, then decode one token at a time
    pos = torch.zeros((), dtype=torch.int64, device=prompt.device)
    logits = model(prompt[None], *cache.masks(pos, prompt_len), cache, pos)
    pos += prompt_len
    for i in range(max_new_tokens):
        last = logits[0, -1]
        if temperature == 0.0:
            token = last.argmax()
        else:
            last = last.float() / temperature
            if top_k is not None:
                kth = torch.topk(last, min(top_k, last.shape[-1])).values[-1]
                last = last.masked_fill(last < kth, float("-inf"))
            probs = torch.softmax(last, dim=-1)
            token = torch.multinomial(probs, 1, generator=rng)[0]
        token = token.to(prompt.dtype)
        yield token
        if i + 1 < max_new_tokens:
            masks = cache.masks(pos, 1)
            logits = compiled_model(token.view(1, 1), *masks, cache, pos)
            pos += 1


def generate(
    model: GPT,
    compiled_model: typing.Callable[..., torch.Tensor],
    create_mask: typing.Callable[..., BlockMask],
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """All max_new_tokens of generate_stream, as a 1D tensor."""
    tokens = list(
        generate_stream(
            model,
            compiled_model,
            create_mask,
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            rng,
        )
    )
    if not tokens:
        return torch.empty(0, dtype=prompt.dtype, device=prompt.device)
    return torch.stack(tokens)


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


@typing.final
class Attention(nn.Module):
    def __init__(self, config: GPTConfig, use_rope: bool) -> None:
        super().__init__()

        self.use_rope = use_rope
        self.c = config

        self.head_dim = config.head_dim
        total_head_dim = (config.n_head + 2 * config.n_kv_head) * self.head_dim
        self.wqkv = nn.Linear(config.emb_dim, total_head_dim, bias=False)
        self.wo = nn.Linear(config.emb_dim, config.emb_dim, bias=False)
        self.sinks = nn.Parameter(
            torch.empty(1, self.c.n_head, 1, 1, dtype=torch.float32)
        )

    @typing.override
    def forward(
        self,
        mask: BlockMask,
        embs: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv_size = self.c.n_kv_head * self.c.head_dim
        n_batch, context_len, _ = embs.shape
        q, k, v = self.wqkv(embs).split([self.c.emb_dim, kv_size, kv_size], dim=-1)

        q = q.view(n_batch, context_len, self.c.n_head, self.c.head_dim)
        v = v.view(n_batch, context_len, self.c.n_kv_head, self.c.head_dim)
        k = k.view(n_batch, context_len, self.c.n_kv_head, self.c.head_dim)

        if self.use_rope:
            q = self.apply_rope(q, cos, sin)
            k = self.apply_rope(k, cos, sin)

        q = norm(q).transpose(1, 2)
        k = norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            assert positions is not None
            k_cache, v_cache = kv_cache
            cache_len = k_cache.shape[2]
            # a ring keeps only its last cache_len positions; writing more
            # would hit a slot twice, with no telling which write lands
            n = min(context_len, cache_len)
            slots = positions[-n:] % cache_len
            k_cache.index_copy_(2, slots, k[:, :, -n:])
            v_cache.index_copy_(2, slots, v[:, :, -n:])
            # a decode step reads the cache; a prefill, at pos 0 as
            # KVCache.masks enforces, attends over its own keys as in training
            if context_len == 1:
                k, v = k_cache, v_cache

        out, aux = flex_attention(
            q,
            k,
            v,
            block_mask=mask,
            enable_gqa=(self.c.n_head != self.c.n_kv_head),
            return_aux=AuxRequest(lse=True),
        )

        lse = aux.lse.unsqueeze(-1)
        renorm = torch.sigmoid(lse - self.sinks).to(out.dtype)
        out = out * renorm

        # out projection
        out = out.transpose(1, 2).contiguous()
        out = out.view(n_batch, context_len, self.c.emb_dim)
        out = self.wo(out)

        return out

    def apply_rope(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: (B, T, n_head, head_dim), cos/sin: (T, head_dim // 2).
        # Rotation is done in fp32; bf16 here costs long-range precision.
        x1, x2 = x.chunk(2, dim=-1)
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.to(x.dtype)


@typing.final
class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.emb_dim, 4 * config.emb_dim, bias=False)
        self.down_proj = nn.Linear(4 * config.emb_dim, config.emb_dim, bias=False)

    @typing.override
    def forward(self, embs: torch.Tensor) -> torch.Tensor:
        out = self.up_proj(embs)
        out = F.relu(out).square()
        out = self.down_proj(out)
        return out
