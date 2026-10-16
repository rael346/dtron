import dataclasses
import functools
import itertools
import json
import math
import pathlib
import typing

import dtok.bpe
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    and_masks,
    flex_attention,
)

import dtron.core_eval


@typing.final
class PinnedBatch:
    """Pinned host buffers a loader packs into, copied to the device async."""

    def __init__(self, n_batch: int, max_context_len: int) -> None:
        self.input = torch.empty(
            n_batch, max_context_len, dtype=torch.int32, pin_memory=True
        )
        self.target = torch.empty(
            n_batch * max_context_len, dtype=torch.int64, pin_memory=True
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


def make_masks(
    doc_ids: torch.Tensor,
    window_size: int,
    create_mask: typing.Callable[..., BlockMask],
) -> tuple[BlockMask, BlockMask]:
    n_batch, context_len = doc_ids.shape

    def causal(b, h, q, kv):
        return q >= kv

    def same_doc(b, h, q, kv):
        return doc_ids[b, q] == doc_ids[b, kv]

    def kv_not_pad(b, h, q, kv):
        return doc_ids[b, kv] >= 0

    def windowed(b, h, q, kv):
        return q - kv < window_size

    full = create_mask(
        mask_mod=and_masks(causal, same_doc, kv_not_pad),
        B=n_batch,
        H=None,
        Q_LEN=context_len,
        KV_LEN=context_len,
        device=doc_ids.device,
    )
    window = create_mask(
        mask_mod=and_masks(causal, same_doc, kv_not_pad, windowed),
        B=n_batch,
        H=None,
        Q_LEN=context_len,
        KV_LEN=context_len,
        device=doc_ids.device,
    )
    return window, full


@dataclasses.dataclass(frozen=True)
class GPTEvalConfig:
    n_batch: int
    dataset_path: str
    eval_shard_range: tuple[int, int]
    loader_buffer_cap: int
    core_eval_path: str

    # -1 for every item of every task
    core_max_items: int
    core_seed: int


@typing.final
class GPTEvaluator:
    """bpb over the eval shards and CORE accuracy, at its own batch size."""

    def __init__(
        self,
        model: GPT,
        model_config: GPTConfig,
        config: GPTEvalConfig,
        tokenizer: dtok.bpe.Tokenizer,
        compiled_model: typing.Callable[..., torch.Tensor],
        create_mask: typing.Callable[..., BlockMask],
    ) -> None:
        self.model = model
        self.compiled_model = compiled_model
        self.model_config = model_config
        self.create_mask = create_mask

        self.eval_loader = dtok.bpe.BFDLoader(
            dataset_path=config.dataset_path,
            tokenizer=tokenizer,
            shard_range=config.eval_shard_range,
            buffer_cap=config.loader_buffer_cap,
            n_batch=config.n_batch,
            max_context_len=model_config.max_context_len,
        )

        # no ddp yet: this process evaluates the whole subset
        rank, world_size = 0, 1
        self.core_encoded: list[dtron.core_eval.EncodedTask] = []
        for task in dtron.core_eval.load_tasks(config.core_eval_path):
            item_indices = dtron.core_eval.select_items(
                len(task.items),
                config.core_max_items,
                config.core_seed,
                task.label,
                rank,
                world_size,
            )
            self.core_encoded.append(
                dtron.core_eval.encode_task(
                    task,
                    item_indices,
                    config.core_seed,
                    tokenizer,
                    model_config.max_context_len,
                    model_config.device,
                )
            )
        self.core_loader = dtron.core_eval.TaskLoader(
            config.n_batch, model_config.max_context_len, model_config.vocab_size
        )

    def state(self) -> tuple[int, int, list[int]]:
        return self.eval_loader.state()

    def load_state(self, state: tuple[int, int, list[int]]):
        self.eval_loader.load_state(state)

    @staticmethod
    def eval_mode[**P, R](
        fn: typing.Callable[typing.Concatenate[GPTEvaluator, P], R],
    ) -> typing.Callable[typing.Concatenate[GPTEvaluator, P], R]:
        """Run a method with the model in eval mode, restoring the previous
        mode afterwards (so nested calls and exceptions are safe)."""

        @functools.wraps(fn)
        def wrapper(self: GPTEvaluator, *args: P.args, **kwargs: P.kwargs) -> R:
            was_training = self.model.training

            self.model.eval()
            result = fn(self, *args, **kwargs)
            self.model.train(was_training)

            return result

        return wrapper

    def forward(self, input: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        window_mask, full_mask = make_masks(
            doc_ids, self.model_config.window_size, self.create_mask
        )
        return self.compiled_model(input, window_mask, full_mask)

    @torch.no_grad()
    @eval_mode
    def eval_bpb(self, batch: PinnedBatch, n_steps: int | None) -> float:
        """bpb over n_steps batches, starting the shards over whenever they run
        out, or over the rest of the pass for None."""
        total_nats = torch.zeros(
            (), dtype=torch.float32, device=self.model_config.device
        )
        total_bytes = 0
        first_special = self.model_config.vocab_size - len(dtok.bpe.SPECIALS)

        for _ in itertools.count() if n_steps is None else range(n_steps):
            batch.wait()
            n_tokens, _, n_bytes = self.eval_loader.next(
                batch.input, batch.target, batch.doc_ids
            )
            if n_tokens == 0:
                if n_steps is None:
                    break
                self.eval_loader.reset()
                n_tokens, _, n_bytes = self.eval_loader.next(
                    batch.input, batch.target, batch.doc_ids
                )
            total_bytes += n_bytes

            input_gpu, target_gpu, doc_ids_gpu = batch.to(self.model_config.device)
            logits = self.forward(input_gpu, doc_ids_gpu)

            # reduction="none" because each token is weighted by its own
            # byte length; ignored slots already come back as 0.
            loss = F.cross_entropy(
                logits.view(-1, self.model_config.vocab_size),
                target_gpu,
                ignore_index=self.model_config.vocab_size,
                reduction="none",
            )

            total_nats += (loss.float() * (target_gpu < first_special)).sum()

        return total_nats.item() / (math.log(2) * total_bytes)

    @torch.no_grad()
    @eval_mode
    def eval_core(self, batch: PinnedBatch) -> dict[str, float]:
        """Accuracy of every CORE task, each prompt packed as its own doc."""
        device = self.model_config.device
        vocab_size = self.model_config.vocab_size

        # (n_tasks, 2) of [n_correct, n_items]: summed across ranks under ddp
        tallies = torch.zeros(len(self.core_encoded), 2, device=device)
        for t, encoded in enumerate(self.core_encoded):
            n_items = len(encoded.item_indices)
            self.core_loader.load(encoded)
            n_seqs = len(self.core_loader.seq_lens)

            # the last bucket collects padding and is never read as a prompt
            sums = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)
            counts = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)
            misses = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)

            while True:
                # the loader writes the pinned buffers a prior H2D may still read
                batch.wait()
                if not self.core_loader.next(batch.input, batch.target, batch.doc_ids):
                    break

                input_gpu, target_gpu, doc_ids_gpu = batch.to(device)
                logits = self.forward(input_gpu, doc_ids_gpu).view(-1, vocab_size)

                loss = F.cross_entropy(
                    logits,
                    target_gpu,
                    ignore_index=vocab_size,
                    reduction="none",
                )
                valid = (target_gpu != vocab_size).float()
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

        tallies = tallies.tolist()
        return {
            encoded.task.label: n_correct / max(n_total, 1)
            for encoded, (n_correct, n_total) in zip(self.core_encoded, tallies)
        }


@dataclasses.dataclass(frozen=True)
class GPTTrainConfig:
    save_path: str
    # optimizer steps between state saves
    save_every: int

    dataset_path: str
    train_shard_range: tuple[int, int]
    eval_shard_range: tuple[int, int]
    loader_buffer_cap: int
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


@typing.final
class GPTTrainer:
    def __init__(
        self,
        config: GPTTrainConfig,
        model_config: GPTConfig,
        tokenizer: dtok.bpe.Tokenizer,
        model: GPT,
        compiled_model: typing.Callable[..., torch.Tensor],
        create_mask: typing.Callable[..., BlockMask],
    ) -> None:
        self.config = config
        self.model_config = model_config

        self.tokenizer = tokenizer

        self.train_loader = dtok.bpe.BFDLoader(
            dataset_path=config.dataset_path,
            tokenizer=self.tokenizer,
            shard_range=config.train_shard_range,
            buffer_cap=config.loader_buffer_cap,
            n_batch=config.n_batch,
            max_context_len=model_config.max_context_len,
        )

        self.model = model
        self.compiled_model = compiled_model
        self.create_mask = create_mask

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate
        )

        self.batch = PinnedBatch(config.n_batch, model_config.max_context_len)

        eval_config = GPTEvalConfig(
            n_batch=config.n_batch,
            dataset_path=config.dataset_path,
            eval_shard_range=config.eval_shard_range,
            loader_buffer_cap=config.loader_buffer_cap,
            core_eval_path=config.core_eval_path,
            core_max_items=config.eval_core_max_items,
            core_seed=config.eval_core_seed,
        )

        # shares the compiled model: same batch size, so no new graph
        self.evaluator = GPTEvaluator(
            model=self.model,
            model_config=model_config,
            config=eval_config,
            tokenizer=self.tokenizer,
            compiled_model=self.compiled_model,
            create_mask=create_mask,
        )

        # the last finished optimizer step
        self.step = 0
        # full passes over the train shards before the current one
        self.epoch = 0
        self.total_input_bytes = 0

    def save_state(self):
        root_path = pathlib.Path(self.config.save_path)
        root_path.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), root_path / "model.pt")
        torch.save(self.optimizer.state_dict(), root_path / "optim.pt")

        state_path = root_path / "state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as file:
            state = {
                "step": self.step,
                "epoch": self.epoch,
                "total_input_bytes": self.total_input_bytes,
                "train_loader": self.train_loader.state(),
                "eval_loader": self.evaluator.state(),
            }
            json.dump(state, file, indent=4)

    def load_state(self):
        root_path = pathlib.Path(self.config.save_path)

        model_weights = torch.load(
            root_path / "model.pt",
            map_location=self.model_config.device,
            weights_only=True,
        )
        self.model.load_state_dict(model_weights)

        optim_state = torch.load(
            root_path / "optim.pt",
            map_location=self.model_config.device,
            weights_only=True,
        )
        # adamw keeps its scalar step counts on cpu, the rest stays on device
        for param_state in optim_state["state"].values():
            param_state["step"] = param_state["step"].cpu()
        self.optimizer.load_state_dict(optim_state)

        with open(root_path / "state.json", "r", encoding="utf-8") as file:
            state = json.load(file)
        self.step = state["step"]
        self.epoch = state["epoch"]
        self.total_input_bytes = state["total_input_bytes"]
        self.train_loader.load_state(tuple(state["train_loader"]))
        self.evaluator.load_state(tuple(state["eval_loader"]))

    def train(self):
        for step in range(self.step + 1, self.config.train_steps + 1):
            for _ in range(self.config.grad_accum_every):
                self.batch.wait()
                n_tokens, n_input_bytes, _ = self.train_loader.next(
                    self.batch.input, self.batch.target, self.batch.doc_ids
                )

                # the shards are spent: an all padding batch has no loss to
                # train on, so start the next epoch
                if n_tokens == 0:
                    self.train_loader.reset()
                    self.epoch += 1
                    _, n_input_bytes, _ = self.train_loader.next(
                        self.batch.input, self.batch.target, self.batch.doc_ids
                    )
                self.total_input_bytes += n_input_bytes

                input_gpu, target_gpu, doc_ids_gpu = self.batch.to(
                    self.model_config.device
                )

                window_mask, full_mask = make_masks(
                    doc_ids_gpu, self.model_config.window_size, self.create_mask
                )

                logits = self.compiled_model(input_gpu, window_mask, full_mask)
                loss = F.cross_entropy(
                    logits.view(-1, self.model_config.vocab_size),
                    target_gpu,
                    ignore_index=self.model_config.vocab_size,
                )
                # scaled so the summed gradient is the mean over the micro batches
                (loss / self.config.grad_accum_every).backward()

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step = step

            if step % self.config.eval_bpb_every == 0:
                bpb = self.evaluator.eval_bpb(self.batch, self.config.eval_bpb_steps)
                self.log_metric("bpb", bpb)

            if step % self.config.eval_core_every == 0:
                core = self.evaluator.eval_core(self.batch)
                self.log_metric("core", core)

            if step % self.config.save_every == 0:
                self.save_state()

    def log_metric(self, name: str, value: float | dict[str, float]):
        record = {
            "step": self.step,
            "total_input_bytes": self.total_input_bytes,
            name: value,
        }
        path = pathlib.Path(self.config.save_path) / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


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
        self.is_fulls = [
            (i + 1) % config.window_period == 0 for i in range(config.n_layers)
        ]

        self.tok_embs = nn.Embedding(
            config.vocab_size + 1, config.emb_dim, padding_idx=config.vocab_size
        )
        self.attns = nn.ModuleList(
            Attention(config, use_rope=not full) for full in self.is_fulls
        )
        self.ffns = nn.ModuleList(FeedForward(config) for _ in range(config.n_layers))
        self.lm_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

        # placeholder, filled in by init_weights
        shape = (1, config.max_context_len, 1, config.head_dim // 2)
        self.register_buffer(
            "rope_cos", torch.empty(shape, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "rope_sin", torch.empty(shape, dtype=torch.float32), persistent=False
        )

    def rope_tables(
        self, device: typing.Literal["cpu", "cuda", "mps"]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        channel_range = torch.arange(
            0, c.head_dim, 2, dtype=torch.float32, device=device
        )
        inv_freq = 1.0 / (c.rope_base ** (channel_range / c.head_dim))
        pos = torch.arange(c.max_context_len, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cos(freqs).view(1, c.max_context_len, 1, c.head_dim // 2)
        sin = torch.sin(freqs).view(1, c.max_context_len, 1, c.head_dim // 2)
        return cos, sin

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

        cos, sin = self.rope_tables(self.config.device)
        self.rope_cos.copy_(cos)
        self.rope_sin.copy_(sin)

    @typing.override
    def forward(
        self, idx: torch.Tensor, window_mask: BlockMask, full_mask: BlockMask
    ) -> torch.Tensor:
        out: torch.Tensor = self.tok_embs(idx)

        context_len = idx.shape[1]
        cos = self.rope_cos[:, :context_len]
        sin = self.rope_sin[:, :context_len]

        for is_full, attn, ffn in zip(self.is_fulls, self.attns, self.ffns):
            mask = full_mask if is_full else window_mask

            out = out + attn(mask, norm(out), cos, sin)
            out = out + ffn(norm(out))

        out = self.lm_head(norm(out))
        return out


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
