import contextlib
import dataclasses
import functools
import math
import random
import typing

import dtok.bpe
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    and_masks,
    create_block_mask,
    flex_attention,
)

import dtron.core_eval


@dataclasses.dataclass(frozen=True)
class GPTTrainConfig:
    merge_path: str
    tokenizer_threads: int

    dataset_path: str
    train_shard_range: tuple[int, int]
    eval_shard_range: tuple[int, int]
    loader_buffer_cap: int

    learning_rate: float
    train_steps: int

    core_eval_path: str
    eval_core_every: int
    # items scored per task, -1 for all of them
    eval_core_max_items: int
    eval_bpb_every: int
    eval_bpb_steps: int


@typing.final
class GPTTrainer:
    @staticmethod
    def eval_mode[**P, R](
        fn: typing.Callable[typing.Concatenate[GPTTrainer, P], R],
    ) -> typing.Callable[typing.Concatenate[GPTTrainer, P], R]:
        """Run a method with the model in eval mode, restoring the previous
        mode afterwards (so nested calls and exceptions are safe)."""

        @functools.wraps(fn)
        def wrapper(self: GPTTrainer, *args: P.args, **kwargs: P.kwargs) -> R:
            was_training = self.model.training

            self.model.eval()
            result = fn(self, *args, **kwargs)
            self.model.train(was_training)

            return result

        return wrapper

    def __init__(self, config: GPTTrainConfig, model_config: GPTConfig) -> None:
        self.config = config
        self.model_config = model_config

        def read_merge(line: str):
            splits = line.split(" ")
            return (int(splits[0]), int(splits[1]))

        with open(config.merge_path, "r") as f:
            merges = [read_merge(line) for line in f]
        merges = merges[: model_config.vocab_size - 256 - len(dtok.bpe.SPECIALS)]

        self.tokenizer = dtok.bpe.Tokenizer(merges, n_threads=config.tokenizer_threads)

        self.train_loader = dtok.bpe.BFDLoader(
            dataset_path=config.dataset_path,
            tokenizer=self.tokenizer,
            shard_range=config.train_shard_range,
            buffer_cap=config.loader_buffer_cap,
            n_batch=model_config.n_batch,
            max_context_len=model_config.max_context_len,
        )

        self.eval_loader = dtok.bpe.BFDLoader(
            dataset_path=config.dataset_path,
            tokenizer=self.tokenizer,
            shard_range=config.eval_shard_range,
            buffer_cap=config.loader_buffer_cap,
            n_batch=model_config.n_batch,
            max_context_len=model_config.max_context_len,
        )

        @contextlib.contextmanager
        def default_dtype(dtype: torch.dtype):
            prev = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                yield
            finally:
                torch.set_default_dtype(prev)

        with torch.device("meta"), default_dtype(model_config.dtype):
            self.model = GPT(model_config)
        self.model.to_empty(device=model_config.device)
        self.model.init_weights()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate
        )

        self.compiled_model = torch.compile(self.model, dynamic=False, fullgraph=True)

        self.compiled_create_block_mask = torch.compile(create_block_mask)

        self.input = torch.empty(
            model_config.n_batch,
            model_config.max_context_len,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.target = torch.empty(
            model_config.n_batch * model_config.max_context_len,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.doc_ids = torch.empty(
            model_config.n_batch,
            model_config.max_context_len,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )

        self.copy_done = torch.cuda.Event()

        self.core_tasks = dtron.core_eval.load_tasks(config.core_eval_path)

    @torch.no_grad()
    @eval_mode
    def eval_bpb(self):
        total_nats = torch.zeros(
            (), dtype=torch.float32, device=self.model_config.device
        )
        total_bytes = 0
        first_special = self.model_config.vocab_size - len(dtok.bpe.SPECIALS)

        for _ in range(self.config.eval_bpb_steps):
            self.copy_done.synchronize()
            _, _, n_bytes = self.eval_loader.next(self.input, self.target, self.doc_ids)
            total_bytes += n_bytes

            input_gpu = self.input.to(self.model_config.device, non_blocking=True)
            target_gpu = self.target.to(self.model_config.device, non_blocking=True)
            doc_ids_gpu = self.doc_ids.to(self.model_config.device, non_blocking=True)
            self.copy_done.record()

            window_mask, full_mask = self.make_masks(doc_ids_gpu)
            logits = self.compiled_model(input_gpu, window_mask, full_mask)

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
    def eval_core(self) -> dict[str, float]:
        """Accuracy of every CORE task, each prompt packed as its own doc."""
        device = self.model_config.device
        vocab_size = self.model_config.vocab_size

        # a fixed seed gives every eval the same fewshots
        loader = dtron.core_eval.TaskLoader(
            self.model_config.n_batch,
            self.model_config.max_context_len,
            vocab_size,
            self.tokenizer,
            random.Random(42),
        )

        accs: dict[str, float] = {}
        for task in self.core_tasks:
            n_items = len(task.items)
            if self.config.eval_core_max_items != -1:
                n_items = min(n_items, self.config.eval_core_max_items)
            loader.load_new_task(task, (0, n_items))
            n_seqs = len(loader.seq_lens)

            # the last bucket collects padding and is never read as a prompt
            sums = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)
            counts = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)
            misses = torch.zeros(n_seqs + 1, dtype=torch.float32, device=device)

            while True:
                # the loader writes the pinned buffers a prior H2D may still read
                self.copy_done.synchronize()
                if not loader.next(self.input, self.target, self.doc_ids):
                    break

                input_gpu = self.input.to(device, non_blocking=True)
                target_gpu = self.target.to(device, non_blocking=True)
                doc_ids_gpu = self.doc_ids.to(device, non_blocking=True)
                self.copy_done.record()

                window_mask, full_mask = self.make_masks(doc_ids_gpu)
                logits = self.compiled_model(input_gpu, window_mask, full_mask)
                logits = logits.view(-1, vocab_size)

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

            correct = torch.empty(0)
            match task.type:
                case "LM":
                    correct = misses[:n_seqs] == 0
                case "MC" | "schema":
                    mean = (sums[:n_seqs] / counts[:n_seqs]).view(n_items, -1)
                    gold = torch.tensor(
                        [item.gold for item in task.items[:n_items]], device=device
                    )
                    correct = mean.argmin(-1) == gold

            accs[task.label] = correct.float().mean().item()

        return accs

    def train(self):
        total_input_bytes = 0
        for step in range(self.config.train_steps):
            if step % self.config.eval_bpb_every == 0:
                bpb = self.eval_bpb()
                print(f"step {step}: {total_input_bytes / 1e9:.3f} GB: bpb {bpb:.4f}")

            if step % self.config.eval_core_every == 0:
                for label, acc in self.eval_core().items():
                    print(f"step {step}: {label}: acc {acc:.4f}")

            self.copy_done.synchronize()
            _, n_input_bytes, _ = self.train_loader.next(
                self.input, self.target, self.doc_ids
            )
            total_input_bytes += n_input_bytes

            input_gpu = self.input.to(self.model_config.device, non_blocking=True)
            target_gpu = self.target.to(self.model_config.device, non_blocking=True)
            doc_ids_gpu = self.doc_ids.to(self.model_config.device, non_blocking=True)
            self.copy_done.record()

            window_mask, full_mask = self.make_masks(doc_ids_gpu)

            logits = self.compiled_model(input_gpu, window_mask, full_mask)
            loss = F.cross_entropy(
                logits.view(-1, self.model_config.vocab_size),
                target_gpu,
                ignore_index=self.model_config.vocab_size,
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

    def make_masks(self, doc_ids: torch.Tensor) -> tuple[BlockMask, BlockMask]:
        def causal(b, h, q, kv):
            return q >= kv

        def same_doc(b, h, q, kv):
            return doc_ids[b, q] == doc_ids[b, kv]

        def kv_not_pad(b, h, q, kv):
            return doc_ids[b, kv] >= 0

        def windowed(b, h, q, kv):
            return q - kv < self.model_config.window_size

        full = self.compiled_create_block_mask(
            mask_mod=and_masks(causal, same_doc, kv_not_pad),
            B=self.model_config.n_batch,
            H=None,
            Q_LEN=self.model_config.max_context_len,
            KV_LEN=self.model_config.max_context_len,
            device=doc_ids.device,
        )
        window = self.compiled_create_block_mask(
            mask_mod=and_masks(causal, same_doc, kv_not_pad, windowed),
            B=self.model_config.n_batch,
            H=None,
            Q_LEN=self.model_config.max_context_len,
            KV_LEN=self.model_config.max_context_len,
            device=doc_ids.device,
        )
        return window, full


@dataclasses.dataclass(frozen=True)
class GPTConfig:
    dtype: torch.dtype
    device: typing.Literal["cpu", "cuda", "mps"]

    n_batch: int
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

        channel_range = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (config.rope_base ** (channel_range / config.head_dim))
        pos = torch.arange(config.max_context_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cos(freqs).view(1, config.max_context_len, 1, config.head_dim // 2)
        sin = torch.sin(freqs).view(1, config.max_context_len, 1, config.head_dim // 2)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # gotten from nanochat
        torch.nn.init.normal_(self.tok_embs.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        s = 3**0.5 * self.config.emb_dim**-0.5
        for attn, ffn in zip(self.attns, self.ffns):
            torch.nn.init.uniform_(attn.wqkv.weight, -s, s)
            torch.nn.init.zeros_(attn.wo.weight)
            torch.nn.init.zeros_(attn.sinks)

            torch.nn.init.uniform_(ffn.up_proj.weight, -s * 0.4, s * 0.4)
            torch.nn.init.zeros_(ffn.down_proj.weight)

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
