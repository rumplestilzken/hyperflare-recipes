# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from os import environ
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
)
from .config import DFLY2_REPOSITORY, DFLY2_REVISION, replicated_attention_bytes


def _resolve_dfly2_checkpoint(snapshot, plan):
    local = Path(snapshot) / "dfly2"
    if (local / "config.json").is_file():
        return str(local)
    from huggingface_hub import snapshot_download

    return str(snapshot_download(
        DFLY2_REPOSITORY,
        revision=DFLY2_REVISION,
        cache_dir=plan.hub_cache,
        allow_patterns=("config.json", "model.safetensors*", "*.index.json"),
    ))


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    vocabulary_parallel_world_sizes: tuple[int, ...] = (4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (4,)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.vocabulary_parallel_sampling:
            sizes = tuple(size for size in sizes if size in self.vocabulary_parallel_world_sizes)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.recipe is not None:
                sampling = context.recipe.sampling_defaults
                if (
                    sampling.top_p != 1 or sampling.top_k > 0 or sampling.min_p != 0
                    or {"top_p", "top_k", "min_p"} & sampling.ranges.keys()
                ):
                    raise UsageError(
                        "--vocabulary-parallel-sampling requires a sampling policy without"
                        " top-k, top-p, or min-p filtering"
                    )
            if context.world_size is not None and context.world_size not in self.vocabulary_parallel_world_sizes:
                allowed = " or ".join(map(str, self.vocabulary_parallel_world_sizes))
                raise UsageError(
                    f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                )
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    draft_checkpoint = (
        _resolve_dfly2_checkpoint(snapshot, plan)
        if plan.speculation is not None and plan.speculation.method == "dfly2"
        else None
    )
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        # FLARE_KV_PAGES caps the runtime KV pool below what the plan would fill.
        # The plan sizes pages to consume every spare byte, which leaves the
        # forward-compiler admission (compile_pool: needs device context + worker
        # allowance over headroom) with ~2 GiB too little; capping the pool buys
        # that back. Unset keeps the plan's page count.
        kv_pages=int(environ["FLARE_KV_PAGES"]) if environ.get("FLARE_KV_PAGES") else None,
        draft_checkpoint=draft_checkpoint,
        sm103=getattr(plan, "sm103", None),
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Let an unregistered checkpoint directory declare its own serving window.

    The 10M pack is the abliterated snapshot with only `config.json` changed
    (YaRN factor 160 over the 65,536 original window). Everything else is
    byte-identical, so the replacement keeps the base costs and takes its
    context from the pack's own metadata instead of the recipe default.
    """
    try:
        config = json.loads((Path(metadata) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = config
    limit = text.get("max_position_embeddings")
    if type(limit) is not int or limit <= 0:
        return None
    return replace(replacement, context=limit)


RECIPE = Recipe(
    name="deepseek41",
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(MappingProxyType({
            world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (3, 4, 6)
        }), draft_bytes=7_932_874_632),
        "dfly2": SpeculativeMethod(MappingProxyType({
            world: RankCosts(2_847_232, 113_920, 8 << 30) for world in (3, 4, 6)
        }), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False),
    }),
    # Recommended sampling, including top-p 1.0: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Estimate half of backbone scale bytes saved; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 298_063_988_040},
        ),
        # Weight-level abliteration of the checkpoint above: identical shard names,
        # sizes, tensor geometry, dtypes, and index metadata (`total_size` matches),
        # with the refusal direction removed from `attn.wo_b` and
        # `ffn.shared_experts.w2` values and their block scales requantized.
        # Declaration keeps resolution offline. The served name matches the base
        # checkpoint's, so a client configured for the base model does not change
        # when the lane serves abliterated weights.
        Checkpoint(
            alias="deepseek-v4.1-flash-abliterated",
            repository="rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated",
            revision="3e7ce9e71142ee821de23c87e72f97f34c374bd8",
            architecture="DeepseekV41ForCausalLM",
            served_model_name="DeepSeek-V4.1-Flash",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            scale_compressed_device_bytes={"csf": 298_063_988_040},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        # 8192 halves the number of chunk boundaries a long prompt pays for. It
        # also raises the prepared headroom by 512 MiB per rank
        # (128 KiB per chunk token past 4096), which the fit charges.
        prefill_chunk=8192,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            # Authoritative plan value (overrides bootstrap._default_parameters).
            # FLARE_GRAPH_BUDGET caps the speculative graph-shape budget; each shape's
            # operand arena stays resident through forward compilation, and at 64 the
            # compiler cannot get its 4 GiB over the 8 GiB host-memory floor next to
            # 79 GiB of weights/node ("no capacity for a forward compiler"). Unset = 64.
            graph_budget=int(environ.get("FLARE_GRAPH_BUDGET") or 64),
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType({world: RankCosts(3_043_840, 113_920, 8 << 30) for world in (3, 4, 6)}),
    plain_ranks=MappingProxyType({world: RankCosts(2_841_088, 113_920, 8 << 30) for world in (3, 4, 6)}),
)
