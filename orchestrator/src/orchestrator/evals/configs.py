"""Eval configuration matrix: model/backend combinations to test.

``build_eval_orch_config`` (evals/runner.py, task 2820) already auto-merges
``claude_endpoint_price_table()`` into the resolved ``config.prices``
whenever a candidate's ``env_overrides`` carries a proxied
``ANTHROPIC_BASE_URL`` — the same signal ``claude_endpoint_candidates()``'s
bundles below set. Manually seeding ``config.prices`` (merged, not replaced)
is no longer required for those runs to resolve ``cost_source ==
'price_table'`` instead of falling back to ``'unpriced_proxy'``; it remains
a valid escape hatch (e.g. to override a rate ahead of the auto-seed, which
always loses to an existing ``config.prices`` entry).
"""

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from shared.vllm_bridge_route import bridge_off_env

from orchestrator.agents.token_pricing import price_fields
from orchestrator.config import default_price_table
from orchestrator.implementer_brief_variant import ImplementerBriefVariant
from orchestrator.shadow_types import CostBasis

from .metrics import CANDIDATE_ROLES, EndpointKind, RoleUnderTest

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """One model/backend configuration for evaluation."""

    name: str
    backend: str          # 'claude' | 'codex' | 'gemini' | 'pi' | 'zcode' | 'mimo'
    model: str            # model name for that backend
    effort: str | None    # backend-specific effort/reasoning level
    # Which ROLE this candidate puts under test (eval-revival θ / C4 OFAT
    # methodology: each candidate varies exactly one role). Default
    # IMPLEMENTER leaves every existing EVAL_CONFIGS entry byte-unchanged
    # — the model/backend/effort above drive the IMPLEMENTER. ARCHITECT
    # (ARCHITECT_EVAL_CONFIGS) reroutes them to drive the live architect in
    # ``run_architect_eval`` instead, freezing downstream roles.
    role: RoleUnderTest = RoleUnderTest.IMPLEMENTER
    max_budget_usd: float = 20.0
    env_overrides: dict[str, str] = field(default_factory=dict)
    endpoint_kind: EndpointKind = EndpointKind.NATIVE_ANTHROPIC
    # The implementer brief variant this candidate runs under; becomes the
    # cell's OrchestratorConfig.implementer_brief_variant (task 5385).
    harness_variant: ImplementerBriefVariant = ImplementerBriefVariant.WHOLE_PLAN
    # vLLM-only pod fields (None / 0 for non-vllm or workstation configs)
    image: str | None = None              # Docker image tag
    gpu_type: str | None = None           # RunPod GPU type id
    gpu_count: int = 1
    container_disk_gb: int = 50           # ~50 for baked images, 2.5× model size for :latest

    def __post_init__(self) -> None:
        if self.role not in CANDIDATE_ROLES:
            raise ValueError(
                f'EvalConfig {self.name!r}: role {self.role.value!r} is not a candidate '
                f'role; expected one of {sorted(r.value for r in CANDIDATE_ROLES)}',
            )


class UnknownHarnessVariant(ValueError):
    """A ``<name>@<variant>`` lookup named a variant outside ImplementerBriefVariant."""


def _vllm_config(
    name: str,
    hf_model: str,
    *,
    image: str | None = None,
    gpu_type: str | None = None,
    gpu_count: int = 1,
    container_disk_gb: int = 50,
    quantization: str | None = None,
    tool_call_parser: str = 'hermes',
    effort: str = 'high',
    max_model_len: int | None = None,
    gpu_memory_util: float | None = None,
    enforce_eager: bool = False,
    override_generation_config: str | None = None,
    pp_size: int | None = None,
    extra_env: dict[str, str] | None = None,
) -> EvalConfig:
    """Build an EvalConfig that routes through a vLLM-compatible endpoint."""
    env = {
        'ANTHROPIC_API_KEY': 'dummy',
        'ANTHROPIC_DEFAULT_SONNET_MODEL': hf_model,
        'MODEL_NAME': hf_model,
        'TOOL_CALL_PARSER': tool_call_parser,
    }
    if quantization:
        env['QUANTIZATION'] = quantization
    if gpu_count > 1:
        env['TP_SIZE'] = str(gpu_count)
    if max_model_len is not None:
        env['MAX_MODEL_LEN'] = str(max_model_len)
    if gpu_memory_util is not None:
        env['GPU_MEMORY_UTIL'] = str(gpu_memory_util)
    if enforce_eager:
        # Disables CUDA-graph capture (--enforce-eager) — workaround for the
        # qwen3-coder-next-fp8 startup hang (vLLM #35504). Requires the
        # entrypoint-vllm.sh hook in runpod-toolkit to take runtime effect.
        env['ENFORCE_EAGER'] = '1'
    if override_generation_config:
        # Fixes models with bogus eos_token_id in config.json — e.g.
        # lukealonso REAP NVFP4 has eos_token_id=2 from ModelOpt but
        # the real EOS is 200020. Without this, the model never stops.
        env['OVERRIDE_GENERATION_CONFIG'] = override_generation_config
    if pp_size and pp_size > 1:
        env['PP_SIZE'] = str(pp_size)
    if extra_env:
        env.update(extra_env)
    return EvalConfig(
        name=name, backend='claude', model='sonnet', effort=effort,
        env_overrides=env, endpoint_kind=EndpointKind.SELF_HOSTED_VLLM,
        image=image, gpu_type=gpu_type, gpu_count=gpu_count,
        container_disk_gb=container_disk_gb,
    )


RTX_PRO_6000 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
H200 = "NVIDIA H200"
B200 = "NVIDIA B200"


VLLM_EVAL_CONFIGS = [
    # ===== Existing-image configs: OLD baked images on bigger pods =====
    # container_disk_gb on RunPod includes the image, so size = image_size + ~50 GB headroom
    # Qwen3-Coder-Next OLD: 149 GB bf16 baked, vllm 0.18.1, hermes hardcoded — needs 2x H200
    _vllm_config('qwen3-coder-next-fp8',
        hf_model='Qwen/Qwen3-Coder-Next',
        image='leosiriusdawn/runpod-vllm:qwen3-coder-next',
        gpu_type=H200, gpu_count=2, container_disk_gb=250),
    # REAP-139B OLD baked: 131 GB FP8 baked — fits 1x H200
    _vllm_config('reap-139b-nvfp4',
        hf_model='cerebras/MiniMax-M2.5-REAP-139B-A10B',
        image='leosiriusdawn/runpod-vllm:reap-139b',
        gpu_type=H200, gpu_count=1, container_disk_gb=220,
        quantization='fp8'),
    # REAP-172B OLD baked: 162 GB FP8 baked — needs 2x H200 (fits in 282 GB)
    _vllm_config('reap-172b-nvfp4',
        hf_model='cerebras/MiniMax-M2.5-REAP-172B-A10B',
        image='leosiriusdawn/runpod-vllm:reap-172b',
        gpu_type=H200, gpu_count=2, container_disk_gb=260,
        quantization='fp8'),
    # MiniMax-M2.5 OLD: no existing baked image, use :latest with HF download
    # 215 GB FP8 — needs 2x H200, container_disk for HF download (2.5× 215 GB)
    _vllm_config('minimax-m25-fp8',
        hf_model='MiniMaxAI/MiniMax-M2.5',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=H200, gpu_count=2, container_disk_gb=600,
        quantization='fp8'),

    # ===== New-image configs: new HF FP8/NVFP4 model variants =====
    # Qwen3-Coder-Next-FP8: ~75 GB on disk, baked into the image via the
    # shard-per-layer Dockerfile (40 × 2 GB COPY layers — see
    # runpod-toolkit/scripts/bake_model_image.py). The baked layout uses
    # the standard HF cache shape under /models/hub/, so MODEL_NAME stays
    # the HF name and the runtime resolves locally via TRANSFORMERS_OFFLINE.
    # Switched 2026-04-07 PM after the :latest + HF download path hit a
    # pre-download Python init hang that --enforce-eager did not fix.
    # Qwen3-Coder series emits \x3ctool_call>\x3cfunction=name>\x3cparameter=name>val\x3c/parameter>
    # \x3c/function>\x3c/tool_call> XML, not hermes JSON — must use qwen3_coder parser.
    # Hardware: 2× RTX PRO 6000 (192 GB aggregate); RunPod's per-DC layer
    # cache makes second-pull TTFT ≪ HF download once warm.
    # ENFORCE_EAGER=1 retained as a belt-and-braces against the
    # CUDA-graph-capture hang (vLLM #35504).
    # Qwen3-Coder-Next hangs on RTX PRO 6000 (SM120) even with ENFORCE_EAGER
    # — both TP=1 and TP=2 hang at NCCL init before weight download.
    # Use 1× H200 (SM90, 141 GB) which has no init hang and matches the
    # DGX Spark VRAM class. 75 GB FP8 weights fit comfortably.
    _vllm_config('qwen3-coder-next-fp8-new',
        hf_model='Qwen/Qwen3-Coder-Next-FP8',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=H200, gpu_count=1, container_disk_gb=200,
        tool_call_parser='qwen3_coder',
        enforce_eager=True),
    # REAP-139B NVFP4: ~79 GB on disk, baked into the image. Fits 1× RTX
    # PRO 6000 (96 GB VRAM). KV cache budget after weights + CUDA graphs
    # is tight; GMU 0.97 → ~10 GB KV pool, cap context at 80k for
    # 40k+ tool-turn slack on the 39k-token eval prompt.
    # MiniMax M2.5 emits <minimax:tool_call> XML — must use minimax_m2 parser.
    # REAP NVFP4 models have bogus eos_token_id=2 in config.json injected
    # by NVIDIA ModelOpt v0.39.0. The real EOS is 200020 (generation_config).
    # Without the override, vLLM reads eos=2, the model never generates it,
    # and generation runs to max_model_len producing pad tokens.
    # NOTE: lukealonso NVFP4 confirmed broken 2026-04-09 — outputs pure \x00
    # pad tokens for any input. Root cause: likely SM120 NVFP4 MoE kernel bug
    # (vLLM #35566) AND/OR missing explicit quantization flag. Added
    # quantization='modelopt_fp4' as a potential fix. If still broken, this
    # config is dead — use reap-139b-awq-new instead.
    _vllm_config('reap-139b-nvfp4-new',
        hf_model='lukealonso/MiniMax-M2.5-REAP-139B-A10B-NVFP4',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=RTX_PRO_6000, gpu_count=1, container_disk_gb=180,
        max_model_len=80000, gpu_memory_util=0.97,
        quantization='modelopt_fp4',
        tool_call_parser='minimax_m2',
        override_generation_config='{"eos_token_id": 200020}'),
    # REAP-139B AWQ 4-bit: ~23 GB on disk, ~35-40 GB VRAM. Comfortably fits
    # 1× RTX PRO 6000 (96 GB) with 50+ GB KV cache headroom. AWQ W4A16
    # kernels work on SM120 without the NVFP4 CUDA crash bug (vLLM #35566).
    # Primary alternative for GB10/DGX Spark target after lukealonso NVFP4
    # was confirmed broken. Quality unknown — sparse docs, no published evals.
    # AWQ 4-bit: ~78 GB VRAM after load. Doesn't fit 80k context on 96 GB
    # RTX PRO 6000 even at max_num_seqs=5. Use 1× H200 (141 GB) to match
    # the DGX Spark deployment target (128 GB). Gives full 80k context with
    # concurrency=5 and room to spare — faithful to production scenario.
    _vllm_config('reap-139b-awq-new',
        hf_model='cyankiwi/MiniMax-M2.5-REAP-139B-A10B-AWQ-4bit',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=H200, gpu_count=1, container_disk_gb=100,
        max_model_len=80000, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2'),
    # REAP-139B AWQ on 2× RTX PRO 6000 via pipeline parallelism (PP=2).
    # SM120 TP=2 hangs at NCCL all-reduce init (observed with both AWQ and
    # qwen3). PP splits by layers instead — each GPU gets ~39 GB of AWQ
    # weights, fitting in 96 GB with room for KV cache. TP stays at 1.
    _vllm_config('reap-139b-awq-pp2-rtxpro',
        hf_model='cyankiwi/MiniMax-M2.5-REAP-139B-A10B-AWQ-4bit',
        image='leosiriusdawn/runpod-vllm:pp-test',
        gpu_type=RTX_PRO_6000, gpu_count=2, container_disk_gb=100,
        max_model_len=80000, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2',
        pp_size=2),
    # REAP-139B NVFP4 GB10 (saricles): 75 GB on disk, compressed-tensors
    # format via llm-compressor. Different quant than lukealonso — quantizes
    # ALL Linear layers including self_attn. Originally built for DGX Spark
    # (GB10, SM121a). On RTX PRO 6000 (SM120), MUST use --moe-backend marlin
    # to avoid the NVFP4 MoE CUDA crash (vLLM #35566). Env vars from saricles
    # model card: VLLM_TEST_FORCE_FP8_MARLIN=1, VLLM_USE_FLASHINFER_MOE_FP4=0.
    # Same eos_token_id bug as lukealonso — needs override.
    # 2× RTX PRO 6000 for generous VRAM headroom (192 GB for 75 GB weights).
    # STATUS (2026-04-09): BLOCKED — marlin MoE backend on SM120 causes infinite
    # GPU kernel hang (100% SM, 0% mem, no progress for 13+ min). The workaround
    # for vLLM #35566 doesn't crash but also doesn't complete. Weight download
    # never starts because workers are stuck in initialization. Needs either:
    # (a) vLLM fix for NVFP4 MoE on SM120, or (b) a DGX Spark (SM121a) pod.
    _vllm_config('reap-139b-nvfp4-gb10-new',
        hf_model='saricles/MiniMax-M2.5-REAP-139B-A10B-NVFP4-GB10',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=RTX_PRO_6000, gpu_count=2, container_disk_gb=200,
        max_model_len=80000, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2',
        override_generation_config='{"eos_token_id": 200020}',
        extra_env={
            'MOE_BACKEND': 'marlin',
            'VLLM_TEST_FORCE_FP8_MARLIN': '1',
            'VLLM_USE_FLASHINFER_MOE_FP4': '0',
        }),
    # REAP-139B FP8 (cerebras source): 131 GB on disk, mixed BF16+F8_E4M3.
    # Expert weights already stored as FP8 in the checkpoint. Too large for
    # single 96 GB GPU — use 2× RTX PRO 6000 (192 GB aggregate, TP=2).
    # This is the canonical source model; if it works well on 2× GPU, it
    # validates REAP-139B quality independent of any quantization issues.
    _vllm_config('reap-139b-fp8-new',
        hf_model='cerebras/MiniMax-M2.5-REAP-139B-A10B',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=RTX_PRO_6000, gpu_count=2, container_disk_gb=350,
        max_model_len=80000, gpu_memory_util=0.95,
        quantization='fp8',
        tool_call_parser='minimax_m2'),
    # REAP-172B NVFP4 GB10 (saricles compressed-tensors): ~93 GB on disk.
    # NVFP4 MoE kernels are broken on SM120 (RTX PRO 6000 Blackwell) —
    # both native and marlin backends hang. Use 1× H200 (SM90, 141 GB)
    # where NVFP4 MoE works. Faithful to DGX Spark (128 GB) deployment.
    # Same eos_token_id bug as reap-139b — needs override.
    _vllm_config('reap-172b-nvfp4-gb10-new',
        hf_model='saricles/MiniMax-M2.5-REAP-172B-A10B-NVFP4-GB10',
        image='leosiriusdawn/runpod-vllm:latest',
        gpu_type=H200, gpu_count=1, container_disk_gb=250,
        max_model_len=80000, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2',
        override_generation_config='{"eos_token_id": 200020}'),
    # MiniMax-M2.5 NVFP4 (nvidia): ~131 GB on disk, baked. 1× H200.
    # KV cache budget after weights + CUDA graphs is tight on a single H200:
    # at default GMU 0.95 + max_model_len 131072, vLLM 0.19 needs 15.5 GB
    # KV pool but only ~6 GB free → crashes at startup with
    #   ValueError: To serve at least one request with the model's max seq
    #   len (131072), 15.5 GiB KV cache is needed, which is larger than the
    #   available KV cache memory (5.98 GiB).
    # Fix: same recipe as reap-139b-nvfp4-new (similar size + same hardware
    # tier) — bump GMU to 0.97 and cap context at 80k. The eval prompt is
    # ~39k tokens so 80k leaves ~40k of slack for tool turns.
    # KV cache was tight at max_model_len=80000 with max_num_seqs=16.
    # Baked image has old entrypoint (default 16), so override explicitly.
    # (:latest configs get the new default of 5 automatically.)
    _vllm_config('minimax-m25-nvfp4-new',
        hf_model='nvidia/MiniMax-M2.5-NVFP4',
        image='leosiriusdawn/runpod-vllm:minimax-m25-nvfp4-baked',
        gpu_type=H200, gpu_count=1, container_disk_gb=240,
        max_model_len=80000, gpu_memory_util=0.97,
        tool_call_parser='minimax_m2',
        extra_env={'MAX_NUM_SEQS': '5'}),
    # MiniMax-M2.5 FP8 (full): ~215 GB on disk, baked. Needs >192 GB VRAM.
    # Prefers 2× H200 (282 GB); falls back to 4× RTX PRO 6000 (384 GB)
    # when H200 fleet is sold out. Also trying B200 (192 GB single GPU)
    # as a middle option.
    _vllm_config('minimax-m25-fp8-new',
        hf_model='MiniMaxAI/MiniMax-M2.5',
        image='leosiriusdawn/runpod-vllm:minimax-m25-fp8-baked',
        gpu_type=RTX_PRO_6000, gpu_count=4, container_disk_gb=320,
        quantization='fp8',
        tool_call_parser='minimax_m2',
        extra_env={'MAX_NUM_SEQS': '5'}),

    # ===== 3090 tier (workstation) — not RunPod, image/gpu_type left None =====
    # leo-workstation RTX 3090 (24 GB). AWQ 4-bit quantization (compressed-
    # tensors) fits in 24 GB. vLLM auto-detects the quantization format.
    # Eval invoked via ``orchestrator eval --vllm-url http://leo-workstation:8000``.
    _vllm_config('qwen3-coder-30b-q4',
        'stelterlab/Qwen3-Coder-30B-A3B-Instruct-AWQ',
        tool_call_parser='qwen3_coder'),
    _vllm_config('devstral-small-2505-q6', 'mistralai/Devstral-Small-2505',
        tool_call_parser='mistral'),
    # Dropped 2026-04-06 (Task 453): qwen25-coder-32b-q4 removed because its
    # max_position_embeddings cannot accommodate the Claude Code system prompt.
]

EVAL_CONFIGS = [
    # Cloud baselines
    EvalConfig('claude-opus-high', 'claude', 'opus', 'high'),
    EvalConfig('claude-opus-max', 'claude', 'opus', 'max'),
    EvalConfig('claude-sonnet-max', 'claude', 'sonnet', 'max'),
    # Self-hosted vLLM backends (Task 453: spread into single canonical list)
    *VLLM_EVAL_CONFIGS,
]


# ===== Final-run configs: DGX Spark scenario (128 GB unified, SM121a) =====
# Tuned for ideal circumstances: full context, generous timeouts, H200 as
# proxy for DGX Spark.  Only configs that have demonstrated task completions
# or are architecturally sound on SM90/SM121a.  Run with:
#   --task-timeout-min 180 --orch-timeout-min 150
FINAL_RUN_CONFIGS = [
    # ===== GPU compatibility (SM120 = RTX PRO 6000 Blackwell) =====
    # ✅ SM120 works: FP8 quant + any TP (confirmed TP=2, TP=4)
    # ❌ SM120 broken: NVFP4 MoE kernels (vLLM #35566), AWQ TP=2 NCCL hang
    # ✅ SM90 (H200) works: everything — FP8, NVFP4, AWQ
    # ✅ SM102 (B200) works: assumed same as SM90 (Blackwell data-center)
    #
    # Launch with: --task-timeout-min 180 --orch-timeout-min 150 --all-tasks
    # Baked images: leosiriusdawn/runpod-vllm:final-<model-slug>

    # --- REAP-139B AWQ 4-bit (~78 GB VRAM) ---
    # ❌ RTX PRO: AWQ TP=2 hangs at NCCL init; TP=1 can't fit 131k context
    # ✅ H200 (141 GB): 56 GB KV = full 131k context
    _vllm_config('final-reap-139b-awq',
        hf_model='cyankiwi/MiniMax-M2.5-REAP-139B-A10B-AWQ-4bit',
        image='leosiriusdawn/runpod-vllm:final-reap-139b-awq',
        gpu_type=H200, gpu_count=1, container_disk_gb=100,
        max_model_len=131072, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2'),

    # --- REAP-139B FP8 (~131 GB VRAM) ---
    # ✅ RTX PRO: 2× RTX PRO (192 GB), TP=2, FP8 works on SM120
    # Canonical source model — validates REAP-139B quality without quant issues.
    _vllm_config('final-reap-139b-fp8',
        hf_model='cerebras/MiniMax-M2.5-REAP-139B-A10B',
        image='leosiriusdawn/runpod-vllm:final-reap-139b-fp8',
        gpu_type=RTX_PRO_6000, gpu_count=2, container_disk_gb=350,
        max_model_len=131072, gpu_memory_util=0.95,
        quantization='fp8',
        tool_call_parser='minimax_m2'),

    # --- REAP-172B NVFP4 GB10 (~93 GB VRAM) ---
    # ❌ RTX PRO: NVFP4 MoE broken on SM120
    # ✅ B200 (180 GB): 80+ GB KV = full 131k context
    # Falls back to 2× H200 (282 GB) if B200 unavailable.
    _vllm_config('final-reap-172b-nvfp4-gb10',
        hf_model='saricles/MiniMax-M2.5-REAP-172B-A10B-NVFP4-GB10',
        image='leosiriusdawn/runpod-vllm:final-reap-172b-nvfp4-gb10',
        gpu_type=B200, gpu_count=1, container_disk_gb=250,
        max_model_len=131072, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2',
        override_generation_config='{"eos_token_id": 200020}'),

    # --- MiniMax-M2.5 FP8 (~215 GB VRAM) ---
    # ✅ RTX PRO: 4× RTX PRO (384 GB), TP=4 — best self-hosted in trials
    # Solved reify_task_12 (1531 lines). High availability GPU.
    _vllm_config('final-minimax-m25-fp8',
        hf_model='MiniMaxAI/MiniMax-M2.5',
        image='leosiriusdawn/runpod-vllm:final-minimax-m25-fp8',
        gpu_type=RTX_PRO_6000, gpu_count=4, container_disk_gb=600,
        max_model_len=131072,
        quantization='fp8',
        tool_call_parser='minimax_m2',
        extra_env={'MAX_NUM_SEQS': '5'}),

    # --- MiniMax-M2.5 NVFP4 (~131 GB VRAM) ---
    # ❌ RTX PRO: NVFP4 MoE broken on SM120
    # ✅ B200 (180 GB): 40+ GB KV = full 131k context
    _vllm_config('final-minimax-m25-nvfp4',
        hf_model='nvidia/MiniMax-M2.5-NVFP4',
        image='leosiriusdawn/runpod-vllm:final-minimax-m25-nvfp4',
        gpu_type=B200, gpu_count=1, container_disk_gb=240,
        max_model_len=131072, gpu_memory_util=0.95,
        tool_call_parser='minimax_m2',
        extra_env={'MAX_NUM_SEQS': '5'}),

    # --- MiniMax-M2.7 FP8 (~220 GB VRAM, ships as FP8) ---
    # ✅ RTX PRO: 4× RTX PRO (384 GB), TP=4 — same GPU config as M2.5 FP8
    # 229B/10B MoE, 196K max context, released 2026-04-11.
    # Investigation (2026-04-14): the "CUDA graph hang" was misdiagnosed —
    # M2.7 booted fine in 94s on the initial matrix run (07:28 Apr 13).
    # All final-run results were cap starvation, not a model crash.
    # enforce_eager removed; reasoning-parser added per official deploy guide.
    # Baked image rebaked 2026-04-14 with updated entrypoint (REASONING_PARSER
    # + SAFETENSORS_FAST_GPU support).
    _vllm_config('final-minimax-m27-fp8',
        hf_model='MiniMaxAI/MiniMax-M2.7',
        image='leosiriusdawn/runpod-vllm:final-minimax-m27-fp8',
        gpu_type=RTX_PRO_6000, gpu_count=4, container_disk_gb=600,
        max_model_len=131072,
        tool_call_parser='minimax_m2',
        extra_env={
            'MAX_NUM_SEQS': '5',
            'REASONING_PARSER': 'minimax_m2_append_think',
            'SAFETENSORS_FAST_GPU': '1',
        }),

    # --- Qwen3-Coder-Next FP8 (~75 GB VRAM) ---
    # ❌ RTX PRO: TP=2 hangs at NCCL init (model-specific, not just quant)
    # ✅ H200 (141 GB): 56+ GB KV = full 131k context
    _vllm_config('final-qwen3-coder-next-fp8',
        hf_model='Qwen/Qwen3-Coder-Next-FP8',
        image='leosiriusdawn/runpod-vllm:final-qwen3-coder-next-fp8',
        gpu_type=H200, gpu_count=1, container_disk_gb=200,
        max_model_len=131072,
        tool_call_parser='qwen3_coder',
        enforce_eager=True),

    # --- Cloud baselines (re-run with higher timeout) ---
    EvalConfig('final-claude-sonnet-max', 'claude', 'sonnet', 'max'),
    EvalConfig('final-claude-opus-max', 'claude', 'opus', 'max'),
]

ALL_FINAL_CONFIG_NAMES = [c.name for c in FINAL_RUN_CONFIGS]


# ===== Architect-role candidates (eval-revival θ) =====
# role='architect' reroutes each candidate from the implementer path to the
# plan-only architect eval (``run_architect_eval``): the architect runs LIVE
# against a ζ fixture at its pre_task_commit with THIS candidate's
# model/backend/effort, the produced plan is scored (plan_quality), and every
# downstream role is FROZEN (decision 8: noise isolation + token savings). Per
# the OFAT methodology, each candidate varies exactly one role — here, the
# architect. These are the substrate the downstream μ OFAT/matrix driver
# consumes to score the architect role. Cost: ofat_candidates() takes this list
# wholesale and cli.py::_run_matrix_driver crosses it with every implementer
# incumbent (matrix_pairs), so EVERY entry adds one live architect invocation
# per OFAT fixture/trial cell and one end-to-end pair per implementer incumbent
# to every default matrix run, not only when named.
ARCHITECT_EVAL_CONFIGS = [
    EvalConfig('architect-opus-high', 'claude', 'opus', 'high', role=RoleUnderTest.ARCHITECT),
    EvalConfig('architect-opus-max', 'claude', 'opus', 'max', role=RoleUnderTest.ARCHITECT),
    EvalConfig('architect-sonnet-high', 'claude', 'sonnet', 'high', role=RoleUnderTest.ARCHITECT),
    # eval-revival π: the architect-fable candidate (serves
    # fable-architect-eval-admission PRD τ1's hard-subset campaign gate).
    # run_ofat_stage's architect branch (task 2478) already handles any
    # role='architect' candidate — config-only, no runner edit. π's
    # effort-sensitivity screen measured the opus high→max step at +0.0317
    # (plans/eval-architect-effort-verdict-2026-07-27.md), but the v1 screen
    # itself ran fable at effort 'high' against opus at 'max' — a confound
    # biased against fable. eval-revival ρ adds the effort-matched
    # 'architect-fable-max' below so fable-trial-v2 δ's stage-2 screen
    # (plans/eval-framework-revival-prd.md, plans/fable-architect-trial-v2-prd.md
    # §Θ1) can isolate the model delta with effort/role/backend held equal.
    EvalConfig('architect-fable-high', 'claude', 'claude-fable-5', 'high', role=RoleUnderTest.ARCHITECT),
    # eval-revival ρ: effort-matched to architect-opus-max above — only the
    # model axis varies. Config-only: run_ofat_stage's architect branch
    # (evals/runner.py, task 2478) already dispatches any role='architect'
    # candidate, and get_config_by_name already searches this list.
    EvalConfig('architect-fable-max', 'claude', 'claude-fable-5', 'max', role=RoleUnderTest.ARCHITECT),
    # Fable 5.2 arms (task 10488). Separate names from the claude-fable-5 arms
    # above, whose stored results are keyed by name.
    EvalConfig('architect-fable52-high', 'claude', 'claude-fable-5-2', 'high', role=RoleUnderTest.ARCHITECT),
    EvalConfig('architect-fable52-max', 'claude', 'claude-fable-5-2', 'max', role=RoleUnderTest.ARCHITECT),
]


# ===== Named-only native implementer candidates (task 11726) =====
# Native-cloud implementer arms resolved only by name, e.g. from
# shadow_eval.candidates. Kept out of EVAL_CONFIGS so they join no default
# `eval --matrix` run and _cloud_implementer_incumbents never counts the opus
# control, which is production's implementer (opus at xhigh) run as an
# ordinary shadow cell, as an OFAT incumbent. Fable 5.2 stays out of production
# routing; the cell admits it (evals/runner.py::_admitted_claude_role_models).
NATIVE_IMPLEMENTER_CANDIDATE_CONFIGS = [
    EvalConfig('implementer-fable52-high', 'claude', 'claude-fable-5-2', 'high', role=RoleUnderTest.IMPLEMENTER),
    EvalConfig('implementer-fable52-medium', 'claude', 'claude-fable-5-2', 'medium', role=RoleUnderTest.IMPLEMENTER),
    EvalConfig('implementer-opus-xhigh-control', 'claude', 'opus', 'xhigh', role=RoleUnderTest.IMPLEMENTER),
]


def get_config_by_name(name: str) -> EvalConfig | None:
    """Look up an eval config by name (implementer, architect, named native implementer candidates, OR ν/ξ candidates).

    ν's ``claude_endpoint_candidates()``, ξ's ``codex_pi_candidates()``,
    ω's ``zcode_candidates()`` and ``mimo_code_candidates()`` bundles are searched LAST, and built only when no static config matched:
    they are built fresh per call, and building a ν bundle logs a WARNING for
    each missing credential or base URL, which a static lookup must not emit.
    This stays the single by-name resolver for every eval config family
    (avoids a second, per-selector lookup path).

    ``JUDGE_EVAL_CONFIGS`` (ο) is DELIBERATELY absent from the search list —
    unlike ``ARCHITECT_EVAL_CONFIGS``, which is standalone-runnable. Judge
    candidates are an OFAT-only, indirectly-scored axis reachable solely via
    ``ofat_candidates()`` → ``run_ofat_stage``'s judge branch (which pins the
    implementer to ``JUDGE_OFAT_IMPLEMENTER_PIN`` and rides the candidate on
    ``judge_config``). The single-eval CLI loop has no judge dispatch and would
    mis-run a judge candidate as an implementer, so by-name resolution of a
    judge candidate is intentionally unsupported: a lookup returns ``None``
    ("Unknown config") — a graceful, no-silent-misbehavior failure — rather
    than mis-running. See ``JUDGE_EVAL_CONFIGS`` below and design decision 4.

    A name may carry a harness variant, ``<name>@<variant>`` (task 5385): it
    resolves to a copy of the registered ``<name>`` relabelled with the full
    requested name and carrying that ``harness_variant``. Two refusals keep a
    variant from silently not applying: an unknown or empty variant raises
    ``UnknownHarnessVariant`` before any scan, and a non-whole-plan variant on
    a non-implementer candidate raises ``ValueError`` naming its role.
    """
    base_name, separator, raw_variant = name.partition('@')
    if not separator:
        return _find_registered(name)
    try:
        variant = ImplementerBriefVariant(raw_variant)
    except ValueError:
        known = ', '.join(repr(member.value) for member in ImplementerBriefVariant)
        raise UnknownHarnessVariant(
            f'{name!r}: unknown harness variant {raw_variant!r}; known: {known}',
        ) from None
    base = _find_registered(base_name)
    if base is None:
        return None
    if variant is not ImplementerBriefVariant.WHOLE_PLAN and base.role is not RoleUnderTest.IMPLEMENTER:
        raise ValueError(
            f'{name!r}: harness variant {variant.value!r} changes only the '
            f'implementer brief, but {base_name!r} is a {base.role.value!r}-role candidate',
        )
    return replace(base, name=name, harness_variant=variant)


def registered_configs() -> Iterator[EvalConfig]:
    """Every config ``get_config_by_name`` resolves by name, static families first.

    A generator, so a candidate family is built only once the families before
    it are exhausted: a lookup that stops at a static config never builds a ν
    bundle or logs its missing-credential WARNING. Judge candidates are not
    among these; ``get_config_by_name`` explains why.
    """
    yield from EVAL_CONFIGS
    yield from FINAL_RUN_CONFIGS
    yield from ARCHITECT_EVAL_CONFIGS
    yield from NATIVE_IMPLEMENTER_CANDIDATE_CONFIGS
    yield from claude_endpoint_candidates()
    yield from codex_pi_candidates()
    yield from zcode_candidates()
    yield from mimo_code_candidates()


def _find_registered(name: str) -> EvalConfig | None:
    return next((cfg for cfg in registered_configs() if cfg.name == name), None)


# ===== μ OFAT→matrix→confirm driver substrate (eval-revival μ / C4) =====
#
# The methodology driver (evals/runner.py) screens each candidate in ONE role
# with every OTHER role pinned to its incumbent baseline (OFAT), then crosses
# architect×implementer survivors (matrix), then confirms the winner. This
# module owns the PURE candidate/pair curation those stages consume; the
# fan-out orchestration lives beside run_eval/run_architect_eval in runner.py.

# The pinned incumbent baseline per varied role. When an OFAT candidate varies
# its own role, every OTHER role is held at these baselines — the same pins
# ``build_eval_orch_config`` hardcodes (architect='opus', reviewer='opus'), so
# a downstream role never becomes a confound. Implementer is deliberately absent
# because the architect OFAT path (run_architect_eval) FREEZES the implementer
# entirely rather than pinning a live one (decision 8).
INCUMBENTS: dict[str, str] = {
    'architect': 'opus',
    'reviewer': 'opus',
}


# ===== Judge-role candidates (eval-revival ο) =====
# role='judge' reroutes each candidate from the implementer path to
# ``run_ofat_stage``'s judge branch: ``run_eval`` runs with the plan FROZEN and
# the implementer PINNED to ``JUDGE_OFAT_IMPLEMENTER_PIN``, while
# ``build_eval_orch_config`` derives ONLY the ζ completion judge's model/effort
# from THIS candidate (backend/budget stay pinned — an always-Claude read-only
# judge). Per the OFAT methodology each candidate varies exactly ONE role — here,
# the judge — so the composite delta isolates it. Both at effort='medium' (the
# production judge default) so ONLY the model varies; ``judge-sonnet`` reproduces
# today's incumbent judge (sonnet/medium/claude/0.50) exactly. The judge is scored
# INDIRECTLY through μ's end-to-end composite (a too-lenient judge stops iteration
# early → worse diff; a too-strict one burns iterations → higher cost); no new
# judge-verdict metric is added.
JUDGE_EVAL_CONFIGS = [
    EvalConfig('judge-sonnet', 'claude', 'sonnet', 'medium', role=RoleUnderTest.JUDGE),
    EvalConfig('judge-haiku', 'claude', 'haiku', 'medium', role=RoleUnderTest.JUDGE),
]

# The implementer held FIXED while a judge candidate varies the completion judge,
# pinned to the Sonnet cloud incumbent (production implementer default is
# sonnet/max per defaults.yaml) so the composite delta across judge-haiku vs
# judge-sonnet reflects ONLY the judge (true OFAT). Passed as ``run_eval``'s
# ``config`` in ``run_ofat_stage``'s judge branch; the varying judge rides
# ``judge_config`` instead.
JUDGE_OFAT_IMPLEMENTER_PIN = EvalConfig('claude-sonnet-max', 'claude', 'sonnet', 'max')


def _cloud_implementer_incumbents() -> list[EvalConfig]:
    """The native-cloud claude Opus/Sonnet implementer baselines from EVAL_CONFIGS.

    A cloud incumbent is a native claude-backend implementer config on
    opus/sonnet with NO proxy ``env_overrides`` — that last clause is what
    separates a cloud baseline (``claude-opus-high``) from a vLLM-proxied config
    (which also carries ``backend='claude', model='sonnet'`` but drives a proxied
    endpoint via env). Computed FROM ``EVAL_CONFIGS`` so it can never drift from
    the canonical list.
    """
    return [
        c for c in EVAL_CONFIGS
        if c.role is RoleUnderTest.IMPLEMENTER
        and c.backend == 'claude'
        and c.model in ('opus', 'sonnet')
        and not c.env_overrides
    ]


def ofat_candidates() -> list[EvalConfig]:
    """The one-role-each OFAT set: implementer incumbents + architects + judges.

    Each candidate varies exactly ONE role (PRD §μ / C4): the implementer subset
    (native-cloud Opus AND Sonnet claude incumbents — the G2 >=2-config floor,
    driving the implementer via ``run_eval`` with the plan frozen), the
    architect subset (``ARCHITECT_EVAL_CONFIGS``, driving the architect LIVE via
    ``run_architect_eval`` with downstream roles frozen), and the judge subset
    (``JUDGE_EVAL_CONFIGS`` (ο), driving the ζ completion judge via
    ``run_ofat_stage``'s judge branch with the implementer pinned to
    ``JUDGE_OFAT_IMPLEMENTER_PIN``). Pure, no I/O.
    """
    return [*_cloud_implementer_incumbents(), *ARCHITECT_EVAL_CONFIGS, *JUDGE_EVAL_CONFIGS]


def same_family(a: EvalConfig, b: EvalConfig) -> bool:
    """True when two configs share the same model+backend family.

    Used by :func:`matrix_pairs`' report layer to FLAG a same-family
    architect×implementer diagonal (e.g. sonnet-arch × sonnet-impl) — the pair
    that tests whether a plan style couples to its own family's implementer. It
    never EXCLUDES a pair; the matrix runs every combination regardless.
    """
    return a.model == b.model and a.backend == b.backend


def matrix_pairs(
    arch_cfgs: list[EvalConfig], impl_cfgs: list[EvalConfig],
) -> list[tuple[EvalConfig, EvalConfig]]:
    """The FULL architect×implementer cross product as ``(arch, impl)`` tuples.

    Deliberately INCLUDES same-family diagonals (PRD decision 9): excluding them
    would discard exactly the plan-style/implementer coupling signal the matrix
    exists to measure. ``len == len(arch_cfgs) * len(impl_cfgs)``. Pure.
    """
    return [(a, i) for a in arch_cfgs for i in impl_cfgs]


# ===== Claude-format-endpoint candidate bundles (eval-revival ν / C5) =====
#
# Non-incumbent (harness, model) bundles: Claude Code driving a THIRD-PARTY
# model by pointing ANTHROPIC_BASE_URL at that provider's own official
# Anthropic-format-compatible endpoint (ANTHROPIC_AUTH_TOKEN authenticates
# against it), while ``model`` carries the provider's OWN model id verbatim
# (never the 'opus'/'sonnet' aliases — those only resolve against Anthropic's
# own API). Forwarding these two env vars to the role under test is
# production's per-role ``role_env_overrides`` mechanism (task 2460, Contract
# C5); the eval driver already forwards a candidate's flat ``env_overrides``
# to the one role under test (runner.py's run_eval / run_architect_eval), so
# no runner.py change is needed here.

# Official Anthropic-format base URLs (public; safe to commit). DeepSeek
# matches the literal already load-bearing in task 2460's test_workflow_e2e.py
# / this PRD's reuse notes; MiniMax and Moonshot/Kimi are this module's own
# best-effort literal (operator-adjustable, like the GPU/quantization choices
# in VLLM_EVAL_CONFIGS above).
DEEPSEEK_BASE_URL = 'https://api.deepseek.com/anthropic'
MINIMAX_BASE_URL = 'https://api.minimax.io/anthropic'
KIMI_BASE_URL = 'https://api.moonshot.ai/anthropic'

# Z.ai GLM access is a GLM Coding Plan (Leo, 2026-09-11), and a Coding Plan key
# answers ONLY on the Plan's two coding endpoints: GLM_BASE_URL, the Anthropic
# protocol that both the claude-harness bundles and the ZCode arm drive (ZCode's
# own Coding Plan template uses it; plans/zcode-harness-probe-2026-11.md), and
# ZAI_CODING_BASE_URL, the OpenAI protocol asserted at startup by
# orchestrator/src/orchestrator/evals/zai_probe.py::require_zai_coding_endpoint.
# The general /api/paas/v4 errors with a Coding Plan key, so it is deliberately
# not a constant.
GLM_BASE_URL = 'https://api.z.ai/api/anthropic'
ZAI_CODING_BASE_URL = 'https://api.z.ai/api/coding/paas/v4'

# MiMo's Anthropic-protocol base URL is an env var, not a literal: a Token Plan
# (tp-) key answers only on its account region's cluster,
# https://token-plan-{cn|sgp|ams}.xiaomimimo.com/anthropic, unknown until the
# plan is bought, and a pay-as-you-go (sk-) key's
# https://api.xiaomimimo.com/anthropic does not accept it. See
# plans/live-shadow-eval-prd.md decision 12.
MIMO_BASE_URL_ENV = 'MIMO_ANTHROPIC_BASE_URL'

# Per-provider ANTHROPIC_AUTH_TOKEN source env var name. Never a secret
# literal in source — the value itself is read from the operator's
# environment at bundle-build time (see the bundle builder below).
GLM_AUTH_TOKEN_ENV = 'ZAI_API_KEY'
DEEPSEEK_AUTH_TOKEN_ENV = 'DEEPSEEK_API_KEY'
MINIMAX_AUTH_TOKEN_ENV = 'MINIMAX_API_KEY'
KIMI_AUTH_TOKEN_ENV = 'MOONSHOT_API_KEY'
MIMO_AUTH_TOKEN_ENV = 'MIMO_API_KEY'

# Provider model ids, used verbatim as the Claude Code ``model`` value AND
# (see CANDIDATE_ENDPOINT_PRICES below) as the price-table key — the two MUST
# stay in lockstep or resolve_cost_usd falls back to 'unpriced_proxy'.
MINIMAX_MODEL = 'MiniMax-M3.1-Flash'
GLM_MODEL = 'glm-5.3'
GLM_FLASH_MODEL = 'glm-5.3-flash'
DEEPSEEK_MODEL = 'deepseek-flash'
KIMI_MODEL = 'kimi-latest'
MIMO_PRO_MODEL = 'mimo-v2.6-pro'
MIMO_FLASH_MODEL = 'mimo-v2.6-flash'


def _mimo_base_url() -> str:
    return os.environ.get(MIMO_BASE_URL_ENV, '').strip()


def _claude_endpoint_config(
    name: str, model: str, *, base_url: str, auth_token_env: str,
) -> EvalConfig:
    """Build one non-incumbent Claude-format-endpoint candidate bundle.

    Mirrors ``_vllm_config``'s env-dict builder pattern: ``ANTHROPIC_BASE_URL``
    is *base_url*; ``ANTHROPIC_AUTH_TOKEN`` is read from
    *auth_token_env* via ``os.environ.get`` at CALL time (never baked into
    source as a secret), so an operator supplies it via the environment and a
    test can monkeypatch it and observe the value flow through.

    An unset/empty *auth_token_env* is loud, not silent: unlike
    ``_vllm_config``'s constant ``'dummy'`` key (intentional — vLLM ignores
    it), a missing token HERE means the run cannot authenticate against the
    provider at all, so a WARNING is logged at build time rather than only
    surfacing later as an opaque 401/auth error mid-run.

    A blank *base_url* means the endpoint is unknown, so the bundle carries no
    credential: the key is never read, let alone sent to an unknown endpoint.

    Each bundle is a vendor's official Anthropic-format endpoint, so the CLI
    reaches it directly, not through ``shared.vllm_bridge`` (which forces
    stream off and clamps max_tokens; task 9969).
    """
    auth_token = os.environ.get(auth_token_env, '') if base_url else ''
    if not base_url:
        logger.warning(
            "ν candidate %r has no base URL — ANTHROPIC_AUTH_TOKEN is left "
            "blank, so the shadow credential gate "
            "(shadow_eval.py::candidate_has_credentials) skips it as "
            "no_credentials and no key goes to an unknown endpoint.",
            name,
        )
    elif not auth_token:
        logger.warning(
            "ν candidate %r: %s is not set in the environment — "
            "ANTHROPIC_AUTH_TOKEN will be empty and the %s endpoint will "
            "reject the request (401/auth error) once the run reaches it.",
            name, auth_token_env, base_url,
        )
    return EvalConfig(
        name=name, backend='claude', model=model, effort='high',
        env_overrides={
            'ANTHROPIC_BASE_URL': base_url,
            'ANTHROPIC_AUTH_TOKEN': auth_token,
            **bridge_off_env(),
        },
        endpoint_kind=EndpointKind.VENDOR_CLOUD,
    )


def _glm_endpoint_config() -> EvalConfig:
    return _claude_endpoint_config(
        'glm-5.3-endpoint', GLM_MODEL,
        base_url=GLM_BASE_URL, auth_token_env=GLM_AUTH_TOKEN_ENV,
    )


def _mimo_endpoint_config(name: str, model: str) -> EvalConfig:
    return _claude_endpoint_config(
        name, model, base_url=_mimo_base_url(), auth_token_env=MIMO_AUTH_TOKEN_ENV,
    )


def claude_endpoint_candidates() -> list[EvalConfig]:
    """Incumbents (native cloud Opus/Sonnet) + the non-incumbent endpoint bundles.

    Each non-incumbent bundle is a (harness, model) candidate — Claude Code
    driving MiniMax M3.1 Flash / GLM-5.3 / GLM-5.3-Flash / DeepSeek V4.1 Flash / Kimi /
    MiMo V2.6 Pro / MiMo V2.6 Flash via their official Anthropic-format
    endpoint (PRD C5). ADDITIVE to
    :func:`ofat_candidates`:
    the non-incumbent bundles are NOT added there, since its implementer
    subset asserts every cloud incumbent carries no proxy ``env_overrides``
    (test_eval_driver_configs.py) — this is a separate, additive selector for
    Phase-4 candidate screening.

    A function, not a module-level list: the non-incumbent bundles are
    (re)built on every call via :func:`_claude_endpoint_config`, so each reads
    its provider's AUTH_TOKEN env var fresh rather than caching a stale/empty
    value from import time.
    """
    return [
        *_cloud_implementer_incumbents(),
        _claude_endpoint_config(
            'minimax-m3.1-flash-endpoint', MINIMAX_MODEL,
            base_url=MINIMAX_BASE_URL, auth_token_env=MINIMAX_AUTH_TOKEN_ENV,
        ),
        _glm_endpoint_config(),
        _claude_endpoint_config(
            'glm-5.3-flash-endpoint', GLM_FLASH_MODEL,
            base_url=GLM_BASE_URL, auth_token_env=GLM_AUTH_TOKEN_ENV,
        ),
        # DEEPSEEK_MODEL is a floating alias (DeepSeek-V4.1-Flash-1017 on
        # 2026-11-28), so the name pins the version and the cell's
        # served_model detects a move (PRD decision 12).
        _claude_endpoint_config(
            'deepseek-v4.1-flash-endpoint', DEEPSEEK_MODEL,
            base_url=DEEPSEEK_BASE_URL, auth_token_env=DEEPSEEK_AUTH_TOKEN_ENV,
        ),
        _claude_endpoint_config(
            'kimi-endpoint', KIMI_MODEL,
            base_url=KIMI_BASE_URL, auth_token_env=KIMI_AUTH_TOKEN_ENV,
        ),
        _mimo_endpoint_config('mimo-v2.6-pro-endpoint', MIMO_PRO_MODEL),
        _mimo_endpoint_config('mimo-v2.6-flash-endpoint', MIMO_FLASH_MODEL),
    ]


@dataclass(frozen=True)
class CandidateEndpointPrice:
    """One candidate model's list rates (USD per 1M tokens) and how it is billed.

    A None cache rate means the provider published none; resolve_cost_usd then
    labels a cell carrying those tokens 'price_table_no_cache_rate'.
    """

    input_per_1m: float
    output_per_1m: float
    cost_basis: CostBasis
    cached_input_per_1m: float | None = None
    cache_write_per_1m: float | None = None

    @property
    def imputed(self) -> bool:
        """The dollar figure is modelled, not measured: see CostBasis.imputes_dollars."""
        return self.cost_basis.imputes_dollars

    def rates(self) -> dict[str, float]:
        """The PriceEntry-shaped rates, omitting every unset cache rate."""
        return price_fields(self)


# List rates from the 2026-09-10 live market check (task 5384). Keyed EXACTLY
# by the *_MODEL constants above so collect_metrics (which keys cost on
# config.models.implementer == EvalConfig.model) resolves cost_source ==
# 'price_table' for a ν candidate rather than falling back to 'unpriced_proxy'.
# GLM access is a GLM Coding Plan, so both GLM rows are SUBSCRIPTION: imputed.
CANDIDATE_ENDPOINT_PRICES: dict[str, CandidateEndpointPrice] = {
    # MiniMax's native list rate from the 2026-11-01 frontier check (task
    # 8086), no long-context surcharge.
    MINIMAX_MODEL: CandidateEndpointPrice(0.15, 0.60, CostBasis.METERED),
    # GLM cache rates from https://docs.z.ai/guides/overview/pricing, retrieved
    # 2026-11-15: cached input $0.26 / $0.03 per 1M, cache storage limited-time
    # free. No cache-write price is listed, so writes bill at the input rate.
    GLM_MODEL: CandidateEndpointPrice(
        1.40, 4.40, CostBasis.SUBSCRIPTION, cached_input_per_1m=0.26, cache_write_per_1m=1.40,
    ),
    # LIST price. The 50% promo (0.075/0.25) expired 2026-09-09 24:00 UTC+8;
    # aggregator pages still quote it.
    GLM_FLASH_MODEL: CandidateEndpointPrice(
        0.15, 0.50, CostBasis.SUBSCRIPTION, cached_input_per_1m=0.03, cache_write_per_1m=0.15,
    ),
    # PEAK rates from https://api-docs.deepseek.com/quick_start/pricing/,
    # retrieved 2026-11-28, a conservative choice: peak is 01:00-04:00 and
    # 06:00-10:00 UTC Mon-Fri, off-peak is exactly half, and no time-of-day
    # billing is modelled, so an off-peak cell is over-stated 2x. No
    # cache-write price is listed, so writes bill at the cache-miss input rate.
    DEEPSEEK_MODEL: CandidateEndpointPrice(
        0.30, 1.20, CostBasis.METERED, cached_input_per_1m=0.006, cache_write_per_1m=0.30,
    ),
    KIMI_MODEL: CandidateEndpointPrice(0.60, 2.50, CostBasis.METERED),
    # Imputed list prices from https://mimo.mi.com/docs/en-US/pricing, retrieved
    # 2026-10-31; the Token Plan bills credits (PRD decision 16).
    MIMO_PRO_MODEL: CandidateEndpointPrice(0.435, 0.87, CostBasis.SUBSCRIPTION),
    MIMO_FLASH_MODEL: CandidateEndpointPrice(0.14, 0.28, CostBasis.SUBSCRIPTION),
}


def claude_endpoint_price_table() -> dict[str, dict[str, float]]:
    """``default_price_table()`` merged with the ν candidate-model prices.

    Lets λ's ``resolve_cost_usd`` resolve ``cost_source == 'price_table'`` for
    a proxied ν candidate instead of falling back to ``'unpriced_proxy'``.
    ``build_eval_orch_config`` (evals/runner.py, task 2820) auto-merges this
    table into ``config.prices`` whenever the candidate's ``env_overrides``
    carries a proxied ``ANTHROPIC_BASE_URL``, so operators no longer need to
    seed it manually — an existing ``config.prices`` entry still wins on
    conflict, so a manual seed remains a valid override.

    Rates only, with unset cache rates omitted: this projection feeds
    ``PriceEntry``. The cost-basis tag is carried by
    ``CANDIDATE_ENDPOINT_PRICES`` itself, not by this table.
    """
    return {
        **default_price_table(),
        **{model: p.rates() for model, p in CANDIDATE_ENDPOINT_PRICES.items()},
    }


# ===== Codex + pi candidate bundles (eval-revival ξ) =====
#
# Additive Phase-4 candidates, resolved by name via get_config_by_name —
# mirrors ν's claude_endpoint_candidates() pattern above: NOT injected into
# EVAL_CONFIGS/ofat_candidates (opt-in candidates; injecting them would
# dispatch an evaluate-only backend in every default `--matrix` run and
# perturb the OFAT incumbent floor).
#
#   - codex: a two-arm price/capability ladder (Sol / Terra), effort held at
#     'xhigh' on every arm so only the model varies.
#   - pi + Sonnet: harness-isolating control — same model+effort as the
#     claude-sonnet-max incumbent, only the backend varies, isolating
#     harness effect from model effect.

# Codex model ids from the 2026-11-25 frontier check (task 11726); list prices
# live in config.py::_DEFAULT_PRICES.
#   - Sol is the Rust implementer, evaluate-only (RUST CAUTION, PRD decision
#     14 — Claude leads the only Rust-bearing public benchmarks and open-model
#     Rust evidence is thin, so no architect-role variant and no production
#     wiring).
#   - Terra is the mid-price control.
# A candidate name embeds its model id and is never re-pointed:
# plans/live-shadow-eval-prd.md decision 12.
CODEX_SOL_MODEL = 'gpt-6.2-sol'
CODEX_TERRA_MODEL = 'gpt-6.1-terra'

# Mirrors the claude-sonnet-max incumbent's model literal EXACTLY so the pi
# vs claude delta attributes cleanly to harness effect rather than a model
# swap. Concrete Anthropic model-id resolution for the pi CLI is owned by
# the pi backend / harness-reconnect-pi spike, not this config layer — this
# constant's job is only to declare "same model as incumbent".
PI_CONTROL_MODEL = 'sonnet'


def codex_pi_candidates() -> list[EvalConfig]:
    """The ξ candidate bundles: the two-arm codex slate + the pi Sonnet control.

    ADDITIVE, mirroring claude_endpoint_candidates() above: resolved by name
    via get_config_by_name, never added to EVAL_CONFIGS/ofat_candidates.
    """
    return [
        EvalConfig(
            'codex-gpt6.2-sol', 'codex', CODEX_SOL_MODEL, 'xhigh', role=RoleUnderTest.IMPLEMENTER,
            endpoint_kind=EndpointKind.VENDOR_CLOUD,
        ),
        EvalConfig(
            'codex-gpt6.1-terra', 'codex', CODEX_TERRA_MODEL, 'xhigh', role=RoleUnderTest.IMPLEMENTER,
            endpoint_kind=EndpointKind.VENDOR_CLOUD,
        ),
        # effort 'max' matches the claude-sonnet-max incumbent exactly (and is
        # a valid _pi_thinking level) — model+effort held constant, backend
        # varied, so any quality/cost delta attributes to harness effect.
        EvalConfig(
            'pi-sonnet-control', 'pi', PI_CONTROL_MODEL, 'max', role=RoleUnderTest.IMPLEMENTER,
        ),
    ]


def zcode_candidates() -> list[EvalConfig]:
    """GLM-5.3 on ZCode, its official harness; glm-5.3-endpoint is its mandatory paired control."""
    return [replace(_glm_endpoint_config(), name='glm-5.3-zcode', backend='zcode')]


def mimo_code_candidates() -> list[EvalConfig]:
    """MiMo V2.6 Pro and Flash on MiMo Code, their official harness; each '-endpoint' bundle is its mandatory paired control."""
    return [
        replace(_mimo_endpoint_config(f'{stem}-endpoint', model), name=f'{stem}-mimocode', backend='mimo')
        for stem, model in (('mimo-v2.6-pro', MIMO_PRO_MODEL), ('mimo-v2.6-flash', MIMO_FLASH_MODEL))
    ]
