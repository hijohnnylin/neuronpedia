"""
FastAPI server for NLA (Natural Language Autoencoder) inference.

Loads the verbalizer through interp-engine (vLLM on CUDA, transformers on MPS / CPU, MLX on a
Mac); the legacy in-process sgl.Engine stays available as NLA_VERBALIZER_BACKEND=sglang.

Endpoints:
  GET  /health   — one token through the verbalizer; 200 only when it works
  POST /describe — activation vector(s) -> natural language descriptions + MSE scores
  POST /score   — text + original vector -> MSE/cosine
  POST /compare — two vectors -> description of the difference vector
  POST /explain — text + position -> extract activation then describe it
  POST /extract — text -> per-token activation vectors from source model

Config via env vars:
  SECRET                          — shared auth secret (X-SECRET-KEY header), covers /docs too
  HEALTH_PROBE_TIMEOUT            — seconds the /health generation may take (default: 20)
  NLA_VERBALIZER_MODEL            — HF hub ID or local path (e.g. kitft/nla-qwen2.5-7b-actor-step4200)
  NLA_VERBALIZER_BACKEND          — auto (default: vllm on CUDA, eager elsewhere), vllm, eager, mlx,
                                    or sglang (legacy; install sglang yourself)
  NLA_RECONSTRUCTOR_MODEL         — HF hub ID or local path (optional, enables /score)
  NLA_SOURCE_MODEL                — HF hub ID for the base model (default: Qwen/Qwen2.5-7B-Instruct)

Memory / Performance Config Overrides - update these depending on how much VRAM is available.
We have to load the verbalizer, reconstructor, and source model.
Verbalizer = full model
Reconstructor = fraction of the model, based on extraction layer index
Source = full model, because we are doing completion tokens
For example, here's the calculation for how we get to 0.38 for the default Qwen 7b:
Verbalizer = 15 GB (bfloat16)
Reconstructor at layer 20 = 20/28 * 15 GB ~= 11 GB (bfloat16)
Source at layer 20 = 15GB (bfloat16)
Total = 15 GB + 11 GB + 15 GB = 41 GB (bfloat16)
This leaves ~7 GB for KV cache, activations, and PyTorch overhead.
Our NLA_MEM_FRACTION is 0.38 = 18GB for the verbalizer + KV cache (sglang).
This leaves 30GB for reconstructor + source.
Subtracting reconstructor and source models, we get 30GB - 11GB - 15GB = 4GB for KV Cache and activations.
TODO: automatically calculate this based on VRAM, extraction layer index, model size, and dtype.

NLA_MEM_FRACTION values tested to work:
-------------------------------------------------------------
Model                   DType     Layer   GPU+VRAM    NLA_MEM_FRACTION
Qwen2.5-7B-Instruct   bfloat16     20      A40 48GB       0.38
Gemma-3-12b           bfloat16     32      A100 80GB      0.31

  NLA_MEM_FRACTION              — fraction of the GPU the verbalizer engine may
                                  occupy IN TOTAL: weights, activations, CUDA
                                  graphs and KV pool together, NOT the KV pool
                                  alone. The verbalizer loads first, so this is
                                  effectively "leave (1 - fraction) of the card
                                  for the reconstructor + source models, which
                                  allocate outside it". KV pool is the remainder
                                  after weights and overhead (default: 0.38).
  NLA_VERBALIZER_MAX_MODEL_LEN  — context length the verbalizer engine sizes its
                                  KV pool against. vLLM refuses to boot unless
                                  the pool holds one request at this length, so
                                  a long-context base (Gemma 3 at 131072) demands
                                  GiB of pool for a length the verbalizer never
                                  reaches: its prompt is a fixed template and its
                                  output is capped by NLA_MAX_NEW_TOKENS_LIMIT.
                                  Set it to (template + that limit) with slack.
                                  Default: unset = the model's own maximum.
  NLA_MAX_CONCURRENT            — max concurrent SGLang verbalizer generations
                                  (default: 24). This is now a SERVER-WIDE bound:
                                  the verbalizer fan-outs of /explain and
                                  /describe (across all in-flight requests) all
                                  share one global semaphore sized to this
                                  value, so sglang's KV-pool occupancy stays
                                  capped at MAX_CONCURRENT regardless of how
                                  many requests run in parallel.
  NLA_MAX_CONCURRENT_EXPLAINS   — max concurrent /explain requests (default: 1).
                                  Default of 1 preserves the historical "one
                                  /explain at a time" behavior; raise to allow
                                  parallel /explains. The (N+1)th request gets
                                  HTTP 429 immediately rather than queueing —
                                  same fail-fast contract as before, just with
                                  a higher "N". Verbalizer fan-out across all
                                  parallel /explains is still bounded by
                                  NLA_MAX_CONCURRENT (see above), so raising
                                  this doesn't multiply KV-pool pressure.
  NLA_SOURCE_MAX_CONCURRENT     — max concurrent source-model GPU ops, i.e.
                                  /completion + /extract + /explain prefix
                                  (default: 4). With NLA_MAX_CONCURRENT_EXPLAINS
                                  > 1, raise this to ≥ that value or the
                                  source-extract phase becomes the new
                                  serialization bottleneck across parallel
                                  /explains. Lower if you OOM under load.
  NLA_RECONSTRUCTOR_MAX_CONCURRENT — max concurrent /score reconstructor
                                  forward passes (default: 4). The (N+1)th
                                  request gets HTTP 429 immediately. /score
                                  is otherwise blocking torch on the event
                                  loop; this gate plus an executor-thread
                                  offload (run_in_executor) keeps the loop
                                  responsive under load. The same
                                  reconstructor is also called from
                                  /describe via _ReconstructionBatcher,
                                  which is NOT gated by this semaphore (it
                                  has its own coalescing and is already
                                  bounded by NLA_MAX_CONCURRENT) — bump
                                  this only if you see /score-driven
                                  contention.
  NLA_MAX_DESCRIBE_REQUESTS     — max concurrent in-flight /describe
                                  requests (default: 32). The (N+1)th
                                  request gets HTTP 429 immediately.
                                  Complements NLA_MAX_CONCURRENT (which
                                  bounds verbalizer streams) by capping
                                  the *request* count — without this, a
                                  flash crowd of /describe callers would
                                  pile up unbounded waiters on the
                                  verbalizer semaphore, holding HTTP
                                  connections open until they time out.

Per-request shape limits (bound the SIZE of one request, complementing the
concurrency gates above which bound the COUNT of in-flight requests):
  NLA_MAX_INPUT_CHARS           — max characters in any input `text` field
                                  on /explain, /extract, /tokenize,
                                  /completion (default: 65536, ~16k tokens).
  NLA_MAX_POSITIONS_PER_REQUEST — max positions described in one /explain
                                  (default: 512). Also bounds the implicit
                                  "describe all positions" case on long
                                  inputs.
  NLA_MAX_NEW_TOKENS_LIMIT      — max max_new_tokens accepted on /explain,
                                  /describe, /compare (default: 1024). Each
                                  in-flight verbalizer stream's KV slot
                                  scales with this.
  NLA_MAX_DESCRIBE_BATCH        — max activations per /describe call
                                  (default: 512).
  NLA_MAX_DESCRIPTION_CHARS     — max characters in /score's `description`
                                  argument (default: 8192).
  NLA_RECONSTRUCTION_BATCH_SIZE — how many reconstructor score() calls to
                                  coalesce into one forward pass during
                                  streaming /describe and /explain (default:
                                  4). The batcher fires as soon as this many
                                  streams have produced an explanation —
                                  earlier-finishing streams DO wait briefly
                                  for batch peers, but never for ALL streams
                                  to finish. Partial batches flush
                                  immediately once no more submissions are
                                  pending. Bump for more throughput if your
                                  reconstructor has VRAM headroom; set to 1
                                  to disable batching.
  NLA_TRUNCATE_SOURCE           — if "1"/true (default), drop the source model's
                                  layers past the extraction layer plus its
                                  lm_head and final norm. Saves ~25%+ of source
                                  model VRAM (e.g. ~4 GB for Qwen 7B at layer 20).
                                  /completion is disabled in this mode — use an
                                  external API (e.g. OpenRouter) for completions.
                                  Set to "0" to keep the full model and enable
                                  /completion.
  NLA_FP8_VERBALIZER            — if "1"/true, load the verbalizer with sglang's
                                  runtime FP8 quantization. Quantizes
                                  on-the-fly during load: sglang allocates bf16
                                  weight buffers for each Linear, loads bf16
                                  weights from disk, then converts to fp8 in
                                  process_weights_after_loading. Peak GPU usage
                                  during load is ~bf16 size, NOT fp8 size — so
                                  for a 70B-param model on disk in bf16 you
                                  need ~141 GB free during load. Use TP>1 or
                                  a pre-quantized checkpoint if that doesn't
                                  fit. Auto-falls back to bf16 with a warning
                                  when run on an Ampere or Ada GPU (sglang's
                                  fp8e4nv kernel requires Hopper sm_90+).
                                  Default off.

                                  For pre-quantized checkpoints
                                  (`compressed-tensors`, AWQ, GPTQ, …) leave
                                  this OFF — sglang auto-detects the recipe
                                  from `config.json`'s `quantization_config`
                                  and applies the matching kernel. There is
                                  no longer a separate flag to pin the
                                  quantization mode; if you need that escape
                                  hatch, edit the `quantization=` arg passed
                                  to `sgl.Engine` in `init_models()`. Note
                                  that "torchao" checkpoints are not
                                  loadable by sglang at any version we've
                                  tested; rebuild with
                                  `build_compressed_tensors_*.py`.
  NLA_FP8_SOURCE                — if "1"/true, apply FP8 weight-only
                                  quantization to the source model via torchao
                                  (~50% saving on the kept layers). Requires
                                  the `torchao` package. Default off.
  NLA_FP8_RECONSTRUCTOR         — if "1"/true, apply FP8 weight-only
                                  quantization to the reconstructor backbone
                                  via torchao (~50% saving on the kept layers).
                                  The value_head stays in bf16 to preserve
                                  output-projection numerics. Default off.
                                  Mutually exclusive with NLA_INT4_RECONSTRUCTOR.
  NLA_INT4_RECONSTRUCTOR        — if "1"/true, apply INT4 weight-only
                                  quantization to the reconstructor backbone
                                  via torchao (~75% saving vs bf16, ~50% vs
                                  fp8). Unlike the fp8 path, the int4 pack op
                                  has no CPU kernel, so the backbone transits
                                  the GPU in bf16 before packing — budget for a
                                  load-time peak of the full bf16 backbone on
                                  the target device. The reconstructor
                                  output is a soft scalar score (MSE/cosine),
                                  so 5-15%% accumulated drift on its predicted
                                  activation is acceptable for relative
                                  ranking — but absolute MSE values will shift
                                  vs an fp8/bf16 baseline. Mutually exclusive
                                  with NLA_FP8_RECONSTRUCTOR. Default off.
 NLA_KV_CACHE_DTYPE            — sglang KV-cache dtype, e.g. "fp8_e5m2" or
                                  "fp8_e4m3". Default: unset (= model dtype,
                                  typically bf16). FP8 KV halves KV-pool
                                  bytes-per-token; on memory-tight setups (e.g.
                                  27B verbalizer at batch 32) this frees
                                  ~1.5–3 GB you can spend on more concurrency
                                  or just headroom. Native compute on
                                  Hopper/Blackwell; output-quality cost is
                                  negligible for a generative verbalizer.
  NLA_CUDA_GRAPH_MAX_BS         — max batch size for sglang's CUDA-graph
                                  capture. Default: unset (sglang picks 8 or
                                  32 depending on version). At high
                                  concurrency (NLA_MAX_CONCURRENT > captured
                                  ceiling), decode falls into eager mode and
                                  loses 5–15%; bump this to match
                                  NLA_MAX_CONCURRENT to keep decode on the
                                  fast path. Slightly more VRAM held by
                                  captured graphs; usually <1 GB.
  NLA_TORCH_COMPILE             — if "1"/true, ask sglang to torch.compile
                                  decode kernels. ~10–20% decode speedup at
                                  the cost of a one-time 1–3 minute warmup at
                                  boot (~2 min for 27B, ~45 s for 7B). Set
                                  TORCHINDUCTOR_CACHE_DIR to a persistent
                                  path to amortize across restarts. Free at
                                  runtime; no steady-state VRAM cost.
                                  Default off.

Multi GPU
  NLA_VERBALIZER_DEVICE         — verbalizer placement (default: cuda:0).
                                  Accepts "cuda", "cuda:N". Passed to sglang
                                  as base_gpu_id.
  NLA_RECONSTRUCTOR_DEVICE      — reconstructor placement (default: cuda:1
                                  on multi-GPU boxes, else cuda:0). Accepts
                                  "cuda", "cuda:N", "cpu".
  NLA_SOURCE_DEVICE             — source-model placement (default: cuda:1
                                  on multi-GPU boxes, else cuda:0). Accepts
                                  "cuda", "cuda:N", "cpu".
  NLA_TP_SIZE                   — tensor parallelism (default: 1). Note: the
                                  HF source/reconstructor are NOT
                                  tensor-parallel; only sglang's verbalizer
                                  honors tp_size. Per-model GPU pinning (the
                                  three vars above) is the recommended
                                  multi-GPU strategy on PCIe-only boxes —
                                  no NCCL, free pipeline parallelism, and
                                  failure-isolated.

Metadata overrides — these are normally loaded from nla_meta.yaml in the HF
checkpoint directory and should NOT be set unless you need to override them:
  NLA_OVERRIDE_D_MODEL                   — model hidden size (e.g. 3584 for Qwen7B)
  NLA_OVERRIDE_INJECTION_SCALE           — L2-norm for injection (e.g. 150 for Qwen7B)
  NLA_OVERRIDE_INJECTION_CHAR            — injection marker char (e.g. ㈎)
  NLA_OVERRIDE_INJECTION_TOKEN_ID        — token ID for injection char
  NLA_OVERRIDE_INJECTION_LEFT_NEIGHBOR   — token ID left of injection position
  NLA_OVERRIDE_INJECTION_RIGHT_NEIGHBOR  — token ID right of injection position
  NLA_OVERRIDE_VERBALIZER_PROMPT_TEMPLATE     — verbalizer prompt template
  NLA_OVERRIDE_RECONSTRUCTOR_PROMPT_TEMPLATE  — reconstructor prompt template
  NLA_OVERRIDE_EXTRACTION_LAYER               — which layer to extract activations from
  NLA_OVERRIDE_MSE_SCALE                      — reconstructor mse_scale (default: sqrt(d_model))
"""

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from queue import Queue
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import sentry_sdk
import torch
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from interp_engine import RecommendedSampling, SamplingSettings, check_cuda_driver, hf_generate_kwargs, resolve_sampling
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers
from transformers.generation.streamers import BaseStreamer

# Configure the "nla" logger explicitly with its own handler and disable
# propagation. `logging.basicConfig` is a no-op if any module imported above
# (e.g. `transformers`) has already attached a handler to the root logger,
# which silently drops every `logger.info(...)` we make. Wiring our own
# handler avoids that, and `propagate=False` keeps us independent of
# whatever uvicorn / transformers / sglang do to the root logger later.
logger = logging.getLogger("nla")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)
logger.propagate = False

from chat_template_spans import (  # noqa: E402
    compute_spans,
    encode_with_special,
    has_chat_template,
    terminal_token_ids,
)
from nla_inference import (  # noqa: E402
    NLAClient,
    NLAReconstructor,
    SourceModel,
    make_nla_config,
    resolve_dtype_for_device,
)
from source_adapters import SourceAdapters, parse_adapter_specs  # noqa: E402
from startup_memory import (  # noqa: E402
    compute_serving_limits as _nla_compute_serving_limits,
)
from verbalizer import Verbalizer  # noqa: E402
from vllm_source import VLLMSourceModel, parse_layer_list  # noqa: E402

load_dotenv()

if TYPE_CHECKING:
    from sentry_sdk._types import Event, Hint

# Callers authenticate with a shared secret in `x-secret-key`, and it reaches Sentry by two
# routes. The obvious one is `request.headers`: the SDK redacts Authorization, Cookie and
# X-Api-Key, but its list does not include this header. The other is stack-trace locals -- an
# error inside a route serializes every frame's variables, and the raw ASGI `scope` (headers
# included) is a local in roughly twenty of them, so scrubbing by header name alone still ships
# the secret about twenty times over. The value sweep is what covers that; the key passes above
# are still worth keeping, since they redact the header on transactions, which carry no locals.
SENTRY_SCRUBBED_HEADERS = frozenset({"x-secret-key"})
_SENTRY_HEADER_ATTR_PREFIX = "http.request.header."
_SENTRY_FILTERED = "[Filtered]"


def _redact_sentry_value(node: "Any", secret: str) -> None:
    """Replace every occurrence of `secret` in a nested event payload, in place."""
    if isinstance(node, dict):
        pairs = list(node.items())
    elif isinstance(node, list):
        pairs = list(enumerate(node))
    else:
        return
    for key, value in pairs:
        if isinstance(value, str) and secret in value:
            node[key] = value.replace(secret, _SENTRY_FILTERED)
        else:
            _redact_sentry_value(value, secret)


def scrub_sentry_event(event: "Event", _hint: "Hint") -> "Event":
    """Redact the auth header wherever it reaches an event: headers, span attributes, locals."""
    request: Any = event.get("request")
    headers = request.get("headers") if isinstance(request, dict) else None
    if isinstance(headers, dict):
        for key in headers:
            if key.lower() in SENTRY_SCRUBBED_HEADERS:
                headers[key] = _SENTRY_FILTERED

    # Transactions carry the same headers again as span attributes, so scrubbing only `request`
    # would still ship the secret on the sampled quarter of traffic.
    contexts: Any = event.get("contexts") or {}
    trace: Any = contexts.get("trace") or {}
    spans: Any = event.get("spans") or []
    for data in [trace.get("data"), *(span.get("data") for span in spans)]:
        if not isinstance(data, dict):
            continue
        for key in data:
            if key.lower().removeprefix(_SENTRY_HEADER_ATTR_PREFIX) in SENTRY_SCRUBBED_HEADERS:
                data[key] = _SENTRY_FILTERED

    # Guarded on non-empty: `"".replace` would rewrite every string in the event.
    secret = os.environ.get("SECRET")
    if secret:
        _redact_sentry_value(event, secret)
    return event


# Error reporting. Off entirely without a DSN, so a local run needs no Sentry account. This has
# to precede the `FastAPI(...)` below: the integration wraps route handlers as they are
# registered, so an app built before init reports nothing.
if os.getenv("SENTRY_DSN"):
    sentry_sdk.init(
        dsn=os.getenv("SENTRY_DSN"),
        environment=os.getenv("SENTRY_ENVIRONMENT", "development"),
        release=os.getenv("SENTRY_RELEASE"),
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.25")),
        profile_session_sample_rate=float(os.getenv("SENTRY_PROFILES_SAMPLE_RATE", "0.25")),
        profile_lifecycle="trace",
        before_send=scrub_sentry_event,
        before_send_transaction=scrub_sentry_event,
    )

SECRET = os.environ.get("SECRET")

# ─── NLA config from env ────────────────────────────────────────────────────

VERBALIZER_MODEL = os.environ.get("NLA_VERBALIZER_MODEL", "kitft/nla-qwen2.5-7b-actor-step4200")
# Which library runs the verbalizer: "auto" (vllm on CUDA, eager transformers elsewhere), a
# named engine backend ("vllm", "eager", "mlx"), or "sglang" for the legacy in-process
# sgl.Engine, which you must install yourself.
VERBALIZER_BACKEND = os.environ.get("NLA_VERBALIZER_BACKEND", "auto").strip().lower()
RECONSTRUCTOR_MODEL = os.environ.get("NLA_RECONSTRUCTOR_MODEL", "kitft/nla-qwen2.5-7b-critic-step4200")
SOURCE_MODEL = os.environ.get("NLA_SOURCE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
# LoRA adapters of the source model that a request may name, as `name=repo[@revision],...`. Parsed
# here so a malformed list stops the server before it loads anything. See source_adapters.py.
SOURCE_ADAPTERS = parse_adapter_specs(os.environ.get("NLA_SOURCE_ADAPTERS", ""))
# How many of them may be on the GPU at once; the rest wait in CPU memory.
SOURCE_ADAPTER_GPU_SLOTS = int(os.environ.get("NLA_SOURCE_ADAPTER_GPU_SLOTS", "4"))
if SOURCE_ADAPTER_GPU_SLOTS < 1:
    raise ValueError(f"NLA_SOURCE_ADAPTER_GPU_SLOTS must be >= 1, got {SOURCE_ADAPTER_GPU_SLOTS}")
# Which library runs the source model: "hf" (transformers) or "vllm" (interp-engine's vLLM backend:
# batched requests, fp8 on vLLM's own kernels, adapters through vLLM's multi-LoRA). See vllm_source.py.
SOURCE_BACKEND = os.environ.get("NLA_SOURCE_BACKEND", "hf").strip().lower()
if SOURCE_BACKEND not in ("hf", "vllm"):
    raise ValueError(f"NLA_SOURCE_BACKEND must be 'hf' or 'vllm', got {SOURCE_BACKEND!r}")
# The share of the GPU the vLLM source engine may take, weights and KV pool together, as
# NLA_MEM_FRACTION is for the verbalizer.
SOURCE_MEM_FRACTION = float(os.environ.get("NLA_SOURCE_MEM_FRACTION", "0.25"))
_source_max_model_len_raw = os.environ.get("NLA_SOURCE_MAX_MODEL_LEN")
SOURCE_MAX_MODEL_LEN: int | None = int(_source_max_model_len_raw) if _source_max_model_len_raw else None
# A second NLA whose verbalizer reads the residual stream after every layer in NLA_MULTILAYER_LAYERS
# ("8-35", or "8,12,16") at once, one injection slot per layer, and has no reconstructor. A request
# picks it with `multilayer: true`. It needs the vLLM source, which reads all those layers in one pass.
MULTILAYER_VERBALIZER_MODEL = os.environ.get("NLA_MULTILAYER_VERBALIZER_MODEL", "").strip()
MULTILAYER_LAYERS = parse_layer_list(os.environ.get("NLA_MULTILAYER_LAYERS", ""))
MULTILAYER_MEM_FRACTION = float(os.environ.get("NLA_MULTILAYER_MEM_FRACTION", "0.2"))
if MULTILAYER_VERBALIZER_MODEL:
    if not MULTILAYER_LAYERS:
        raise ValueError("NLA_MULTILAYER_VERBALIZER_MODEL needs NLA_MULTILAYER_LAYERS, e.g. 8-35")
    if SOURCE_BACKEND != "vllm":
        raise ValueError("NLA_MULTILAYER_VERBALIZER_MODEL needs NLA_SOURCE_BACKEND=vllm")

TP_SIZE = int(os.environ.get("NLA_TP_SIZE", "1"))
MEM_FRACTION = float(os.environ.get("NLA_MEM_FRACTION", "0.38"))
MAX_CONCURRENT = int(os.environ.get("NLA_MAX_CONCURRENT", "24"))
# Max parallel /explain requests. Default 1 = the legacy "lock" behavior:
# request N+1 returns HTTP 429 immediately. Set >1 to permit concurrent
# /explains; the global verbalizer semaphore (sized by MAX_CONCURRENT) still
# bounds total in-flight sglang streams, so raising this doesn't blow up KV
# pool occupancy.
MAX_CONCURRENT_EXPLAINS = int(os.environ.get("NLA_MAX_CONCURRENT_EXPLAINS", "1"))
if MAX_CONCURRENT_EXPLAINS < 1:
    raise ValueError(f"NLA_MAX_CONCURRENT_EXPLAINS must be >= 1, got {MAX_CONCURRENT_EXPLAINS}")
SOURCE_MAX_CONCURRENT = int(os.environ.get("NLA_SOURCE_MAX_CONCURRENT", "4"))
# Per-request /score gate. Reconstructor forward passes are blocking torch
# work; we offload them via run_in_executor and cap parallelism to keep
# VRAM bounded and avoid starving the rest of the server. (N+1)th request
# fails fast with 429.
RECONSTRUCTOR_MAX_CONCURRENT = int(os.environ.get("NLA_RECONSTRUCTOR_MAX_CONCURRENT", "4"))
if RECONSTRUCTOR_MAX_CONCURRENT < 1:
    raise ValueError(f"NLA_RECONSTRUCTOR_MAX_CONCURRENT must be >= 1, got {RECONSTRUCTOR_MAX_CONCURRENT}")
# Per-request /describe gate. Bounds the number of concurrent /describe
# *requests* (orthogonal to NLA_MAX_CONCURRENT, which bounds verbalizer
# streams across the whole server). (N+1)th request fails fast with 429.
MAX_DESCRIBE_REQUESTS = int(os.environ.get("NLA_MAX_DESCRIBE_REQUESTS", "32"))
if MAX_DESCRIBE_REQUESTS < 1:
    raise ValueError(f"NLA_MAX_DESCRIBE_REQUESTS must be >= 1, got {MAX_DESCRIBE_REQUESTS}")
# Reconstructor (HF) batch size — coalesces score() calls from streaming
# fan-outs in /describe and /explain into one forward pass. Larger batches
# amortize the per-call overhead (kernel launches, attention setup) but
# spike VRAM by ~B× the per-prompt activation footprint and add latency
# for early-finishing streams that have to wait for batch peers. Default
# 4 is a safe middle ground for a 7B-class reconstructor on a single GPU;
# bump higher if you have headroom and lots of fan-out.
RECONSTRUCTION_BATCH_SIZE = int(os.environ.get("NLA_RECONSTRUCTION_BATCH_SIZE", "8"))

# Deliberately below the config above rather than inside the init block: which models this pod
# serves is only known once these resolve, but init has to happen first so that a bad
# NLA_MAX_CONCURRENT_EXPLAINS still crashes into a Sentry that is listening. This server takes no
# CLI arguments, so its start args are the NLA_-prefixed environment -- scanned by prefix, which
# also picks up the ones parsed further down (NLA_FP8_*, NLA_TORCH_COMPILE) and leaves SECRET and
# HF_TOKEN out by construction. Only the three models are tags; the rest is read after the fact.
if sentry_sdk.is_initialized():
    sentry_sdk.set_tag("verbalizer_model", VERBALIZER_MODEL)
    sentry_sdk.set_tag("source_model", SOURCE_MODEL)
    sentry_sdk.set_tag("reconstructor_model", RECONSTRUCTOR_MODEL or "none")
    sentry_sdk.set_tag("verbalizer_backend", VERBALIZER_BACKEND)
    sentry_sdk.set_context("start_args", {k: v for k, v in os.environ.items() if k.startswith("NLA_")})


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{name}={raw!r} is not a valid boolean")


def _vram_used_gb(device_idx: int = 0) -> float:
    """Query nvidia-smi for current GPU used VRAM in GB.

    Uses nvidia-smi rather than torch.cuda.memory_allocated() because
    sgl.Engine runs the verbalizer in a subprocess — its allocations
    don't show up in this process's torch tracking. Returns 0.0 if
    nvidia-smi is not available (e.g. on CPU/MPS).
    """
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                f"--id={device_idx}",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.split("\n")[0]) / 1024
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return 0.0


def _torch_cuda_alloc_gb(device_idx: int = 0) -> float:
    """PyTorch's accounting of allocated VRAM in this process (GB).

    Complements `_vram_used_gb` (which is total system-side via nvidia-smi).
    The gap between them = sglang subprocess + CUDA context overhead +
    fragmentation. Useful for distinguishing "torch allocated this much"
    from "the GPU has this much used."
    """
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(device_idx) / (1024**3)


TRUNCATE_SOURCE = _parse_bool_env("NLA_TRUNCATE_SOURCE", default=True)
FP8_VERBALIZER = _parse_bool_env("NLA_FP8_VERBALIZER", default=False)
FP8_SOURCE = _parse_bool_env("NLA_FP8_SOURCE", default=False)
FP8_RECONSTRUCTOR = _parse_bool_env("NLA_FP8_RECONSTRUCTOR", default=False)
INT4_RECONSTRUCTOR = _parse_bool_env("NLA_INT4_RECONSTRUCTOR", default=False)


# `quantization=` passed to sgl.Engine. Only "fp8" needs to be set
# explicitly (it triggers sglang's runtime bf16->fp8 conversion path).
# Pre-quantized checkpoints (compressed-tensors / AWQ / GPTQ / ...) are
# auto-detected by sglang from `config.json`'s `quantization_config` when
# this is None — same model the source/reconstructor use through HF
# transformers.
VERBALIZER_QUANTIZATION: str | None = "fp8" if FP8_VERBALIZER else None

KV_CACHE_DTYPE: str | None = os.environ.get("NLA_KV_CACHE_DTYPE") or None
_cuda_graph_max_bs_raw = os.environ.get("NLA_CUDA_GRAPH_MAX_BS")
CUDA_GRAPH_MAX_BS: int | None = int(_cuda_graph_max_bs_raw) if _cuda_graph_max_bs_raw else None
_verbalizer_max_model_len_raw = os.environ.get("NLA_VERBALIZER_MAX_MODEL_LEN")
VERBALIZER_MAX_MODEL_LEN: int | None = int(_verbalizer_max_model_len_raw) if _verbalizer_max_model_len_raw else None
TORCH_COMPILE = _parse_bool_env("NLA_TORCH_COMPILE", default=False)

if FP8_RECONSTRUCTOR and INT4_RECONSTRUCTOR:
    raise ValueError(
        "NLA_FP8_RECONSTRUCTOR and NLA_INT4_RECONSTRUCTOR are mutually "
        "exclusive — pick at most one for the reconstructor backbone."
    )

# ─── Metadata overrides (normally loaded from nla_meta.yaml in checkpoint) ──

OVERRIDE_D_MODEL = os.environ.get("NLA_OVERRIDE_D_MODEL")
OVERRIDE_INJECTION_SCALE = os.environ.get("NLA_OVERRIDE_INJECTION_SCALE")
OVERRIDE_INJECTION_CHAR = os.environ.get("NLA_OVERRIDE_INJECTION_CHAR")
OVERRIDE_INJECTION_TOKEN_ID = os.environ.get("NLA_OVERRIDE_INJECTION_TOKEN_ID")
OVERRIDE_INJECTION_LEFT_NEIGHBOR = os.environ.get("NLA_OVERRIDE_INJECTION_LEFT_NEIGHBOR")
OVERRIDE_INJECTION_RIGHT_NEIGHBOR = os.environ.get("NLA_OVERRIDE_INJECTION_RIGHT_NEIGHBOR")
OVERRIDE_VERBALIZER_PROMPT_TEMPLATE = os.environ.get("NLA_OVERRIDE_VERBALIZER_PROMPT_TEMPLATE")
OVERRIDE_RECONSTRUCTOR_PROMPT_TEMPLATE = os.environ.get("NLA_OVERRIDE_RECONSTRUCTOR_PROMPT_TEMPLATE")
OVERRIDE_EXTRACTION_LAYER = os.environ.get("NLA_OVERRIDE_EXTRACTION_LAYER")
OVERRIDE_MSE_SCALE = os.environ.get("NLA_OVERRIDE_MSE_SCALE")


def _num_cuda_devices() -> int:
    if not torch.cuda.is_available():
        return 0
    try:
        return torch.cuda.device_count()
    except Exception:
        return 0


def _detect_device() -> str:
    """Default base device when no per-model override is given.

    Returns "cuda:0" on CUDA boxes (single- or multi-GPU), "mps" on Apple
    silicon, "cpu" otherwise. Per-model overrides (NLA_VERBALIZER_DEVICE,
    NLA_RECONSTRUCTOR_DEVICE, NLA_SOURCE_DEVICE) are layered on top in
    `_compute_default_devices`.
    """
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _normalize_device(spec: str) -> str:
    """Canonicalize a device string for downstream consumers.

    "cuda" -> "cuda:0" so .startswith("cuda") checks and base_gpu_id parsing
    behave consistently. "cpu", "mps", and "cuda:N" pass through unchanged.
    """
    spec = spec.strip()
    if spec == "cuda":
        return "cuda:0"
    return spec


def _compute_default_devices() -> tuple[str, str, str]:
    """Pick (verbalizer, reconstructor, source) defaults given hardware.

    Strategy (per-model GPU pinning, see README "Multi-GPU"):
      - 0 CUDA GPUs: everything goes to mps/cpu — env overrides allowed.
      - 1 CUDA GPU : everything on cuda:0.
      - 2+ CUDA GPUs: verbalizer on cuda:0, reconstructor + source on cuda:1.
        Rationale: the sglang verbalizer is the single biggest VRAM consumer
        (weights + KV pool + sglang overhead), so it gets a GPU to itself.
        The HF source + HF reconstructor are smaller (especially when
        truncated/quantized) and pair well on the second GPU.

    Each value can be overridden via NLA_*_DEVICE env vars, which take
    precedence over these defaults.
    """
    base = _detect_device()
    n_cuda = _num_cuda_devices()
    if n_cuda >= 2:
        verb = "cuda:0"
        recon = "cuda:1"
        source = "cuda:1"
    else:
        verb = recon = source = base
    return verb, recon, source


# Before the first CUDA call in the process. `torch.cuda.is_available()` inside
# `_detect_device()` below does not raise when the driver is too old for this torch build
# (the CUDA 13 wheels the engine installs) -- it answers False, which would quietly demote
# the whole server to CPU with no hint as to why. The explicit NLA_*_DEVICE values are what
# decide whether that is fatal: an all-CPU pinning was never going to touch the GPU. CLI
# --*-device flags are parsed after this module loads, so they can't be consulted here;
# use the env vars to run on CPU on a box whose driver is too old.
check_cuda_driver(
    [
        device
        for device in (
            os.environ.get("NLA_VERBALIZER_DEVICE"),
            os.environ.get("NLA_RECONSTRUCTOR_DEVICE"),
            os.environ.get("NLA_SOURCE_DEVICE"),
        )
        if device
    ],
    cpu_hint=(
        "To serve on CPU instead, set NLA_VERBALIZER_DEVICE, NLA_RECONSTRUCTOR_DEVICE, and NLA_SOURCE_DEVICE to cpu."
    ),
)

_DEFAULT_VERB_DEVICE, _DEFAULT_RECON_DEVICE, _DEFAULT_SOURCE_DEVICE = _compute_default_devices()
VERBALIZER_DEVICE = _normalize_device(os.environ.get("NLA_VERBALIZER_DEVICE", _DEFAULT_VERB_DEVICE))
RECONSTRUCTOR_DEVICE = _normalize_device(os.environ.get("NLA_RECONSTRUCTOR_DEVICE", _DEFAULT_RECON_DEVICE))
SOURCE_DEVICE = _normalize_device(os.environ.get("NLA_SOURCE_DEVICE", _DEFAULT_SOURCE_DEVICE))

# Memory-derived DEFAULTS for the verbalizer fan-out + token budget (see
# startup_memory.py for the tuning knobs). Explicit env vars still win; this only
# fills the default when NLA_MAX_CONCURRENT / NLA_MAX_NEW_TOKENS_LIMIT are unset.
# Called here rather than at import: it needs the resolved VERBALIZER_DEVICE above.
_NLA_SERVING_LIMITS = _nla_compute_serving_limits(VERBALIZER_DEVICE)
if "NLA_MAX_CONCURRENT" not in os.environ:
    MAX_CONCURRENT = _NLA_SERVING_LIMITS.max_concurrent_requests


# Globals
nla_client: NLAClient | Verbalizer | None = None
nla_reconstructor: NLAReconstructor | None = None
source_model: SourceModel | VLLMSourceModel | None = None
# The multilayer NLA's verbalizer, when NLA_MULTILAYER_VERBALIZER_MODEL is set.
multilayer_client: Verbalizer | None = None


# Accessors for the three model globals above, mirroring `Model.get_instance()` in
# apps/inference. Endpoints keep their own `is None` checks where they want a more specific
# message, but these are what the shared helpers and the nested SSE generators use: a closure
# cannot inherit its enclosing handler's narrowing of a global, so reading the global directly
# there would turn "model not loaded" into an AttributeError 500 instead of this 503.
def _require_source_model() -> SourceModel | VLLMSourceModel:
    if source_model is None:
        raise HTTPException(status_code=503, detail="Source model not loaded")
    return source_model


def _check_adapter(model: SourceModel | VLLMSourceModel, adapter: str | None) -> None:
    """400 unless `adapter` is None or one this server was started with."""
    if adapter is None:
        return
    names = model.adapters.names if model.adapters is not None else []
    if adapter not in names:
        allowed = ", ".join(names) if names else "none"
        raise HTTPException(status_code=400, detail=f"Unknown adapter {adapter!r}. This server has: {allowed}.")


def _require_client() -> NLAClient | Verbalizer:
    if nla_client is None:
        raise HTTPException(status_code=503, detail="NLA client not loaded")
    return nla_client


def _require_multilayer_client() -> Verbalizer:
    if multilayer_client is None:
        raise HTTPException(status_code=400, detail="This server has no multilayer NLA.")
    return multilayer_client


async def _extract(model: SourceModel | VLLMSourceModel, text: str, adapter: str | None) -> list[dict]:
    """``model.extract``: awaited on vLLM, on a worker thread for transformers, whose forward blocks."""
    if isinstance(model, VLLMSourceModel):
        return await model.extract(text, adapter)
    return await asyncio.to_thread(model.extract, text, adapter)


# Request gates. Constructed here rather than left as None until lifespan() so they are never
# Optional at the ~10 places that await them: asyncio.Semaphore has not bound a loop at
# construction since Python 3.10, so building one at import is safe. lifespan() still REPLACES
# each of these on startup, which is what keeps a semaphore from outliving the loop it bound to
# when the app is started more than once (as the tests do).
#
# Bounds the number of concurrent /explain requests. Sized by
# NLA_MAX_CONCURRENT_EXPLAINS (default 1 = legacy single-request behavior).
# (N+1)th request gets HTTP 429 — same fail-fast contract as the old lock.
_explain_semaphore = asyncio.Semaphore(MAX_CONCURRENT_EXPLAINS)
# Server-wide gate on in-flight verbalizer streams (sglang KV-pool occupancy).
# Sized by NLA_MAX_CONCURRENT. Shared across all /explain and /describe
# fan-outs so the pool occupancy bound holds regardless of how many requests
# are running in parallel.
_verbalizer_semaphore = asyncio.Semaphore(MAX_CONCURRENT)
# Gate concurrent GPU work on the source model (model.generate, extract).
_source_semaphore = asyncio.Semaphore(SOURCE_MAX_CONCURRENT)
# Bounds concurrent /score requests. Each /score does one reconstructor
# forward pass via run_in_executor; sized by NLA_RECONSTRUCTOR_MAX_CONCURRENT.
# (N+1)th request gets HTTP 429.
_reconstructor_semaphore = asyncio.Semaphore(RECONSTRUCTOR_MAX_CONCURRENT)
# Bounds concurrent /describe requests. Sized by NLA_MAX_DESCRIBE_REQUESTS.
# Distinct from _verbalizer_semaphore (which gates per-vector sglang
# streams across the whole server). (N+1)th request gets HTTP 429.
_describe_semaphore = asyncio.Semaphore(MAX_DESCRIBE_REQUESTS)


def _cuda_idx(device: str) -> int | None:
    """Return the GPU index for a "cuda[:N]" string, else None."""
    if device == "cuda":
        return 0
    if device.startswith("cuda:"):
        try:
            return int(device.split(":", 1)[1])
        except ValueError:
            return None
    return None


def _log_per_device_vram(label: str, indices: list[int]) -> None:
    """Print nvidia-smi + torch allocator VRAM for each unique GPU index."""
    if not indices:
        return
    parts = []
    for idx in indices:
        smi = _vram_used_gb(idx)
        alloc = _torch_cuda_alloc_gb(idx)
        parts.append(f"cuda:{idx} smi={smi:.2f} GB / torch={alloc:.2f} GB")
    print(f"[VRAM] {label}: {' | '.join(parts)}")


def load_models():
    global nla_client, nla_reconstructor, source_model, multilayer_client

    n_cuda = _num_cuda_devices()
    cuda_idxs_for_models: list[int] = []
    for d in (VERBALIZER_DEVICE, RECONSTRUCTOR_DEVICE, SOURCE_DEVICE):
        i = _cuda_idx(d)
        if i is not None and i not in cuda_idxs_for_models:
            cuda_idxs_for_models.append(i)
    is_cuda = bool(cuda_idxs_for_models)

    if n_cuda == 0:
        device_summary = f"verbalizer={VERBALIZER_DEVICE} reconstructor={RECONSTRUCTOR_DEVICE} source={SOURCE_DEVICE}"
    else:
        device_summary = (
            f"verbalizer={VERBALIZER_DEVICE} "
            f"reconstructor={RECONSTRUCTOR_DEVICE} "
            f"source={SOURCE_DEVICE}  (visible CUDA GPUs: {n_cuda})"
        )
    print(f"[NLA] device pinning: {device_summary}")

    if is_cuda:
        _log_per_device_vram("start (before any models)", cuda_idxs_for_models)

    # Build explicit config only when metadata overrides are provided;
    # otherwise NLAClient loads from nla_meta.yaml in the checkpoint.
    _overrides = {}
    if OVERRIDE_D_MODEL is not None:
        _overrides["d_model"] = int(OVERRIDE_D_MODEL)
    if OVERRIDE_INJECTION_SCALE is not None:
        _overrides["injection_scale"] = float(OVERRIDE_INJECTION_SCALE)
    if OVERRIDE_INJECTION_CHAR is not None:
        _overrides["injection_char"] = OVERRIDE_INJECTION_CHAR
    if OVERRIDE_INJECTION_TOKEN_ID is not None:
        _overrides["injection_token_id"] = int(OVERRIDE_INJECTION_TOKEN_ID)
    if OVERRIDE_INJECTION_LEFT_NEIGHBOR is not None:
        _overrides["injection_left_neighbor_id"] = int(OVERRIDE_INJECTION_LEFT_NEIGHBOR)
    if OVERRIDE_INJECTION_RIGHT_NEIGHBOR is not None:
        _overrides["injection_right_neighbor_id"] = int(OVERRIDE_INJECTION_RIGHT_NEIGHBOR)
    if OVERRIDE_VERBALIZER_PROMPT_TEMPLATE is not None:
        _overrides["verbalizer_prompt_template"] = OVERRIDE_VERBALIZER_PROMPT_TEMPLATE

    cfg = make_nla_config(**_overrides) if _overrides else None

    print(
        f"Loading NLA verbalizer: {VERBALIZER_MODEL} "
        f"(device={VERBALIZER_DEVICE}, "
        f"quantization={VERBALIZER_QUANTIZATION or 'none'}, "
        f"kv_cache_dtype={KV_CACHE_DTYPE or 'default'}, "
        f"cuda_graph_max_bs={CUDA_GRAPH_MAX_BS or 'default'}, "
        f"max_model_len={VERBALIZER_MAX_MODEL_LEN or 'model default'}, "
        f"torch_compile={TORCH_COMPILE})"
    )
    # The engine verbalizer picks its library from NLA_VERBALIZER_BACKEND and the device (see
    # verbalizer.resolve_backend); the legacy in-process sgl.Engine is the one path outside it.
    # Embedding lookup is tiny (~300 MB for Qwen 7B), so the embed table stays on CPU.
    verbalizer_kwargs: dict[str, Any] = {
        "nla_config": cfg,
        "embed_device": "cpu",
        "device": VERBALIZER_DEVICE,
        "tp_size": TP_SIZE,
        "mem_fraction_static": MEM_FRACTION,
        "quantization": VERBALIZER_QUANTIZATION,
        "kv_cache_dtype": KV_CACHE_DTYPE,
        "cuda_graph_max_bs": CUDA_GRAPH_MAX_BS,
        "enable_torch_compile": TORCH_COMPILE,
        "max_model_len": VERBALIZER_MAX_MODEL_LEN,
    }
    if VERBALIZER_BACKEND == "sglang":
        nla_client = NLAClient(VERBALIZER_MODEL, **verbalizer_kwargs)
    else:
        nla_client = Verbalizer(VERBALIZER_MODEL, backend=VERBALIZER_BACKEND, **verbalizer_kwargs)
    if is_cuda:
        _log_per_device_vram("after verbalizer", cuda_idxs_for_models)

    if MULTILAYER_VERBALIZER_MODEL:
        if VERBALIZER_BACKEND == "sglang":
            raise ValueError("The multilayer NLA runs on the engine verbalizer, not NLA_VERBALIZER_BACKEND=sglang")
        print(
            f"Loading multilayer NLA verbalizer: {MULTILAYER_VERBALIZER_MODEL} "
            f"({len(MULTILAYER_LAYERS)} slots, layers {MULTILAYER_LAYERS}, mem_fraction={MULTILAYER_MEM_FRACTION})"
        )
        multilayer_client = Verbalizer(
            MULTILAYER_VERBALIZER_MODEL,
            backend=VERBALIZER_BACKEND,
            num_slots=len(MULTILAYER_LAYERS),
            **{**verbalizer_kwargs, "nla_config": None, "mem_fraction_static": MULTILAYER_MEM_FRACTION},
        )

    if RECONSTRUCTOR_MODEL:
        print(
            f"Loading NLA reconstructor: {RECONSTRUCTOR_MODEL} "
            f"(device={RECONSTRUCTOR_DEVICE}, fp8={FP8_RECONSTRUCTOR}, "
            f"int4={INT4_RECONSTRUCTOR})"
        )
        try:
            nla_reconstructor = NLAReconstructor(
                RECONSTRUCTOR_MODEL,
                mse_scale=float(OVERRIDE_MSE_SCALE) if OVERRIDE_MSE_SCALE else None,
                reconstructor_prompt_template=OVERRIDE_RECONSTRUCTOR_PROMPT_TEMPLATE,
                device=RECONSTRUCTOR_DEVICE,
                dtype=resolve_dtype_for_device(RECONSTRUCTOR_DEVICE),
                fp8=FP8_RECONSTRUCTOR,
                int4=INT4_RECONSTRUCTOR,
            )
        except Exception as e:
            print(f"Failed to load reconstructor: {e}")
            print("/score endpoint will be unavailable")

        if is_cuda:
            n_layers_msg = ""
            if nla_reconstructor is not None:
                n = nla_reconstructor.backbone.config.num_hidden_layers
                n_layers_msg = (
                    f" — checkpoint provided {n} layers (NLAReconstructor "
                    f"only zeros lm_head + final norm — it does NOT drop "
                    f"layers, so this is the actual count loaded)"
                )
            _log_per_device_vram(f"after reconstructor{n_layers_msg}", cuda_idxs_for_models)

    if SOURCE_MODEL:
        extraction_layer = (
            int(OVERRIDE_EXTRACTION_LAYER)
            if OVERRIDE_EXTRACTION_LAYER is not None
            else nla_reconstructor.extraction_layer_index
            if nla_reconstructor is not None and nla_reconstructor.extraction_layer_index is not None
            else None
        )
        if extraction_layer is None:
            print(
                "WARNING: extraction layer not found in reconstructor sidecar and "
                "NLA_OVERRIDE_EXTRACTION_LAYER not set — skipping source model"
            )
        else:
            print(
                f"Loading source model: {SOURCE_MODEL} "
                f"(backend={SOURCE_BACKEND}, device={SOURCE_DEVICE}, layer {extraction_layer}, "
                f"truncate={TRUNCATE_SOURCE}, fp8={FP8_SOURCE})"
            )
            if SOURCE_BACKEND == "vllm":
                # Not under a try: a pod set up for this engine that cannot start it, or cannot fetch
                # an adapter, is a bad pod config and should stop here.
                source_model = VLLMSourceModel(
                    SOURCE_MODEL,
                    layer_index=extraction_layer,
                    read_layers=MULTILAYER_LAYERS if multilayer_client is not None else (),
                    fp8=FP8_SOURCE,
                    mem_fraction=SOURCE_MEM_FRACTION,
                    max_model_len=SOURCE_MAX_MODEL_LEN,
                    adapters=SOURCE_ADAPTERS,
                    gpu_slots=SOURCE_ADAPTER_GPU_SLOTS,
                )
            else:
                try:
                    source_model = SourceModel(
                        SOURCE_MODEL,
                        layer_index=extraction_layer,
                        device=SOURCE_DEVICE,
                        dtype=resolve_dtype_for_device(SOURCE_DEVICE),
                        truncate=TRUNCATE_SOURCE,
                        fp8=FP8_SOURCE,
                    )
                except Exception as e:
                    print(f"Failed to load source model: {e}")
                    print("/extract endpoint will be unavailable")

                # Outside the try above on purpose: a configured adapter that cannot load is a bad pod
                # config, and serving without it would answer its requests with a 400 that blames the
                # caller.
                if isinstance(source_model, SourceModel) and SOURCE_ADAPTERS:
                    source_model.adapters = SourceAdapters(
                        source_model.model,
                        SOURCE_ADAPTERS,
                        device=SOURCE_DEVICE,
                        dtype=resolve_dtype_for_device(SOURCE_DEVICE),
                        gpu_slots=SOURCE_ADAPTER_GPU_SLOTS,
                    )

            if is_cuda:
                _log_per_device_vram("after source model", cuda_idxs_for_models)

    if is_cuda:
        _log_per_device_vram("TOTAL idle (post-load, no requests)", cuda_idxs_for_models)
        print(
            "[VRAM] note: gap (nvidia-smi − torch in this process) = sglang's "
            "subprocess (verbalizer weights + KV pool live there) + CUDA "
            "context overhead + fragmentation. The verbalizer's GPU will "
            "show the largest gap."
        )


def _serving_url() -> str:
    """The address uvicorn was told to bind to (set in __main__ / env)."""
    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = os.getenv("SERVER_PORT", "5009")
    display_host = "localhost" if host in ("0.0.0.0", "::", "") else host
    return f"http://{display_host}:{port}"


def _format_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs}s" if minutes else f"{secs}s"


def _print_banner(title: str, lines: list[str]) -> None:
    """One visually obvious block, so the end of a long noisy startup is findable."""
    bar = "=" * 100
    body = "\n".join(f"  {line}" for line in lines)
    print(f"\n{bar}\n  {title}\n{'-' * 100}\n{body}\n{bar}\n", flush=True)


def _print_ready_banner(elapsed_seconds: float) -> None:
    verb_status = VERBALIZER_MODEL if nla_client is not None else "not loaded"
    recon_status = RECONSTRUCTOR_MODEL if nla_reconstructor is not None else "not loaded"
    source_status = f"{SOURCE_MODEL} (truncate={TRUNCATE_SOURCE})" if source_model is not None else "not loaded"
    _print_banner(
        f"==== LOADING COMPLETE - SERVING ON {_serving_url()} ====",
        [
            f"verbalizer: {verb_status} @ {VERBALIZER_DEVICE} "
            f"(backend={nla_client.backend if nla_client is not None else VERBALIZER_BACKEND})",
            f"reconstructor: {recon_status} @ {RECONSTRUCTOR_DEVICE}",
            f"source: {source_status} @ {SOURCE_DEVICE} (backend={SOURCE_BACKEND})",
            f"multilayer NLA: {MULTILAYER_VERBALIZER_MODEL} on layers {MULTILAYER_LAYERS}"
            if multilayer_client is not None
            else "multilayer NLA: none",
            f"source adapters: {len(SOURCE_ADAPTERS)} ({SOURCE_ADAPTER_GPU_SLOTS} on the GPU at most)",
            f"concurrency: source={SOURCE_MAX_CONCURRENT} "
            f"explain={MAX_CONCURRENT_EXPLAINS} verbalizer={MAX_CONCURRENT} "
            f"score={RECONSTRUCTOR_MAX_CONCURRENT} describe={MAX_DESCRIBE_REQUESTS}",
            f"startup took {_format_duration(elapsed_seconds)}",
        ],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _source_semaphore, _explain_semaphore, _verbalizer_semaphore
    global _reconstructor_semaphore, _describe_semaphore
    global nla_client, nla_reconstructor, source_model, multilayer_client
    startup_started_at = time.monotonic()
    _source_semaphore = asyncio.Semaphore(SOURCE_MAX_CONCURRENT)
    _explain_semaphore = asyncio.Semaphore(MAX_CONCURRENT_EXPLAINS)
    _verbalizer_semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    _reconstructor_semaphore = asyncio.Semaphore(RECONSTRUCTOR_MAX_CONCURRENT)
    _describe_semaphore = asyncio.Semaphore(MAX_DESCRIBE_REQUESTS)
    load_models()
    # Boot the verbalizer here rather than letting the first /explain pay for it (~75s on
    # vLLM). Must stay AFTER load_models(): vLLM sizes its KV pool from free VRAM at profiling
    # time, so the source model and reconstructor have to be resident first or the pool grows
    # and they no longer fit.
    if nla_client is not None:
        _warm_t0 = time.monotonic()
        print("[NLA] warming verbalizer...")
        await nla_client.aload()
        print(f"[NLA] verbalizer warm in {time.monotonic() - _warm_t0:.1f}s")
    if multilayer_client is not None:
        _warm_t0 = time.monotonic()
        print("[NLA] warming multilayer verbalizer...")
        await multilayer_client.aload()
        print(f"[NLA] multilayer verbalizer warm in {time.monotonic() - _warm_t0:.1f}s")
    if isinstance(source_model, VLLMSourceModel):
        _warm_t0 = time.monotonic()
        print("[NLA] starting the vLLM source model...")
        await source_model.aload()
        print(f"[NLA] vLLM source model up in {time.monotonic() - _warm_t0:.1f}s")
    print(f"[NLA] source-model concurrency gate: max={SOURCE_MAX_CONCURRENT} (NLA_SOURCE_MAX_CONCURRENT)")
    print(f"[NLA] /explain concurrency gate: max={MAX_CONCURRENT_EXPLAINS} (NLA_MAX_CONCURRENT_EXPLAINS)")
    print(f"[NLA] verbalizer fan-out gate (server-wide): max={MAX_CONCURRENT} (NLA_MAX_CONCURRENT)")
    print(f"[NLA] /score concurrency gate: max={RECONSTRUCTOR_MAX_CONCURRENT} (NLA_RECONSTRUCTOR_MAX_CONCURRENT)")
    print(f"[NLA] /describe concurrency gate: max={MAX_DESCRIBE_REQUESTS} (NLA_MAX_DESCRIBE_REQUESTS)")
    print(f"[NLA] reconstruction batch size: {RECONSTRUCTION_BATCH_SIZE} (NLA_RECONSTRUCTION_BATCH_SIZE)")
    _print_ready_banner(time.monotonic() - startup_started_at)
    yield
    if nla_client is not None:
        nla_client.shutdown()
        nla_client = None
    if multilayer_client is not None:
        multilayer_client.shutdown()
        multilayer_client = None
    if isinstance(source_model, VLLMSourceModel):
        source_model.shutdown()
    nla_reconstructor = None
    source_model = None


async def verify_secret(x_secret_key: str | None = Header(default=None)):
    """Verify the secret key header if SECRET is configured."""
    if SECRET is not None:
        if x_secret_key is None:
            raise HTTPException(status_code=401, detail="X-SECRET-KEY header required")
        if x_secret_key != SECRET:
            raise HTTPException(status_code=403, detail="Invalid secret key")


app = FastAPI(
    title="NLA Inference Server",
    description="Natural Language Autoencoder — activation vector <-> text",
    lifespan=lifespan,
    dependencies=[Depends(verify_secret)],
)


class SecretKeyMiddleware:
    """Reject a request without the shared secret, when SECRET is configured.

    The app-level ``verify_secret`` dependency cannot reach ``/docs`` or ``/openapi.json``,
    which FastAPI mounts as plain routes; middleware covers every path.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if SECRET is not None and scope["type"] == "http" and Headers(scope=scope).get("x-secret-key") != SECRET:
            response = JSONResponse(status_code=401, content={"error": "Invalid or missing X-SECRET-KEY header"})
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


app.add_middleware(SecretKeyMiddleware)

# How long the /health forward pass may take before the pod reports unhealthy. Below a
# monitor's own timeout on purpose, so the answer is a 503 with a reason, not a dropped
# connection.
HEALTH_PROBE_TIMEOUT_SECONDS = float(os.getenv("HEALTH_PROBE_TIMEOUT", "20"))


# ─── Request-shape limits (bound worst-case memory per request) ─────────────
#
# These complement the global concurrency gates (NLA_MAX_CONCURRENT_EXPLAINS,
# NLA_MAX_CONCURRENT, NLA_SOURCE_MAX_CONCURRENT). The concurrency gates cap
# the number of in-flight units of work; these limits cap the SIZE of each
# unit of work, so a single pathological request can't blow up VRAM.
#
# All overridable via env vars. Defaults are deliberately generous — a
# legitimate /explain over a 16k-token document with 256 positions still
# fits — but reject obvious abuse (multi-million-char text bodies, etc.).
#
# Max characters in any single input `text` field. ~16k tokens at the
# typical 4 chars/token rate. Source-model prefill compute scales with L
# (and attention with L²); a 1M-char body spikes both.
MAX_INPUT_CHARS = int(os.environ.get("NLA_MAX_INPUT_CHARS", "65536"))
# Max number of positions that one /explain may describe. Combined with
# NLA_MAX_CONCURRENT_EXPLAINS this bounds total per-request verbalizer
# fan-out at NLA_MAX_CONCURRENT_EXPLAINS × MAX_POSITIONS_PER_REQUEST,
# though the server-wide _verbalizer_semaphore (NLA_MAX_CONCURRENT) is the
# binding constraint at peak.
MAX_POSITIONS_PER_REQUEST = int(os.environ.get("NLA_MAX_POSITIONS_PER_REQUEST", "512"))
# Max max_new_tokens accepted on /explain, /describe, /compare. Each
# in-flight verbalizer stream's KV-cache slot scales linearly with this;
# a runaway value (e.g. 32k) multiplies sglang's pool occupancy and
# causes runtime OOM rather than a clean rejection.
MAX_NEW_TOKENS_LIMIT = int(os.environ.get("NLA_MAX_NEW_TOKENS_LIMIT", str(_NLA_SERVING_LIMITS.max_new_tokens)))
# Max activations per /describe call. Same fan-out bookkeeping as
# MAX_POSITIONS_PER_REQUEST above.
MAX_DESCRIBE_BATCH = int(os.environ.get("NLA_MAX_DESCRIBE_BATCH", "512"))
# Max characters in /score's `description`. Reconstructor scoring is a
# single forward pass, so only matters for extreme inputs; cap is loose.
MAX_DESCRIPTION_CHARS = int(os.environ.get("NLA_MAX_DESCRIPTION_CHARS", "8192"))
# Max completion_tokens for /v1/chat/completions; clamped silently rather
# than rejected (OpenAI-compatible endpoint).
MAX_COMPLETION_TOKENS = 512


# ─── Request/Response models ────────────────────────────────────────────────
#
# These are the source of truth for the wire: FastAPI derives openapi.json from them and the
# webapp's TypeScript types are generated from that.
#
# Field names stay snake_case. Unlike apps/inference and apps/autointerp, which alias to
# camelCase, this server's names are load-bearing in two ways that make renaming them a data
# migration rather than a refactor: `/api/nla/explain` stores ExplainResult records verbatim in
# NlaExplainCache.resultJson, and those rows back permanent public share URLs; and `full_text`,
# `token_id`, `layer_index` and `prompt_length` appear in published swagger on the `/api/nla/*`
# routes. See the note in the repo's AGENTS.md on when aliasing is safe.


class NlaSchema(BaseModel):
    """Base for every wire model here.

    Deliberately has no ``alias_generator``: see the note above.
    """

    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())


class _SamplingKnobs(NlaSchema):
    """The sampling knobs a generating endpoint takes.

    A knob left unset takes the generating checkpoint's own ``generation_config.json``
    recommendation (the verbalizer's for ``/describe``, ``/compare`` and ``/explain``, the source
    model's for ``/completion``), or the neutral value where that states nothing. The response
    reports what the generation ran with.
    """

    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="0 is greedy. Unset: the checkpoint's generation_config.json recommendation, else 1.0.",
    )
    top_k: int | None = Field(
        default=None,
        ge=0,
        description="Sample from the k most likely tokens; 0 keeps all. Unset: the checkpoint's recommendation, else all.",
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Nucleus sampling mass; 1.0 keeps all. Unset: the checkpoint's recommendation, else all.",
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Flat subtraction from the logit of every token already generated, before the temperature. Unset: 0.",
    )


class SamplingReport(NlaSchema):
    """The settings a generation ran with, every knob decided; see ``_SamplingKnobs``."""

    temperature: float
    top_k: int | None = Field(default=None, description="Null: no top-k filtering")
    top_p: float | None = Field(default=None, description="Null: no nucleus filtering")
    presence_penalty: float


def _resolve_sampling(recommended: RecommendedSampling, req: _SamplingKnobs) -> SamplingSettings:
    return resolve_sampling(
        recommended,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        presence_penalty=req.presence_penalty,
    )


def _sampling_report(settings: SamplingSettings) -> SamplingReport:
    return SamplingReport(
        temperature=settings.temperature,
        top_k=settings.top_k,
        top_p=settings.top_p,
        presence_penalty=settings.presence_penalty,
    )


class DescribeRequest(_SamplingKnobs):
    activations: list[list[float]] = Field(
        ...,
        description="List of activation vectors, each of length d_model",
        min_length=1,
        max_length=MAX_DESCRIBE_BATCH,
    )
    max_new_tokens: int = Field(default=200, gt=0, le=MAX_NEW_TOKENS_LIMIT)
    stream: bool = Field(default=False, description="Stream results as SSE events")


class DescriptionResult(NlaSchema):
    description: str
    mse: float | None = Field(default=None, description="Reconstruction MSE (if reconstructor available)")
    cosine_similarity: float | None = Field(default=None, description="Cosine similarity (if reconstructor available)")


class DescribeResponse(NlaSchema):
    results: list[DescriptionResult]
    sampling: SamplingReport | None = Field(default=None, description="What every description ran with")


class ScoreRequest(NlaSchema):
    description: str = Field(
        ...,
        description="Text description to score",
        max_length=MAX_DESCRIPTION_CHARS,
    )
    activation: list[float] = Field(
        ...,
        description="Original activation vector",
    )


class ScoreResponse(NlaSchema):
    mse: float = Field(description="Reconstruction MSE, range [0, 4]. ~0.2 good, ~1 mediocre, 2 orthogonal")
    cosine_similarity: float


class CompareRequest(_SamplingKnobs):
    activation_a: list[float] = Field(..., description="First activation vector")
    activation_b: list[float] = Field(..., description="Second activation vector")
    max_new_tokens: int = Field(default=200, gt=0, le=MAX_NEW_TOKENS_LIMIT)


class CompareResponse(NlaSchema):
    description: str = Field(description="Description of the difference vector (a - b)")
    diff_norm: float = Field(description="L2 norm of the difference vector")
    mse: float | None = Field(default=None)
    cosine_similarity: float | None = Field(default=None)
    sampling: SamplingReport | None = Field(default=None, description="What the description ran with")


class ChatMessageInput(NlaSchema):
    role: str = Field(..., description="Chat role, e.g. user / assistant / system")
    content: str = Field(default="", description="Message text")
    channel: str | None = Field(
        default=None,
        description="Optional harmony channel (analysis/final/commentary) for assistant turns.",
    )


class _ChatTemplateMixin(NlaSchema):
    """Shared optional fields for endpoints that can accept structured chat
    ``messages`` (rendered server-side via the model's real chat template) as an
    alternative to a pre-rendered ``text`` string. When ``messages`` is provided,
    per-token span metadata (role/section/channel/message_index) is attached to
    the response so the frontend needs no per-family chat-format knowledge."""

    messages: list[ChatMessageInput] | None = Field(
        default=None,
        description=(
            "Structured chat messages. When set, the server applies the model's "
            "chat template (ignoring `text`) and returns per-token spans."
        ),
    )
    add_generation_prompt: bool = Field(default=True)
    continue_final_message: bool = Field(default=False)
    enable_thinking: bool | None = Field(default=None)


class _AdapterMixin(NlaSchema):
    """For endpoints that run the source model, which can run with a LoRA adapter."""

    adapter: str | None = Field(
        default=None,
        description=(
            "Name of a LoRA adapter of the source model to read activations from (and, on "
            "/completion, to generate with), from `source_adapters` in GET /health. Omit for the "
            "base model. Names that the server was not started with are refused."
        ),
    )


class TokenizeRequest(_ChatTemplateMixin):
    text: str | None = Field(
        default=None,
        description="Input text to tokenize (or provide `messages`).",
        max_length=MAX_INPUT_CHARS,
    )


class CompletionRequest(_ChatTemplateMixin, _SamplingKnobs, _AdapterMixin):
    text: str | None = Field(
        default=None,
        description="Prompt text to extend (or provide `messages`).",
        max_length=MAX_INPUT_CHARS,
    )
    # completion_tokens is silently clamped server-side to MAX_COMPLETION_TOKENS
    # (see _completion handler) for back-compat; we only enforce a positive
    # lower bound here.
    completion_tokens: int = Field(
        default=16,
        ge=1,
        description=(
            f"Number of tokens to generate as continuation (clamped server-side to 1-{MAX_COMPLETION_TOKENS})."
        ),
    )
    stream: bool = Field(
        default=False,
        description="If true, stream tokens as SSE events instead of returning the full response.",
    )


# UTF-8 lookahead cap: max bytes per char is 4, and byte-level BPE tokens
# typically map to 1-2 bytes for non-ASCII, so 4 tokens of buffering is
# enough to resolve any legitimate multi-byte glyph. Longer runs are
# treated as genuinely unresolvable bytes and surface as `\ufffd`.
_FRAGMENT_LOOKAHEAD = 4
_REPLACEMENT_CHAR = "\ufffd"


def _decode_with_fragments(tokenizer, ids: list[int]) -> list[tuple[str, int, int]]:
    """Decode token ids to display strings, merging byte-fragment runs.

    Byte-level BPE tokenizers (Qwen, Llama, GPT-style) split multi-byte
    UTF-8 glyphs (emojis, CJK, accents) across token boundaries; decoding
    each id individually then yields `\ufffd` for the partial bytes. To
    keep per-position chips informative without losing position structure,
    this helper finds runs of consecutive ids whose individual decode
    contains `\ufffd` but whose joined decode is clean, and emits the
    full glyph string for *every* id in the run, tagged with
    `(fragment_index, fragment_count)` so the client can render a
    visual marker.

    Returns one tuple per input id; positions / token_ids are unchanged.
    """
    out: list[tuple[str, int, int]] = []
    n = len(ids)
    i = 0
    while i < n:
        single = tokenizer.decode([ids[i]])
        if _REPLACEMENT_CHAR not in single:
            out.append((single, 0, 1))
            i += 1
            continue
        # Byte fragment: extend forward up to _FRAGMENT_LOOKAHEAD additional
        # tokens looking for a clean joined decode.
        joined = single
        run_end = i + 1
        while run_end < n and _REPLACEMENT_CHAR in joined and (run_end - i) < _FRAGMENT_LOOKAHEAD:
            run_end += 1
            joined = tokenizer.decode(ids[i:run_end])
        if _REPLACEMENT_CHAR in joined:
            # Couldn't resolve: emit just the offending id as-is and
            # advance one. Subsequent ids will be reconsidered on their
            # own merits.
            out.append((single, 0, 1))
            i += 1
            continue
        run_count = run_end - i
        for k in range(run_count):
            out.append((joined, k, run_count))
        i = run_end
    return out


class TokenInfo(NlaSchema):
    token: str
    token_id: int
    position: int
    fragment_index: int = Field(
        default=0,
        description=(
            "0-based index within a multi-token byte fragment run. 0 for tokens that decode cleanly on their own."
        ),
    )
    fragment_count: int = Field(
        default=1,
        description=(
            "Total number of tokens in this byte-fragment run (1 for "
            "tokens that decode cleanly on their own). When >1, the "
            "`token` string is the merged glyph and is identical for "
            "every token in the run."
        ),
    )
    # Per-token chat-span metadata, populated only when the request supplied
    # structured `messages` (server-side chat templating). Null for raw-text.
    role: str | None = Field(default=None)
    section: str | None = Field(default=None, description='"header" | "content" | "footer" | "scaffold"')
    channel: str | None = Field(default=None)
    message_index: int | None = Field(default=None)


class TokenizeResponse(NlaSchema):
    tokens: list[TokenInfo]
    prompt_length: int = Field(description="Number of tokens from the original input text")
    text: str = Field(description="Full text (original + any generated completion)")
    sampling: SamplingReport | None = Field(
        default=None, description="What a /completion generation ran with; absent from /tokenize"
    )


class ExtractRequest(_ChatTemplateMixin, _AdapterMixin):
    text: str | None = Field(
        default=None,
        description="Input text to extract activations from (or provide `messages`).",
        max_length=MAX_INPUT_CHARS,
    )


class TokenActivation(NlaSchema):
    token: str
    token_id: int
    position: int
    activation: list[float]
    l2_norm: float


class ExtractResponse(NlaSchema):
    layer_index: int
    tokens: list[TokenActivation]


class ExplainRequest(_ChatTemplateMixin, _SamplingKnobs, _AdapterMixin):
    text: str | None = Field(
        default=None,
        description="Input text to extract activations from (or provide `messages`).",
        max_length=MAX_INPUT_CHARS,
    )
    positions: list[int] | None = Field(
        default=None,
        description="Token positions to describe (Python-style indexing, e.g. [-1] for last). "
        "If omitted or empty, all positions are described.",
        max_length=MAX_POSITIONS_PER_REQUEST,
    )
    max_new_tokens: int = Field(
        default=200,
        gt=0,
        le=MAX_NEW_TOKENS_LIMIT,
        description="Max tokens for NLA verbalizer explanation",
    )
    reverse: bool = Field(
        default=True,
        description="Process token positions in reverse order (last to first)",
    )
    stream: bool = Field(default=False, description="Stream results as SSE events")
    multilayer: bool = Field(
        default=False,
        description=(
            "Explain with the multilayer NLA: each position's residual stream after every layer in "
            "`multilayer_layers` (GET /health) at once, with no reconstruction score. Refused unless "
            "the server loaded one."
        ),
    )


class ExplainResult(NlaSchema):
    token: str
    token_id: int
    position: int
    l2_norm: float
    description: str
    mse: float | None = Field(default=None)
    cosine_similarity: float | None = Field(default=None)
    generated: bool = Field(
        default=False,
        description="True if this token was generated (not from original input)",
    )
    fragment_index: int = Field(default=0)
    fragment_count: int = Field(default=1)
    # Per-token chat-span metadata (populated only when `messages` was supplied).
    role: str | None = Field(default=None)
    section: str | None = Field(default=None)
    channel: str | None = Field(default=None)
    message_index: int | None = Field(default=None)


class ExplainResponse(NlaSchema):
    layer_index: int
    results: list[ExplainResult]
    sampling: SamplingReport | None = Field(default=None, description="What every explanation ran with")


class NlaFrameSchema(NlaSchema):
    """Marker base for a payload emitted as an SSE frame rather than a response body.

    Streamed frames never reach ``openapi.json`` -- there is no single response body to
    describe -- so nothing generated checks them, and four webapp files parse them field by
    field. Declaring them here gives ``tests/test_frame_contract.py`` something to discover, so
    a renamed field fails a test instead of silently reaching the browser as ``undefined``.

    ``DescriptionResult`` and ``ExplainResult`` are also sent as final frames but stay on
    ``NlaSchema``, because they are response-body models first and the spec already pins them.
    """


class CompletionPromptFrame(NlaFrameSchema):
    """First frame of a ``/completion`` stream: the tokenized prompt, and what the generation runs with."""

    type: Literal["prompt"] = "prompt"
    prompt_length: int
    tokens: list[TokenInfo]
    sampling: SamplingReport | None = None


class CompletionTokenFrame(NlaFrameSchema):
    """One generated token."""

    type: Literal["token"] = "token"
    token: TokenInfo


class CompletionDoneFrame(NlaFrameSchema):
    """Final frame of a ``/completion`` stream, carrying the full text."""

    type: Literal["done"] = "done"
    text: str


class DescribeSamplingFrame(NlaFrameSchema):
    """First frame of a ``/describe`` stream: what every description runs with. Carries neither
    ``description`` nor ``text``, so the consumers that key on those pass over it."""

    type: Literal["sampling"] = "sampling"
    sampling: SamplingReport


class DescribeProgressFrame(NlaFrameSchema):
    """Partial verbalizer output for one vector in a ``/describe`` batch.

    Must not carry a ``description``: consumers use that key's presence to tell a partial frame
    from the final :class:`DescriptionResult`, and so does the server's own completion counter.
    """

    index: int
    text: str
    done: Literal[False] = False


class ExplainMetaFrame(NlaFrameSchema):
    """First frame of an ``/explain`` stream, before any position is described."""

    layer_index: int
    total: int
    prompt_length: int
    sampling: SamplingReport | None = None


class ExplainProgressFrame(NlaFrameSchema):
    """Partial verbalizer output for one token position.

    Must not carry a ``description``, for the same reason as :class:`DescribeProgressFrame`.
    """

    position: int
    text: str
    done: Literal[False] = False


class StreamErrorFrame(NlaFrameSchema):
    """Last frame of a ``/describe`` or ``/explain`` stream that failed. No ``[DONE]`` follows.

    Must not carry a ``description``, so the completion counter does not count it.
    """

    error: str


class HealthLimits(NlaSchema):
    """The request caps this process was configured with, so a client can pre-validate."""

    max_input_chars: int
    max_positions_per_request: int
    max_new_tokens: int
    max_describe_batch: int
    max_description_chars: int
    max_completion_tokens: int


class HealthGpu(NlaSchema):
    """One visible CUDA device, as ``torch.cuda.mem_get_info`` reports it."""

    index: int
    name: str
    free_bytes: int
    total_bytes: int


class HealthResponse(NlaSchema):
    """Which components loaded and how they were configured, plus the ``/health`` verdict.

    Most fields are null until the lifespan finishes, and stay null for whichever of the
    verbalizer / reconstructor / source model this process did not load. ``GET /`` reports
    configuration only; ``GET /health`` also runs one token through the verbalizer, and
    ``status`` is ``ok`` (200) or ``unhealthy`` (503, with ``error``) by that result.
    """

    status: str
    # Wall time of the /health forward pass. Null when it did not run.
    probe_ms: float | None = None
    error: str | None = None
    gpus: list[HealthGpu] = Field(default_factory=list)
    verbalizer_model: str
    d_model: int | None = None
    verbalizer_quantization: str | None = None
    verbalizer_kv_cache_dtype: str | None = None
    verbalizer_cuda_graph_max_bs: int | None = None
    verbalizer_torch_compile: bool | None = None
    verbalizer_device: str | None = None
    reconstructor_available: bool
    reconstructor_fp8: bool | None = None
    reconstructor_int4: bool | None = None
    reconstructor_device: str | None = None
    source_model: str | None = None
    extraction_layer: int | None = None
    source_truncated: bool | None = None
    source_fp8: bool | None = None
    source_device: str | None = None
    # LoRA adapters a request may name in `adapter`, and how many fit on the GPU at once.
    source_adapters: list[str] = Field(default_factory=list)
    source_adapter_gpu_slots: int | None = None
    source_backend: str | None = None
    multilayer_verbalizer_model: str | None = None
    multilayer_layers: list[int] = Field(default_factory=list)
    completion_available: bool
    num_cuda_devices: int
    max_concurrent: int
    max_concurrent_explains: int
    source_max_concurrent: int
    reconstructor_max_concurrent: int
    max_describe_requests: int
    limits: HealthLimits


# ─── Reconstruction batcher ─────────────────────────────────────────────────


_BATCH_SKIP = object()  # sentinel: a registered submitter bailed out


class _ReconstructionBatcher:
    """Coalesce per-stream `reconstructor.score()` calls into batched forward
    passes.

    Lifetime is one batcher per request (one per /describe stream, one per
    /explain stream). Each fan-out task either calls
    ``await batcher.score(description, vector)`` to get its (mse, cos) back,
    or ``batcher.skip()`` to drop out (e.g. on stream error) without
    deadlocking the batch loop.

    Triggering policy — the loop runs a batch as soon as EITHER:
      * the queue has reached `batch_size` items, OR
      * every registered submitter has either submitted or skipped (so
        no more items can possibly arrive).

    A submitter that hasn't yet submitted will block its batch peers, but
    only for the time of its own generation — we never wait for ALL
    submitters at once (that's the policy this class explicitly avoids).
    """

    def __init__(
        self,
        reconstructor: NLAReconstructor,
        total_submitters: int,
        batch_size: int,
    ) -> None:
        self._rec = reconstructor
        self._batch_size = max(1, batch_size)
        self._queue: asyncio.Queue = asyncio.Queue()
        # Submitters registered but not yet submitted/skipped. Drives the
        # "no more items will come" signal that flushes partial batches.
        self._unsubmitted = total_submitters
        self._total = total_submitters
        self._task = asyncio.create_task(self._run())

    async def score(self, description: str, vector: np.ndarray) -> tuple[float, float]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        # Order matters: decrement BEFORE enqueueing so the batcher loop
        # never observes the queued item while still believing more
        # submissions are pending. The two ops together are atomic from
        # the loop's perspective (no awaits between them), so the
        # batcher can't see an inconsistent state.
        self._unsubmitted -= 1
        self._queue.put_nowait((description, vector, fut))
        return await fut

    def skip(self) -> None:
        """Mark a registered submitter as bailed (e.g. generation errored).

        Pushes a sentinel so the batcher loop wakes up if it's blocked
        waiting on `queue.get()` for a submission that will never arrive.
        """
        self._unsubmitted -= 1
        self._queue.put_nowait(_BATCH_SKIP)

    async def aclose(self) -> None:
        """Wait for the batcher loop to finish processing all submitters."""
        try:
            await self._task
        except Exception:
            logger.exception("reconstruction batcher loop failed")

    async def _run(self) -> None:
        processed = 0
        while processed < self._total:
            first = await self._queue.get()
            if first is _BATCH_SKIP:
                processed += 1
                continue
            batch = [first]
            # Drain anything already queued (non-blocking) up to batch size.
            while len(batch) < self._batch_size:
                try:
                    item = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item is _BATCH_SKIP:
                    processed += 1
                    continue
                batch.append(item)
            # Wait for more submissions only if the batch isn't full AND
            # more submitters haven't reported in yet. This is the core
            # of the "fire as soon as 4 are ready" policy: we never block
            # for the WHOLE fan-out, only for peers that may arrive soon.
            while len(batch) < self._batch_size and self._unsubmitted > 0:
                item = await self._queue.get()
                if item is _BATCH_SKIP:
                    processed += 1
                    continue
                batch.append(item)

            descriptions = [b[0] for b in batch]
            vectors = [b[1] for b in batch]
            t0 = time.perf_counter()
            try:
                results = await asyncio.to_thread(self._rec.score_batch, descriptions, vectors)
            except Exception as e:
                logger.exception(
                    "reconstruction score_batch failed (batch_size=%d)",
                    len(batch),
                )
                for _, _, fut in batch:
                    if not fut.done():
                        fut.set_exception(e)
                processed += len(batch)
                continue
            logger.info(f"reconstruction batch: scored {len(batch)} item(s) in {time.perf_counter() - t0:.2f}s")
            for (_, _, fut), r in zip(batch, results):
                if not fut.done():
                    fut.set_result(r)
            processed += len(batch)


async def _cancel_tasks(tasks: list[asyncio.Task]) -> None:
    """Stop the other per-item tasks of a stream after one fails, and wait until they stop."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


# ─── Endpoints ──────────────────────────────────────────────────────────────


def _encode_with_special(text: str) -> list[int]:
    """The canonical NLA tokenization (matches /tokenize, /completion, extract)."""
    return encode_with_special(_require_source_model().tokenizer, text)


def _resolve_text_and_spans(req) -> tuple[str, list[dict] | None]:
    """Return ``(text, spans_by_position)`` for a request.

    If ``req.messages`` is set, render via the model's real chat template and
    compute per-token spans (aligned to ``_encode_with_special``). Otherwise use
    ``req.text`` with no spans (raw-text callers are unchanged).
    """
    messages = getattr(req, "messages", None)
    if messages:
        tokenizer = _require_source_model().tokenizer
        if not has_chat_template(tokenizer):
            raise HTTPException(
                status_code=400,
                detail="Source model tokenizer has no chat template; send `text` instead of `messages`.",
            )
        msgs = [m.model_dump(exclude_none=True) for m in messages]
        tmpl_kwargs: dict = {}
        if getattr(req, "enable_thinking", None) is not None:
            tmpl_kwargs["enable_thinking"] = req.enable_thinking
        try:
            rendered, spans = compute_spans(
                tokenizer,
                msgs,
                encode=_encode_with_special,
                add_generation_prompt=getattr(req, "add_generation_prompt", True),
                continue_final_message=getattr(req, "continue_final_message", False),
                **tmpl_kwargs,
            )
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Failed to apply chat template: {e}") from e
        if len(rendered) > MAX_INPUT_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Rendered chat exceeds {MAX_INPUT_CHARS} chars.",
            )
        return rendered, [s.as_dict() for s in spans]
    text = getattr(req, "text", None)
    if not text:
        raise HTTPException(status_code=400, detail="Provide either `text` or `messages`.")
    return text, None


def _span_at(spans: list[dict] | None, position: int) -> dict | None:
    if spans is not None and 0 <= position < len(spans):
        return spans[position]
    return None


def _make_token_infos(ids: list[int], spans: list[dict] | None) -> list[TokenInfo]:
    fragments = _decode_with_fragments(_require_source_model().tokenizer, ids)
    infos: list[TokenInfo] = []
    for i, (tid, (text, fidx, fcount)) in enumerate(zip(ids, fragments)):
        sp = _span_at(spans, i)
        infos.append(
            TokenInfo(
                token=text,
                token_id=tid,
                position=i,
                fragment_index=fidx,
                fragment_count=fcount,
                role=sp["role"] if sp else None,
                section=sp["section"] if sp else None,
                channel=sp["channel"] if sp else None,
                message_index=sp["message_index"] if sp else None,
            )
        )
    return infos


@app.post("/tokenize", responses={200: {"model": TokenizeResponse}})
async def tokenize(req: TokenizeRequest):
    """Tokenize text (or structured chat `messages`) using the source model's
    tokenizer. When `messages` is provided, the model's chat template is applied
    server-side and per-token span metadata is returned."""
    if source_model is None:
        raise HTTPException(status_code=503, detail="Source model not loaded")

    text, spans = _resolve_text_and_spans(req)
    ids = _encode_with_special(text)

    return TokenizeResponse(
        tokens=_make_token_infos(ids, spans),
        prompt_length=len(ids),
        text=text,
    )


class _TokenIdStreamer(BaseStreamer):
    """BaseStreamer subclass that pushes generated token ids onto a thread-safe
    queue. Skips the prompt tokens that `model.generate()` echoes on the
    first `put()` call so consumers only receive newly generated tokens.
    """

    def __init__(self) -> None:
        self.queue: Queue = Queue()
        self._next_tokens_are_prompt = True

    def put(self, value):  # type: ignore[override]
        if self._next_tokens_are_prompt:
            self._next_tokens_are_prompt = False
            return
        # `value` may be a 1D or 2D tensor of token ids.
        ids = value.flatten().tolist()
        for tid in ids:
            self.queue.put(int(tid))

    def end(self):  # type: ignore[override]
        self.queue.put(None)


async def _queue_ids(queue: Queue) -> AsyncIterator[int]:
    """The token ids a ``generate()`` thread pushes onto ``queue``, up to its closing None."""
    loop = asyncio.get_running_loop()
    while True:
        # Block in a worker thread so we don't stall the event loop.
        tid = await loop.run_in_executor(None, queue.get)
        if tid is None:
            return
        yield tid


def _sampling_kwargs(sampling: SamplingSettings, prompt_len: int) -> dict:
    """`generate()` keywords for the resolved settings; the engine's translation, shared with
    the graph server."""
    return hf_generate_kwargs(sampling, prompt_len=prompt_len)


def _source_terminal_token_ids() -> set[int]:
    """`terminal_token_ids` bound to the loaded source model."""
    if source_model is None:
        return set()
    # The vLLM source carries its own generation_config, where the HF one's model does.
    config_holder = source_model if isinstance(source_model, VLLMSourceModel) else source_model.model
    return terminal_token_ids(source_model.tokenizer, config_holder)


@app.post("/completion", responses={200: {"model": TokenizeResponse}})
async def completion(req: CompletionRequest):
    """Generate a continuation for the prompt and return tokens for the
    full (prompt + completion) text. Set `stream=true` to receive tokens
    incrementally as SSE events.
    """
    model = _require_source_model()
    _check_adapter(model, req.adapter)
    if model.truncated:
        raise HTTPException(
            status_code=503,
            detail=(
                "Source model is loaded in truncated mode (extraction-only): "
                "lm_head and post-extraction layers were dropped to save VRAM. "
                "Restart with NLA_TRUNCATE_SOURCE=0 (or --no-truncate-source) "
                "to enable /completion, or call an external completion API."
            ),
        )

    completion_tokens = max(1, min(MAX_COMPLETION_TOKENS, req.completion_tokens))

    text, prompt_spans = _resolve_text_and_spans(req)
    prompt_ids: list[int] = _encode_with_special(text)
    prompt_length = len(prompt_ids)
    sampling = _resolve_sampling(model.recommended_sampling, req)

    def _spans_with_generated(all_ids: list[int]) -> list[dict] | None:
        # Generated (assistant) tokens can't be known by the prompt template;
        # tag them as an assistant content run so span-driven grouping treats
        # the continuation as the assistant turn. The terminating token gets
        # `footer` so clients can tell the turn-end marker apart from real text.
        if prompt_spans is None:
            return None
        terminal_ids = _source_terminal_token_ids()
        extended = list(prompt_spans)
        for pos in range(prompt_length, len(all_ids)):
            extended.append(
                {
                    "role": "assistant",
                    "section": "footer" if all_ids[pos] in terminal_ids else "content",
                    "channel": None,
                    "message_index": None,
                }
            )
        return extended

    if not req.stream:

        def _do_generate() -> list[int]:
            assert isinstance(model, SourceModel)
            input_ids = torch.tensor([prompt_ids], device=model.device)
            with torch.inference_mode(), model.adapter_scope(req.adapter):
                gen_ids = model.model.generate(
                    input_ids,
                    max_new_tokens=completion_tokens,
                    **_sampling_kwargs(sampling, prompt_length),
                )
            ids_out = gen_ids[0].tolist()
            del input_ids, gen_ids
            if model.device.startswith("cuda"):
                torch.cuda.empty_cache()
            return ids_out

        async with _source_semaphore:
            if isinstance(model, VLLMSourceModel):
                generated = model.generate_ids(
                    prompt_ids, max_new_tokens=completion_tokens, sampling=sampling, adapter=req.adapter
                )
                all_ids = prompt_ids + [tid async for tid in generated]
            else:
                all_ids = await asyncio.to_thread(_do_generate)

        full_text = model.tokenizer.decode(all_ids, skip_special_tokens=False)

        return TokenizeResponse(
            tokens=_make_token_infos(all_ids, _spans_with_generated(all_ids)),
            prompt_length=prompt_length,
            text=full_text,
            sampling=_sampling_report(sampling),
        )

    # ── Streaming path ────────────────────────────────────────────────────
    # Acquire the source-model gate BEFORE spawning the worker thread, and
    # release in the event_stream's finally so we hold it for the full
    # generation lifetime.
    await _source_semaphore.acquire()
    thread: threading.Thread | None = None
    try:
        new_ids: AsyncIterator[int]
        if isinstance(model, VLLMSourceModel):
            new_ids = model.generate_ids(
                prompt_ids, max_new_tokens=completion_tokens, sampling=sampling, adapter=req.adapter
            )
        else:
            hf_model = model
            input_ids = torch.tensor([prompt_ids], device=model.device)
            streamer = _TokenIdStreamer()

            def _run_generate() -> None:
                try:
                    with torch.inference_mode(), hf_model.adapter_scope(req.adapter):
                        hf_model.model.generate(
                            input_ids,
                            max_new_tokens=completion_tokens,
                            streamer=streamer,
                            **_sampling_kwargs(sampling, prompt_length),
                        )
                except Exception:
                    logger.exception("/completion: generation thread failed")
                finally:
                    # Make sure consumers wake up even if generate() errors out.
                    streamer.queue.put(None)

            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()
            new_ids = _queue_ids(streamer.queue)
    except BaseException:
        _source_semaphore.release()
        raise

    async def event_stream():
        try:
            prompt_tokens = _make_token_infos(prompt_ids, prompt_spans)
            prompt_event = CompletionPromptFrame(
                prompt_length=prompt_length, tokens=prompt_tokens, sampling=_sampling_report(sampling)
            )
            yield f"data: {prompt_event.model_dump_json()}\n\n"

            all_ids = list(prompt_ids)
            position = prompt_length
            # Per-stream byte-fragment buffer. Generated ids may form a
            # multi-token UTF-8 glyph; we hold them until either the joined
            # decode is clean or the run is too long to be a real glyph
            # (>_FRAGMENT_LOOKAHEAD), then emit them as a fragment run with
            # `fragment_index`/`fragment_count` set so the client can mark
            # the chips visually. Each model token still gets its own
            # event (and thus its own position / hidden state for explain),
            # so per-position semantics are preserved.
            pending_ids: list[int] = []
            pending_positions: list[int] = []

            def _drain_pending(force_flush: bool) -> list[TokenInfo]:
                tokenizer = model.tokenizer
                emit: list[TokenInfo] = []
                while pending_ids:
                    single = tokenizer.decode([pending_ids[0]])
                    if _REPLACEMENT_CHAR not in single:
                        emit.append(
                            TokenInfo(
                                token=single,
                                token_id=pending_ids[0],
                                position=pending_positions[0],
                            )
                        )
                        pending_ids.pop(0)
                        pending_positions.pop(0)
                        continue
                    max_extend = min(_FRAGMENT_LOOKAHEAD, len(pending_ids))
                    resolved_at = 0
                    joined = single
                    for k in range(2, max_extend + 1):
                        joined = tokenizer.decode(pending_ids[:k])
                        if _REPLACEMENT_CHAR not in joined:
                            resolved_at = k
                            break
                    if resolved_at:
                        for f in range(resolved_at):
                            emit.append(
                                TokenInfo(
                                    token=joined,
                                    token_id=pending_ids[f],
                                    position=pending_positions[f],
                                    fragment_index=f,
                                    fragment_count=resolved_at,
                                )
                            )
                        del pending_ids[:resolved_at]
                        del pending_positions[:resolved_at]
                        continue
                    if not force_flush and len(pending_ids) < _FRAGMENT_LOOKAHEAD:
                        # Buffer might still resolve once the next id arrives.
                        return emit
                    if len(pending_ids) >= _FRAGMENT_LOOKAHEAD:
                        # Lookahead exhausted: give up on the head, emit it
                        # as a solo `\ufffd` and reconsider the tail.
                        emit.append(
                            TokenInfo(
                                token=single,
                                token_id=pending_ids[0],
                                position=pending_positions[0],
                            )
                        )
                        pending_ids.pop(0)
                        pending_positions.pop(0)
                        continue
                    # Stream end with an unresolved short tail: emit the
                    # rest as one fragment run; `joined` may still contain
                    # `\ufffd` but at least we don't drop tokens.
                    joined = tokenizer.decode(pending_ids)
                    k = len(pending_ids)
                    for f in range(k):
                        emit.append(
                            TokenInfo(
                                token=joined,
                                token_id=pending_ids[f],
                                position=pending_positions[f],
                                fragment_index=f,
                                fragment_count=k,
                            )
                        )
                    pending_ids.clear()
                    pending_positions.clear()
                return emit

            # Generated tokens are the assistant continuation; tag them so
            # span-driven grouping renders them as the assistant turn (only in
            # chat mode, i.e. when the prompt carried spans). The terminating
            # token is tagged `footer` so the client can drop the turn-end
            # marker without matching literal token strings.
            terminal_ids = _source_terminal_token_ids()

            def _tag_generated(token_info: TokenInfo) -> TokenInfo:
                if prompt_spans is not None:
                    token_info.role = "assistant"
                    token_info.section = "footer" if token_info.token_id in terminal_ids else "content"
                return token_info

            async for tid in new_ids:
                all_ids.append(tid)
                pending_ids.append(tid)
                pending_positions.append(position)
                position += 1
                for token_info in _drain_pending(force_flush=False):
                    yield f"data: {CompletionTokenFrame(token=_tag_generated(token_info)).model_dump_json()}\n\n"

            for token_info in _drain_pending(force_flush=True):
                yield f"data: {CompletionTokenFrame(token=_tag_generated(token_info)).model_dump_json()}\n\n"

            full_text = model.tokenizer.decode(all_ids, skip_special_tokens=False)
            yield f"data: {CompletionDoneFrame(text=full_text).model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            # On a disconnect this ends the vLLM request rather than letting it run to the end.
            aclose = getattr(new_ids, "aclose", None)
            if aclose is not None:
                await aclose()
            if thread is not None:
                # Don't block forever if the client disconnects mid-stream.
                await asyncio.get_running_loop().run_in_executor(None, thread.join, 30.0)
                if model.device.startswith("cuda"):
                    torch.cuda.empty_cache()
            _source_semaphore.release()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _gpu_report() -> list[HealthGpu]:
    """Free and total memory per visible CUDA card. Raises on a poisoned context."""
    if not torch.cuda.is_available():
        return []
    report: list[HealthGpu] = []
    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        free, total = torch.cuda.mem_get_info(device)
        report.append(
            HealthGpu(
                index=index, name=torch.cuda.get_device_name(device), free_bytes=int(free), total_bytes=int(total)
            )
        )
    return report


@app.get("/", responses={200: {"model": HealthResponse}})
async def root():
    """Configuration report. Does not touch the GPU; see ``/health`` for that."""
    return _health_body()


@app.get("/health", responses={200: {"model": HealthResponse}, 503: {"model": HealthResponse}})
async def health_check():
    """Run one token through the verbalizer; 200 only when that works.

    A ping cannot tell a serving pod from one whose vLLM engine child died or whose CUDA
    context is poisoned. A real generation can, and it takes the same path ``/describe``
    does. The reconstructor and source model are reported but not exercised.
    """
    body = _health_body()
    if nla_client is None:
        body.status = "starting"
        return JSONResponse(status_code=503, content=body.model_dump())

    started = time.monotonic()
    try:
        body.gpus = _gpu_report()
        engine = getattr(getattr(nla_client, "backend", None), "engine", None)
        if engine is not None and getattr(engine, "errored", False):
            raise RuntimeError("vLLM engine is dead")
        # A zero activation is safe: normalize_activation clamps the norm.
        await asyncio.wait_for(
            nla_client.async_generate(
                np.zeros(nla_client.cfg.d_model, dtype=np.float32),
                extract_explanation=False,
                sampling=nla_client.sampling_settings(temperature=0.0),
                max_new_tokens=1,
            ),
            HEALTH_PROBE_TIMEOUT_SECONDS,
        )
        body.probe_ms = round((time.monotonic() - started) * 1000, 1)
    except TimeoutError:
        body.status = "unhealthy"
        body.error = f"probe generation did not finish in {HEALTH_PROBE_TIMEOUT_SECONDS:g}s"
    # The point of the endpoint is to report whatever failed, including a poisoned context.
    except Exception as e:  # noqa: BLE001
        body.status = "unhealthy"
        body.error = f"{type(e).__name__}: {e}"[:500]

    return JSONResponse(status_code=200 if body.status == "ok" else 503, content=body.model_dump())


def _health_body() -> HealthResponse:
    return HealthResponse(
        status="ok",
        verbalizer_model=VERBALIZER_MODEL,
        d_model=nla_client.cfg.d_model if nla_client else None,
        verbalizer_quantization=nla_client.quantization if nla_client is not None else None,
        verbalizer_kv_cache_dtype=nla_client.kv_cache_dtype if nla_client is not None else None,
        verbalizer_cuda_graph_max_bs=nla_client.cuda_graph_max_bs if nla_client is not None else None,
        verbalizer_torch_compile=nla_client.enable_torch_compile if nla_client is not None else None,
        verbalizer_device=nla_client.device if nla_client is not None else None,
        reconstructor_available=nla_reconstructor is not None,
        reconstructor_fp8=nla_reconstructor.fp8 if nla_reconstructor is not None else None,
        reconstructor_int4=nla_reconstructor.int4 if nla_reconstructor is not None else None,
        reconstructor_device=nla_reconstructor.device if nla_reconstructor is not None else None,
        source_model=SOURCE_MODEL if source_model is not None else None,
        extraction_layer=source_model.layer_index if source_model is not None else None,
        source_truncated=source_model.truncated if source_model is not None else None,
        source_fp8=source_model.fp8 if source_model is not None else None,
        source_device=source_model.device if source_model is not None else None,
        source_adapters=source_model.adapters.names if source_model and source_model.adapters else [],
        source_adapter_gpu_slots=(source_model.adapters.gpu_slots if source_model and source_model.adapters else None),
        source_backend=SOURCE_BACKEND if source_model is not None else None,
        multilayer_verbalizer_model=MULTILAYER_VERBALIZER_MODEL if multilayer_client is not None else None,
        multilayer_layers=MULTILAYER_LAYERS if multilayer_client is not None else [],
        completion_available=source_model is not None and not source_model.truncated,
        num_cuda_devices=_num_cuda_devices(),
        max_concurrent=MAX_CONCURRENT,
        max_concurrent_explains=MAX_CONCURRENT_EXPLAINS,
        source_max_concurrent=SOURCE_MAX_CONCURRENT,
        reconstructor_max_concurrent=RECONSTRUCTOR_MAX_CONCURRENT,
        max_describe_requests=MAX_DESCRIBE_REQUESTS,
        limits=HealthLimits(
            max_input_chars=MAX_INPUT_CHARS,
            max_positions_per_request=MAX_POSITIONS_PER_REQUEST,
            max_new_tokens=MAX_NEW_TOKENS_LIMIT,
            max_describe_batch=MAX_DESCRIBE_BATCH,
            max_description_chars=MAX_DESCRIPTION_CHARS,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        ),
    )


@app.post("/describe", responses={200: {"model": DescribeResponse}})
async def describe(req: DescribeRequest):
    """Describe activation vector(s) in natural language, with optional MSE scores.

    Set stream=true to receive partial text updates as SSE events.
    Streaming events:
      - Partial: {"index": i, "text": "partial...", "done": false}
      - Final:   {"index": i, "description": "...", "mse": ..., "cosine_similarity": ...}
      - End:     [DONE]
      - Failure: {"error": "..."} as the last frame, with no [DONE]
    """
    client = _require_client()

    # Request-level fail-fast — orthogonal to the per-vector verbalizer gate
    # below. Without this, a flash crowd of /describe callers would each
    # consume HTTP connections + per-task buffers while waiting on
    # _verbalizer_semaphore, with no upper bound on the wait queue.
    if _describe_semaphore.locked():
        raise HTTPException(
            status_code=429,
            detail=(
                f"All {MAX_DESCRIBE_REQUESTS} /describe slot(s) in use. "
                f"Try again shortly. Raise NLA_MAX_DESCRIBE_REQUESTS to "
                f"permit more parallel callers."
            ),
        )

    n = len(req.activations)
    sampling = _resolve_sampling(client.recommended_sampling, req)
    logger.info(
        f"/describe: {n} vector(s), shape=({len(req.activations[0])},), "
        f"sampling={sampling}, max_tokens={req.max_new_tokens}, stream={req.stream}"
    )

    vectors = []
    for vec_data in req.activations:
        v = np.array(vec_data, dtype=np.float32)
        if v.shape[0] != client.cfg.d_model:
            raise HTTPException(
                status_code=400,
                detail=f"Vector length {v.shape[0]} != d_model {client.cfg.d_model}",
            )
        vectors.append(v)

    # Acquire the request-level slot AFTER cheap validation so 400s don't
    # consume slots, but BEFORE we either spin up streaming tasks or run
    # the non-streaming loop. For streaming, ownership of the slot
    # transfers into event_stream's finally; for non-streaming, the
    # outer try/finally below releases it.
    await _describe_semaphore.acquire()
    sema_owned_by_stream = False

    try:
        if req.stream:

            async def event_stream():
                try:
                    queue: asyncio.Queue = asyncio.Queue()
                    # Server-wide verbalizer gate — shared with /explain and any other
                    # concurrent /describe so total in-flight streams ≤ MAX_CONCURRENT.
                    verb_sema = _verbalizer_semaphore
                    batcher = (
                        _ReconstructionBatcher(nla_reconstructor, n, RECONSTRUCTION_BATCH_SIZE)
                        if nla_reconstructor is not None
                        else None
                    )

                    async def _stream_one(v: np.ndarray, idx: int):
                        # Whether we still owe the batcher a skip() if we exit
                        # before successfully handing ownership to it.
                        needs_skip = batcher is not None
                        try:
                            async with verb_sema:
                                t0 = time.perf_counter()
                                last_out: dict = {"text": ""}
                                async for out in client.async_generate_stream(
                                    v,
                                    sampling=sampling,
                                    max_new_tokens=req.max_new_tokens,
                                ):
                                    last_out = out
                                    await queue.put(
                                        DescribeProgressFrame(index=idx, text=out["text"]).model_dump_json()
                                    )
                                logger.info(f"/describe: [{idx + 1}/{n}] generated in {time.perf_counter() - t0:.2f}s")
                                description = client._extract_text(
                                    last_out,
                                    True,
                                    context=f"/describe index={idx}",
                                )
                                mse = None
                                cos = None
                                if batcher is not None:
                                    # Ownership of skip-bookkeeping transfers to
                                    # the batcher the moment we call score(): it
                                    # always either resolves the future or sets
                                    # the exception on it, and decrements the
                                    # unsubmitted counter as part of submission.
                                    needs_skip = False
                                    t0 = time.perf_counter()
                                    mse, cos = await batcher.score(description, v)
                                    logger.info(
                                        f"/describe: [{idx + 1}/{n}] scored mse={mse:.3f} cos={cos:.3f} "
                                        f"in {time.perf_counter() - t0:.2f}s (batched)"
                                    )
                                await queue.put(
                                    DescriptionResult(
                                        description=description,
                                        mse=mse,
                                        cosine_similarity=cos,
                                    ).model_dump_json()
                                )
                        except Exception:
                            # Without a frame, the loop below waits for this vector until the client times out.
                            logger.exception(f"/describe: [{idx + 1}/{n}] failed")
                            await queue.put(
                                StreamErrorFrame(error=f"NLA generation failed for vector {idx}.").model_dump_json()
                            )
                        finally:
                            if needs_skip and batcher is not None:
                                batcher.skip()

                    yield f"data: {DescribeSamplingFrame(sampling=_sampling_report(sampling)).model_dump_json()}\n\n"
                    tasks = [asyncio.create_task(_stream_one(v, i)) for i, v in enumerate(vectors)]
                    try:
                        done_count = 0
                        while done_count < n:
                            item = await queue.get()
                            yield f"data: {item}\n\n"
                            parsed = json.loads(item)
                            if "error" in parsed:
                                await _cancel_tasks(tasks)
                                return
                            if "description" in parsed:
                                done_count += 1
                        await asyncio.gather(*tasks)
                        yield "data: [DONE]\n\n"
                    finally:
                        if batcher is not None:
                            await batcher.aclose()
                finally:
                    # Always release the request-level slot, regardless of
                    # whether the stream completed cleanly, errored, or the
                    # client disconnected mid-stream (FastAPI calls
                    # generator.aclose(), which fires this finally).
                    _describe_semaphore.release()

            sema_owned_by_stream = True
            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming path
        results = []
        for i, v in enumerate(vectors):
            t0 = time.perf_counter()
            description = await client.async_generate(
                v,
                sampling=sampling,
                max_new_tokens=req.max_new_tokens,
                context=f"/describe index={i}",
            )
            logger.info(f"/describe: [{i + 1}/{n}] generated in {time.perf_counter() - t0:.2f}s")

            mse = None
            cos = None
            if nla_reconstructor is not None:
                t0 = time.perf_counter()
                mse, cos = nla_reconstructor.score(description, v)
                logger.info(
                    f"/describe: [{i + 1}/{n}] scored mse={mse:.3f} cos={cos:.3f} in {time.perf_counter() - t0:.2f}s"
                )

            results.append(
                DescriptionResult(
                    description=description,
                    mse=mse,
                    cosine_similarity=cos,
                )
            )

        return DescribeResponse(results=results, sampling=_sampling_report(sampling))
    finally:
        # Streaming path transferred ownership into event_stream's finally.
        # All other exits (validation error, non-streaming success, raised
        # exception in the non-streaming loop) release here.
        if not sema_owned_by_stream:
            _describe_semaphore.release()


@app.post("/score", responses={200: {"model": ScoreResponse}})
async def score(req: ScoreRequest):
    """Score an existing text description against the original activation vector.

    The reconstructor forward pass is blocking torch work, so we run it on
    a thread-pool executor (via run_in_executor) to keep the FastAPI event
    loop responsive — otherwise concurrent /describe streams, /health,
    etc. would all stall while a /score is in flight. Concurrency is
    capped by NLA_RECONSTRUCTOR_MAX_CONCURRENT to bound VRAM and keep the
    executor pool from drowning.
    """
    if nla_reconstructor is None:
        raise HTTPException(status_code=503, detail="NLA reconstructor not loaded")

    assert _reconstructor_semaphore is not None  # set in lifespan()
    if _reconstructor_semaphore.locked():
        raise HTTPException(
            status_code=429,
            detail=(
                f"All {RECONSTRUCTOR_MAX_CONCURRENT} /score slot(s) in use. "
                f"Try again shortly. Raise NLA_RECONSTRUCTOR_MAX_CONCURRENT "
                f"to permit more parallel callers."
            ),
        )

    logger.info(f"/score: description={req.description[:80]!r}... activation_shape=({len(req.activation)},)")

    async with _reconstructor_semaphore:
        t0 = time.perf_counter()
        v = np.array(req.activation, dtype=np.float32)
        loop = asyncio.get_running_loop()
        # `NLAReconstructor.reconstruct()` (called inside .score()) is NOT
        # decorated with @torch.no_grad / @torch.inference_mode, so under a
        # default-grad context it would build an autograd graph per call.
        # We wrap the executor body in inference_mode to (a) keep VRAM
        # bounded — no graph retained — and (b) sidestep any autograd-engine
        # thread-safety quirks now that we're invoking from a thread pool
        # rather than the event loop. Concurrency is bounded by
        # _reconstructor_semaphore above; PyTorch's default CUDA stream
        # serializes the actual GPU work, so executor parallelism mostly
        # buys us a responsive event loop, not raw throughput.
        # Bind locally so the closure captures a guaranteed-non-None
        # reference (the module-level `nla_reconstructor` could in
        # principle be cleared during shutdown).
        reconstructor = nla_reconstructor
        description = req.description

        def _blocking_score():
            with torch.inference_mode():
                return reconstructor.score(description, v)

        mse, cos = await loop.run_in_executor(None, _blocking_score)
        logger.info(f"/score: mse={mse:.3f} cos={cos:.3f} in {time.perf_counter() - t0:.2f}s")
        return ScoreResponse(mse=mse, cosine_similarity=cos)


@app.post("/compare", responses={200: {"model": CompareResponse}})
async def compare(req: CompareRequest):
    """Describe the difference between two activation vectors (a - b)."""
    if nla_client is None:
        raise HTTPException(status_code=503, detail="NLA client not loaded")

    sampling = _resolve_sampling(nla_client.recommended_sampling, req)
    logger.info(
        f"/compare: activation_a=({len(req.activation_a)},) "
        f"activation_b=({len(req.activation_b)},) "
        f"sampling={sampling}, max_tokens={req.max_new_tokens}"
    )

    a = np.array(req.activation_a, dtype=np.float32)
    b = np.array(req.activation_b, dtype=np.float32)

    if a.shape[0] != nla_client.cfg.d_model:
        raise HTTPException(
            status_code=400,
            detail=f"activation_a length {a.shape[0]} != d_model {nla_client.cfg.d_model}",
        )
    if b.shape[0] != nla_client.cfg.d_model:
        raise HTTPException(
            status_code=400,
            detail=f"activation_b length {b.shape[0]} != d_model {nla_client.cfg.d_model}",
        )

    diff = a - b
    diff_norm = float(np.linalg.norm(diff))
    logger.info(f"/compare: diff_norm={diff_norm:.2f}")

    t0 = time.perf_counter()
    description = await nla_client.async_generate(
        diff,
        sampling=sampling,
        max_new_tokens=req.max_new_tokens,
        context="/compare diff=a-b",
    )
    logger.info(f"/compare: generated in {time.perf_counter() - t0:.2f}s")

    mse = None
    cos = None
    if nla_reconstructor is not None:
        t0 = time.perf_counter()
        mse, cos = nla_reconstructor.score(description, diff)
        logger.info(f"/compare: scored mse={mse:.3f} cos={cos:.3f} in {time.perf_counter() - t0:.2f}s")

    return CompareResponse(
        description=description,
        diff_norm=diff_norm,
        mse=mse,
        cosine_similarity=cos,
        sampling=_sampling_report(sampling),
    )


def _resolve_positions(positions: list[int] | None, n_tokens: int, *, reverse: bool = False) -> list[int]:
    """Resolve position indices, supporting Python-style negative indexing."""
    if not positions:
        indices = list(range(n_tokens))
    else:
        indices = []
        for p in positions:
            idx = p if p >= 0 else n_tokens + p
            if idx < 0 or idx >= n_tokens:
                raise HTTPException(
                    status_code=400,
                    detail=f"Position {p} out of range (0..{n_tokens - 1})",
                )
            indices.append(idx)
    if reverse:
        indices.reverse()
    return indices


async def _generate_explain_result(
    tok: dict,
    idx: int,
    i: int,
    n: int,
    req: ExplainRequest,
    sampling: SamplingSettings,
    *,
    is_generated: bool = False,
    batcher: _ReconstructionBatcher | None = None,
    client: NLAClient | Verbalizer | None = None,
) -> ExplainResult:
    """Generate a single ExplainResult for a token position.

    If `batcher` is provided, defer reconstructor scoring to it so multiple
    sibling tasks can share a single batched forward pass through the
    reconstructor. Caller is responsible for skip-bookkeeping if this
    coroutine raises before reaching the batcher.score() call.
    """
    v = np.array(tok["activation"], dtype=np.float32)

    needs_skip = batcher is not None
    try:
        t0 = time.perf_counter()
        description = await (client or _require_client()).async_generate(
            v,
            sampling=sampling,
            max_new_tokens=req.max_new_tokens,
            context=f"/explain token={tok['token']!r} pos={idx}",
        )
        logger.info(
            f"/explain: [{i + 1}/{n}] token={tok['token']!r} pos={idx} generated in {time.perf_counter() - t0:.2f}s"
        )

        mse = None
        cos = None
        if batcher is not None:
            needs_skip = False
            t0 = time.perf_counter()
            mse, cos = await batcher.score(description, v)
            logger.info(
                f"/explain: [{i + 1}/{n}] scored mse={mse:.3f} cos={cos:.3f} "
                f"in {time.perf_counter() - t0:.2f}s (batched)"
            )
        elif nla_reconstructor is not None and not req.multilayer:
            t0 = time.perf_counter()
            mse, cos = nla_reconstructor.score(description, v)
            logger.info(
                f"/explain: [{i + 1}/{n}] scored mse={mse:.3f} cos={cos:.3f} in {time.perf_counter() - t0:.2f}s"
            )

        return ExplainResult(
            token=tok["token"],
            token_id=tok["token_id"],
            position=tok["position"],
            l2_norm=tok["l2_norm"],
            description=description,
            mse=mse,
            cosine_similarity=cos,
            generated=is_generated,
            fragment_index=tok.get("fragment_index", 0),
            fragment_count=tok.get("fragment_count", 1),
            role=tok.get("role"),
            section=tok.get("section"),
            channel=tok.get("channel"),
            message_index=tok.get("message_index"),
        )
    finally:
        if needs_skip and batcher is not None:
            batcher.skip()


@app.post("/explain", responses={200: {"model": ExplainResponse}})
async def explain(req: ExplainRequest):
    """Extract activations and describe them in natural language.

    If positions is omitted, all token positions are described.
    Positions use Python-style indexing (negative values count from end).
    Set stream=true to receive results as SSE events.

    Up to NLA_MAX_CONCURRENT_EXPLAINS requests run in parallel; the
    (N+1)th request gets HTTP 429 (fail-fast, no queueing). Verbalizer
    fan-out across all parallel /explains is bounded by NLA_MAX_CONCURRENT
    via a server-wide semaphore, so KV-pool occupancy stays capped.
    """
    if source_model is None:
        raise HTTPException(status_code=503, detail="Source model not loaded")
    if nla_client is None:
        raise HTTPException(status_code=503, detail="NLA client not loaded")
    assert _explain_semaphore is not None  # set in lifespan()

    # asyncio.Semaphore.locked() returns True iff the internal counter is 0,
    # i.e. no slots free. Same fail-fast contract as the legacy lock — we
    # never queue requests, just reject when the gate is full.
    if _explain_semaphore.locked():
        raise HTTPException(
            status_code=429,
            detail=(f"All {MAX_CONCURRENT_EXPLAINS} /explain slot(s) in use. Please retry."),
        )

    if req.stream:
        # Streaming path: acquire before returning the StreamingResponse and
        # release inside the generator's finally so the slot stays held for
        # the lifetime of the SSE stream. If _explain_inner raises before
        # constructing the StreamingResponse (e.g. extract returns no tokens),
        # the generator's finally never runs, so we release here. Once the
        # StreamingResponse is returned, ownership passes to the generator.
        await _explain_semaphore.acquire()
        try:
            return await _explain_inner(req)
        except BaseException:
            _explain_semaphore.release()
            raise
    else:
        async with _explain_semaphore:
            return await _explain_inner(req)


async def _explain_inner(req: ExplainRequest):
    # Bound once here rather than read from the globals below: /explain streams through nested
    # generators, and a closure can't inherit the caller's `is None` narrowing.
    model = _require_source_model()
    client = _require_multilayer_client() if req.multilayer else _require_client()
    _check_adapter(model, req.adapter)
    t_total = time.perf_counter()

    text, spans = _resolve_text_and_spans(req)
    sampling = _resolve_sampling(client.recommended_sampling, req)
    logger.info(
        f"/explain start: text_len={len(text)} text={text[:80]!r}... "
        f"messages={len(req.messages) if req.messages else 0} "
        f"positions={req.positions} reverse={req.reverse} "
        f"stream={req.stream} sampling={sampling} adapter={req.adapter} multilayer={req.multilayer} "
        f"max_new_tokens={req.max_new_tokens}"
    )

    t0 = time.perf_counter()
    async with _source_semaphore:
        if req.multilayer:
            # Startup refuses a multilayer NLA without the vLLM source.
            assert isinstance(model, VLLMSourceModel)
            tokens = await model.extract_layers(text, req.adapter, MULTILAYER_LAYERS)
        else:
            tokens = await _extract(model, text, req.adapter)
    if not tokens:
        raise HTTPException(status_code=400, detail="No tokens extracted")
    n_tokens = len(tokens)
    prompt_length = n_tokens  # no generation in explain; all tokens are from input
    # Overwrite the per-token display strings with fragment-aware decoding so
    # ExplainResult.token doesn't surface `\ufffd` for byte-split glyphs.
    # `position`/`token_id` (and the activation vector) are untouched —
    # explanations remain per-position, just with human-readable labels.
    fragments = _decode_with_fragments(model.tokenizer, [tok["token_id"] for tok in tokens])
    for i, (tok, (text_frag, fidx, fcount)) in enumerate(zip(tokens, fragments)):
        tok["token"] = text_frag
        tok["fragment_index"] = fidx
        tok["fragment_count"] = fcount
        sp = _span_at(spans, i)
        tok["role"] = sp["role"] if sp else None
        tok["section"] = sp["section"] if sp else None
        tok["channel"] = sp["channel"] if sp else None
        tok["message_index"] = sp["message_index"] if sp else None
    logger.info(f"/explain: extracted {n_tokens} tokens in {time.perf_counter() - t0:.2f}s")

    indices = _resolve_positions(req.positions, n_tokens, reverse=req.reverse)
    n = len(indices)
    # Pydantic max_length on req.positions covers explicit lists; this catches
    # the implicit "describe all positions" case for long inputs (e.g. a
    # 10k-token text with positions=None would otherwise fan out 10k streams).
    # The /explain wrapper releases the explain-gate slot on any exception
    # raised from here for both streaming and non-streaming paths.
    if n > MAX_POSITIONS_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=(
                f"resolved {n} positions from text of {n_tokens} tokens, "
                f"but max is {MAX_POSITIONS_PER_REQUEST} per request. "
                "Pass an explicit `positions` list to scope it down."
            ),
        )
    logger.info(f"/explain: describing {n} position(s)")

    if req.stream:

        async def event_stream():
            batcher: _ReconstructionBatcher | None = None
            try:
                # First event: metadata
                meta = ExplainMetaFrame(
                    layer_index=model.layer_index,
                    total=n,
                    prompt_length=prompt_length,
                    sampling=_sampling_report(sampling),
                )
                yield f"data: {meta.model_dump_json()}\n\n"

                # Multiplex streaming from all positions concurrently via a queue
                queue: asyncio.Queue = asyncio.Queue()
                # Server-wide verbalizer gate — shared across all parallel
                # /explain and /describe fan-outs so sglang's KV-pool
                # occupancy stays capped at NLA_MAX_CONCURRENT in total.
                verb_sema = _verbalizer_semaphore
                batcher = (
                    _ReconstructionBatcher(nla_reconstructor, n, RECONSTRUCTION_BATCH_SIZE)
                    if nla_reconstructor is not None and not req.multilayer
                    else None
                )

                async def _stream_one(tok: dict, idx: int, pos_i: int):
                    """Stream text for one position, then score and send final result."""
                    needs_skip = batcher is not None
                    try:
                        async with verb_sema:
                            v = np.array(tok["activation"], dtype=np.float32)
                            t0 = time.perf_counter()
                            last_out: dict = {"text": ""}
                            async for out in client.async_generate_stream(
                                v,
                                sampling=sampling,
                                max_new_tokens=req.max_new_tokens,
                            ):
                                last_out = out
                                await queue.put(
                                    ExplainProgressFrame(position=tok["position"], text=out["text"]).model_dump_json()
                                )
                            logger.info(
                                f"/explain: [{pos_i + 1}/{n}] token={tok['token']!r} pos={idx} "
                                f"generated in {time.perf_counter() - t0:.2f}s"
                            )
                            description = client._extract_text(
                                last_out,
                                True,
                                context=f"/explain token={tok['token']!r} pos={idx}",
                            )
                            mse = None
                            cos = None
                            if batcher is not None:
                                needs_skip = False
                                t0 = time.perf_counter()
                                mse, cos = await batcher.score(description, v)
                                logger.info(
                                    f"/explain: [{pos_i + 1}/{n}] scored mse={mse:.3f} cos={cos:.3f} "
                                    f"in {time.perf_counter() - t0:.2f}s (batched)"
                                )
                            await queue.put(
                                ExplainResult(
                                    token=tok["token"],
                                    token_id=tok["token_id"],
                                    position=tok["position"],
                                    l2_norm=tok["l2_norm"],
                                    description=description,
                                    mse=mse,
                                    cosine_similarity=cos,
                                    generated=idx >= prompt_length,
                                    fragment_index=tok.get("fragment_index", 0),
                                    fragment_count=tok.get("fragment_count", 1),
                                    role=tok.get("role"),
                                    section=tok.get("section"),
                                    channel=tok.get("channel"),
                                    message_index=tok.get("message_index"),
                                ).model_dump_json()
                            )
                    except Exception:
                        # Without a frame, the loop below waits for this position until the client times out.
                        logger.exception(f"/explain: [{pos_i + 1}/{n}] pos={idx} failed")
                        await queue.put(
                            StreamErrorFrame(error=f"NLA generation failed at position {idx}.").model_dump_json()
                        )
                    finally:
                        if needs_skip and batcher is not None:
                            batcher.skip()

                tasks = [asyncio.create_task(_stream_one(tokens[idx], idx, i)) for i, idx in enumerate(indices)]
                done_count = 0
                while done_count < n:
                    item = await queue.get()
                    yield f"data: {item}\n\n"
                    parsed = json.loads(item)
                    if "error" in parsed:
                        await _cancel_tasks(tasks)
                        return
                    # Check if this was a final result (has "description" key)
                    if "description" in parsed:
                        done_count += 1
                # Ensure all tasks are finished
                await asyncio.gather(*tasks)
                logger.info(f"/explain done (stream): {n} position(s) in {time.perf_counter() - t_total:.2f}s")
                yield "data: [DONE]\n\n"
            finally:
                if batcher is not None:
                    await batcher.aclose()
                # Mirrors the await _explain_semaphore.acquire() that ran
                # before this StreamingResponse was returned. Release here
                # (rather than in the outer endpoint) because the slot must
                # stay held for the entire SSE lifetime.
                assert _explain_semaphore is not None
                _explain_semaphore.release()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Non-streaming: run all positions in parallel under the server-wide
    # verbalizer gate (shared with concurrent /explain and /describe so total
    # in-flight sglang streams ≤ NLA_MAX_CONCURRENT).
    assert _verbalizer_semaphore is not None  # set in lifespan()
    verb_sema = _verbalizer_semaphore
    batcher = (
        _ReconstructionBatcher(nla_reconstructor, n, RECONSTRUCTION_BATCH_SIZE)
        if nla_reconstructor is not None and not req.multilayer
        else None
    )

    async def _limited(coro):
        async with verb_sema:
            return await coro

    tasks = [
        _limited(
            _generate_explain_result(
                tokens[idx],
                idx,
                i,
                n,
                req,
                sampling,
                is_generated=idx >= prompt_length,
                batcher=batcher,
                client=client,
            )
        )
        for i, idx in enumerate(indices)
    ]
    try:
        results = await asyncio.gather(*tasks)
    finally:
        if batcher is not None:
            await batcher.aclose()

    logger.info(f"/explain done: {n} position(s) in {time.perf_counter() - t_total:.2f}s")

    return ExplainResponse(
        layer_index=model.layer_index,
        results=list(results),
        sampling=_sampling_report(sampling),
    )


@app.post("/extract", responses={200: {"model": ExtractResponse}})
async def extract(req: ExtractRequest):
    """Extract per-token activation vectors from the source model."""
    if source_model is None:
        raise HTTPException(status_code=503, detail="Source model not loaded")
    _check_adapter(source_model, req.adapter)

    text, _ = _resolve_text_and_spans(req)
    logger.info(f"/extract: adapter={req.adapter} text={text[:80]!r}...")

    t0 = time.perf_counter()
    async with _source_semaphore:
        results = await _extract(source_model, text, req.adapter)
    logger.info(f"/extract: {len(results)} tokens in {time.perf_counter() - t0:.2f}s")

    return ExtractResponse(
        layer_index=source_model.layer_index,
        tokens=[TokenActivation(**r) for r in results],
    )


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="NLA Inference Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5009)
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Max concurrent SGLang generations (default: 24, or NLA_MAX_CONCURRENT env)",
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=None,
        help=(
            "Fraction of the GPU the verbalizer engine may occupy IN TOTAL — "
            "weights, activations, CUDA graphs and KV pool together, not the KV "
            "pool alone. The reconstructor and source models load afterwards and "
            "live outside it, so leave them room. Default: 0.38 (or "
            "NLA_MEM_FRACTION env)."
        ),
    )
    parser.add_argument(
        "--verbalizer-max-model-len",
        type=int,
        default=None,
        help=(
            "Context length the verbalizer engine sizes its KV pool against. "
            "vLLM refuses to boot unless the pool holds one request at this "
            "length, so a long-context base model (Gemma 3 at 131072) demands "
            "GiB of pool the verbalizer never uses. A prompt template plus "
            "--max-new-tokens worth of output is the real ceiling. "
            "Default: unset = the model's own maximum (or "
            "NLA_VERBALIZER_MAX_MODEL_LEN env)."
        ),
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=None,
        help="Tensor parallelism size (default: 1, or NLA_TP_SIZE env)",
    )
    parser.add_argument(
        "--truncate-source",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Truncate source model to layers 0..extraction_layer (saves VRAM, "
            "disables /completion). Use --no-truncate-source to load the full "
            "model. Default: truncate (or NLA_TRUNCATE_SOURCE env)."
        ),
    )
    parser.add_argument(
        "--fp8-verbalizer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use sglang's runtime FP8 quantization for the verbalizer "
            "(~50%% VRAM saving plus FP8 tensor-core speedup on Hopper+). "
            "Loads bf16 weights from disk first then converts on-GPU, so "
            "peak GPU usage during load is ~bf16 size — for very large "
            "models on disk in bf16, prefer a pre-quantized "
            "compressed-tensors checkpoint built with "
            "`build_compressed_tensors_verbalizer.py`. Such pre-quantized "
            "checkpoints are auto-detected by sglang from "
            "`config.json`'s `quantization_config`; no flag needed here. "
            "Auto-falls back to bf16 with a warning if the GPU is "
            "Ampere/Ada (sglang's fp8e4nv kernel needs Hopper sm_90+). "
            "Default: off (or NLA_FP8_VERBALIZER env)."
        ),
    )
    parser.add_argument(
        "--fp8-source",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use FP8 weight-only quantization for the source model via "
            "torchao (~50%% VRAM saving on kept layers). Requires the "
            "`torchao` package. Default: off (or NLA_FP8_SOURCE env)."
        ),
    )
    parser.add_argument(
        "--fp8-reconstructor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use FP8 weight-only quantization for the reconstructor backbone "
            "via torchao (~50%% VRAM saving on kept layers). value_head stays "
            "in bf16. Mutually exclusive with --int4-reconstructor. "
            "Requires the `torchao` package. Default: off "
            "(or NLA_FP8_RECONSTRUCTOR env)."
        ),
    )
    parser.add_argument(
        "--verbalizer-device",
        default=None,
        help=(
            "GPU placement for the sglang verbalizer (e.g. 'cuda', 'cuda:0', "
            "'cuda:1'). Passed to sglang as base_gpu_id. Default: cuda:0 (or "
            "NLA_VERBALIZER_DEVICE env)."
        ),
    )
    parser.add_argument(
        "--reconstructor-device",
        default=None,
        help=(
            "Device for the HF reconstructor (e.g. 'cuda', 'cuda:0', "
            "'cuda:1', 'cpu'). Default: cuda:1 on multi-GPU boxes, else "
            "cuda:0 (or NLA_RECONSTRUCTOR_DEVICE env)."
        ),
    )
    parser.add_argument(
        "--source-device",
        default=None,
        help=(
            "Device for the HF source model (e.g. 'cuda', 'cuda:0', "
            "'cuda:1', 'cpu'). Default: cuda:1 on multi-GPU boxes, else "
            "cuda:0 (or NLA_SOURCE_DEVICE env)."
        ),
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default=None,
        help=(
            "sglang KV-cache dtype, e.g. 'fp8_e5m2' or 'fp8_e4m3'. Halves "
            "KV-pool bytes-per-token vs bf16 — useful when memory-tight (e.g. "
            "27B verbalizer at high concurrency). Default: unset = model dtype "
            "(or NLA_KV_CACHE_DTYPE env)."
        ),
    )
    parser.add_argument(
        "--cuda-graph-max-bs",
        type=int,
        default=None,
        help=(
            "Max batch size for sglang CUDA-graph capture. Bump to match "
            "--max-concurrent so peak fan-out stays on the captured fast path "
            "(decode 5–15%% faster). Default: unset = sglang default (or "
            "NLA_CUDA_GRAPH_MAX_BS env)."
        ),
    )
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Ask sglang to torch.compile decode kernels. ~10–20%% decode "
            "speedup at the cost of a one-time 1–3 minute warmup at boot "
            "(~2 min for 27B, ~45 s for 7B). Set TORCHINDUCTOR_CACHE_DIR to "
            "a persistent path to amortize across restarts. "
            "Default: off (or NLA_TORCH_COMPILE env)."
        ),
    )
    parser.add_argument(
        "--int4-reconstructor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use INT4 weight-only quantization for the reconstructor backbone "
            "via torchao (~75%% VRAM saving vs bf16, ~50%% vs fp8). The int4 "
            "pack op has no CPU kernel, so the backbone transits the GPU in "
            "bf16 first — peak load memory is the full bf16 backbone. "
            "Adds ~5-15%% drift to predicted activation — acceptable for "
            "soft scoring (relative ranking) but absolute MSE values shift "
            "vs an fp8/bf16 baseline. Mutually exclusive with "
            "--fp8-reconstructor. Default: off (or NLA_INT4_RECONSTRUCTOR env)."
        ),
    )
    args = parser.parse_args()

    if args.max_concurrent is not None:
        MAX_CONCURRENT = args.max_concurrent
    if args.mem_fraction is not None:
        MEM_FRACTION = args.mem_fraction
    if args.tp_size is not None:
        TP_SIZE = args.tp_size
    if args.truncate_source is not None:
        TRUNCATE_SOURCE = args.truncate_source
    if args.fp8_verbalizer is not None:
        FP8_VERBALIZER = args.fp8_verbalizer
        VERBALIZER_QUANTIZATION = "fp8" if FP8_VERBALIZER else None
    if args.fp8_source is not None:
        FP8_SOURCE = args.fp8_source
    if args.fp8_reconstructor is not None:
        FP8_RECONSTRUCTOR = args.fp8_reconstructor
    if args.int4_reconstructor is not None:
        INT4_RECONSTRUCTOR = args.int4_reconstructor
    if args.kv_cache_dtype is not None:
        KV_CACHE_DTYPE = args.kv_cache_dtype
    if args.cuda_graph_max_bs is not None:
        CUDA_GRAPH_MAX_BS = args.cuda_graph_max_bs
    if args.verbalizer_max_model_len is not None:
        VERBALIZER_MAX_MODEL_LEN = args.verbalizer_max_model_len
    if args.torch_compile is not None:
        TORCH_COMPILE = args.torch_compile
    if args.verbalizer_device is not None:
        VERBALIZER_DEVICE = _normalize_device(args.verbalizer_device)
    if args.reconstructor_device is not None:
        RECONSTRUCTOR_DEVICE = _normalize_device(args.reconstructor_device)
    if args.source_device is not None:
        SOURCE_DEVICE = _normalize_device(args.source_device)

    if FP8_RECONSTRUCTOR and INT4_RECONSTRUCTOR:
        raise ValueError("--fp8-reconstructor and --int4-reconstructor are mutually exclusive — pick at most one.")

    os.environ.setdefault("SERVER_HOST", args.host)
    os.environ.setdefault("SERVER_PORT", str(args.port))
    uvicorn.run(app, host=args.host, port=args.port)
