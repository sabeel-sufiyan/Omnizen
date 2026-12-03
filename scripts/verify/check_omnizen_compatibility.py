#!/usr/bin/env python3
# Copyright 2026 Umaiz Sufiyan (OmniZen project).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""End-to-end compatibility check: an original Olmicro checkpoint must load into the OmniZen classes.

This is the automated test behind the compatibility claim in the README. It does not trust the claim, it
measures it:

1. Load an original Olmicro configuration.
2. Instantiate the OmniZen public model class from it.
3. Load the original checkpoint's weights into that instance.
4. Verify every expected parameter is loaded (and nothing unexpected appears).
5. Run a small inference (forward pass and greedy generation).
6. Compare outputs against the original implementation, with identical inputs and settings.
7. Verify tokenizer compatibility.
8. Verify the transformers integration, and vLLM where it is installed.

Every check prints PASS, FAIL or SKIP with a reason, and the script exits non-zero if anything FAILs. A SKIP
is never reported as a pass: a check that cannot run in this environment says so and says why.

Usage (CPU is enough; a GPU is faster):

    python scripts/verify/check_omnizen_compatibility.py
    python scripts/verify/check_omnizen_compatibility.py --repo allenai/olmicro-275m-base --revision main
    python scripts/verify/check_omnizen_compatibility.py --local-dir /path/to/a/checkpoint

Requires: ``omnizen-transformers-plugin`` (or this repo's ``plugins/transformers_plugin/src`` on ``PYTHONPATH``)
and ``transformers`` in the declared range. The checkpoint is downloaded with ``huggingface_hub``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

RESULTS: list[tuple[str, str, str]] = []  # (status, name, detail)


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def check(name: str):
    """Decorator: run a check function, recording PASS/FAIL/SKIP instead of raising."""

    def wrap(fn):
        def run(*args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except SkipCheck as exc:
                record("SKIP", name, str(exc))
                return None
            except Exception as exc:  # noqa: BLE001 - a failing check must not abort the suite
                record("FAIL", name, f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                return None
            if isinstance(result, tuple):
                detail, value = result
                record("PASS", name, detail)
                return value
            record("PASS", name, result or "")
            return result

        return run

    return wrap


class SkipCheck(Exception):
    """Raised by a check that cannot run in this environment."""


@dataclass
class Ctx:
    repo: str
    revision: str | None
    local_dir: Path | None
    device: str
    snapshot: Path | None = None
    config_original: object = None
    config_omnizen: object = None
    state_dict: dict = field(default_factory=dict)
    model_omnizen: object = None
    model_original: object = None
    tokenizer: object = None
    input_ids: object = None


# ---------------------------------------------------------------------------------------------
# 1. Original configuration
# ---------------------------------------------------------------------------------------------


@check("1. load the original Olmicro configuration")
def step1_config(ctx: Ctx):
    from transformers import AutoConfig

    import transformers_plugin

    transformers_plugin.register_config()
    cfg = AutoConfig.from_pretrained(ctx.repo, revision=ctx.revision)
    model_type = getattr(cfg, "model_type", None)
    if model_type != "olmicro":
        raise AssertionError(f"expected model_type 'olmicro', got {model_type!r}")
    ctx.config_original = cfg
    return f"model_type={model_type}, class={cfg.__class__.__name__}, layers={cfg.num_hidden_layers}"


# ---------------------------------------------------------------------------------------------
# 2. OmniZen public class
# ---------------------------------------------------------------------------------------------


@check("2. instantiate the OmniZen public model class")
def step2_instantiate(ctx: Ctx):
    import torch

    import transformers_plugin
    from transformers_plugin.compatibility import as_omnizen_config

    transformers_plugin.register()
    cfg = as_omnizen_config(ctx.config_original)
    if cfg.model_type != "omnizen":
        raise AssertionError(f"expected model_type 'omnizen', got {cfg.model_type!r}")

    # The field-by-field comparison is the real assertion: the identity may differ, nothing else may.
    a = {k: v for k, v in ctx.config_original.to_dict().items() if k not in ("model_type", "architectures", "auto_map", "_name_or_path")}
    b = {k: v for k, v in cfg.to_dict().items() if k not in ("model_type", "architectures", "auto_map", "_name_or_path")}
    if a != b:
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        raise AssertionError(f"config fields differ between identities: {diff}")

    ctx.config_omnizen = cfg
    from transformers_plugin import OmniZenForCausalLM

    # bfloat16: the released dtype, and half the memory of float32.
    model = OmniZenForCausalLM._from_config(cfg, dtype=torch.bfloat16)
    if model.__class__ is not OmniZenForCausalLM:
        raise AssertionError(f"instantiated {model.__class__.__name__}, expected OmniZenForCausalLM")
    ctx.model_omnizen = model
    n = sum(p.numel() for p in model.parameters())
    dt = {p.dtype for p in model.parameters()}
    return f"OmniZenForCausalLM, {n:,} parameters {sorted(str(d) for d in dt)}, {len(a)} config fields identical to the original"


# ---------------------------------------------------------------------------------------------
# 3. Original weights
# ---------------------------------------------------------------------------------------------


def read_safetensors_header(path: Path) -> dict[str, tuple[int, ...]]:
    """Keys and shapes from a safetensors file, without mmapping the tensor data.

    The format is an 8-byte little-endian header length followed by a JSON header, so the layout can be
    read from the first few kilobytes. That keeps this check cheap on a memory-constrained machine.
    """
    with path.open("rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len))
    return {
        name: tuple(meta["shape"])
        for name, meta in header.items()
        if name != "__metadata__"
    }


@check("3. load the original checkpoint weights")
def step3_load_weights(ctx: Ctx):
    weights = ctx.snapshot / "model.safetensors"
    if not weights.is_file():
        raise SkipCheck(f"no model.safetensors in {ctx.snapshot}")
    shapes = read_safetensors_header(weights)
    ctx.state_dict = shapes
    n = sum(1 for _ in shapes)
    return f"{n} tensors described in {weights.name} ({weights.stat().st_size:,} bytes)"


# ---------------------------------------------------------------------------------------------
# 4. Parameter coverage
# ---------------------------------------------------------------------------------------------


@check("4. verify every expected parameter is loaded")
def step4_parameter_coverage(ctx: Ctx):
    from safetensors.torch import load_file

    model = ctx.model_omnizen
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    in_file = ctx.state_dict

    # lm_head is tied to the embedding matrix; the published checkpoint may omit it.
    tied = getattr(model, "_tied_weights_keys", None) or {}
    tied_keys = set(tied) if isinstance(tied, (set, list)) else set(tied.keys())

    missing = [k for k in expected if k not in in_file and k not in tied_keys]
    unexpected = [k for k in in_file if k not in expected]
    if missing:
        raise AssertionError(f"{len(missing)} expected tensors missing from the checkpoint: {missing[:8]}")
    if unexpected:
        raise AssertionError(f"{len(unexpected)} unexpected tensors in the checkpoint: {unexpected[:8]}")
    shape_mismatch = [k for k in in_file if k in expected and in_file[k] != expected[k]]
    if shape_mismatch:
        raise AssertionError(f"{len(shape_mismatch)} shape mismatches: {shape_mismatch[:8]}")

    # Now actually load the weights, one tensor at a time. Copying straight from the file into the model's
    # own parameters keeps peak memory at one model plus one tensor, instead of a second full copy.
    from safetensors import safe_open

    target = model.state_dict()
    loaded = 0
    with safe_open(str(ctx.snapshot / "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            if key not in target:
                continue  # already reported as unexpected above
            tensor = f.get_tensor(key)
            if tuple(tensor.shape) != tuple(target[key].shape):
                raise AssertionError(f"shape mismatch while loading {key}")
            target[key].copy_(tensor)
            loaded += 1
            del tensor
    gc.collect()
    if loaded == 0:
        raise AssertionError("no tensors were loaded into the model")

    tied_note = f", {len(tied_keys)} tied key(s) satisfied by the embedding" if tied_keys else ""
    return (
        f"{len(expected)} expected tensors, {loaded} copied in from the checkpoint, "
        f"no missing, no unexpected, no shape mismatch{tied_note}"
    )


# ---------------------------------------------------------------------------------------------
# 5. Inference
# ---------------------------------------------------------------------------------------------


@check("5. run a small inference")
def step5_inference(ctx: Ctx):
    import torch

    model = ctx.model_omnizen.eval()
    ctx.input_ids = torch.tensor([[100, 1000, 2000, 3000, 4000]], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ctx.input_ids)
        gen = model.generate(ctx.input_ids, max_new_tokens=5, do_sample=False, use_cache=True)
    if not torch.isfinite(out.logits).all():
        raise AssertionError("logits contain non-finite values")
    return (
        f"logits {tuple(out.logits.shape)}, finite; "
        f"greedy continuation {gen[0, ctx.input_ids.shape[1]:].tolist()}"
    )


# ---------------------------------------------------------------------------------------------
# 6. Output parity with the original implementation
# ---------------------------------------------------------------------------------------------


@check("6. compare outputs against the original implementation")
def step6_parity(ctx: Ctx):
    import torch
    from transformers_plugin import OlmicroForCausalLM
    from transformers_plugin.compatibility import as_original_config

    # Same weights, same config fields, same dtype, same device — only the class differs.
    baseline = OlmicroForCausalLM._from_config(
        as_original_config(ctx.config_omnizen), dtype=torch.bfloat16
    ).eval()
    # Same weight values as the OmniZen instance — this isolates the comparison to the implementation.
    target = baseline.state_dict()
    for key, tensor in ctx.model_omnizen.state_dict().items():
        if key in target:
            target[key].copy_(tensor)
    del target
    gc.collect()
    ctx.model_original = baseline

    details = []
    with torch.no_grad():
        lo = baseline(input_ids=ctx.input_ids).logits
        lz = ctx.model_omnizen.eval()(input_ids=ctx.input_ids).logits
    identical = torch.equal(lo, lz)
    max_diff = (lo.float() - lz.float()).abs().max().item()
    details.append(f"logits bit-identical={identical}, max|diff|={max_diff:g}")
    if not identical and max_diff > 1e-6:
        raise AssertionError(f"logits differ by {max_diff:g}, above the 1e-6 tolerance")
    del lo, lz

    go = baseline.generate(ctx.input_ids, max_new_tokens=5, do_sample=False, use_cache=True)
    gz = ctx.model_omnizen.generate(ctx.input_ids, max_new_tokens=5, do_sample=False, use_cache=True)
    same_tokens = torch.equal(go, gz)
    details.append(f"greedy tokens identical={same_tokens} ({gz[0, ctx.input_ids.shape[1]:].tolist()})")
    if not same_tokens:
        raise AssertionError(f"greedy generations differ: {go.tolist()} vs {gz.tolist()}")

    del baseline
    ctx.model_original = None
    return "; ".join(details)


# ---------------------------------------------------------------------------------------------
# 7. Tokenizer
# ---------------------------------------------------------------------------------------------


@check("7. verify tokenizer compatibility")
def step7_tokenizer(ctx: Ctx):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ctx.repo, revision=ctx.revision)
    ctx.tokenizer = tok
    vocab = ctx.config_omnizen.vocab_size
    # The embedding matrix is padded: vocab_size is rounded up (100,352 = 784 x 128) above the tokenizer's
    # real vocabulary (100,278). That is upstream's design, so the check is "fits inside", not "equals".
    if len(tok) > vocab:
        raise AssertionError(f"tokenizer has {len(tok)} entries, more than config.vocab_size {vocab}")

    text = "The capital of France is Paris. 2024 was a year.\n\tIndented."
    ids = tok(text)["input_ids"]
    if max(ids) >= vocab:
        raise AssertionError(f"token id {max(ids)} is outside the embedding table (vocab_size {vocab})")
    if tok.decode(ids) != text:
        raise AssertionError(f"encode/decode round-trip changed the text: {tok.decode(ids)!r}")
    return (
        f"{tok.__class__.__name__}, {len(tok)} tokens <= vocab_size {vocab} "
        f"({vocab - len(tok)} padded rows), round-trip exact"
    )


# ---------------------------------------------------------------------------------------------
# 8. Integration
# ---------------------------------------------------------------------------------------------


@check("8a. transformers integration (AutoModel from a Hub id)")
def step8a_transformers(ctx: Ctx):
    import torch
    from transformers import AutoModelForCausalLM

    from transformers_plugin import OmniZenConfig, OmniZenForCausalLM
    from transformers_plugin.compatibility import load_omnizen_config

    cfg = load_omnizen_config(ctx.repo, revision=ctx.revision)
    if cfg.model_type != "omnizen":
        raise AssertionError(f"load_omnizen_config returned model_type {cfg.model_type!r}")

    # Resolve the class the loader would pick, without a second full weight download.
    resolved = AutoModelForCausalLM._model_mapping[cfg.__class__]
    if resolved is not OmniZenForCausalLM:
        raise AssertionError(f"AutoModelForCausalLM resolves to {resolved!r}, expected OmniZenForCausalLM")

    # And the Auto path end to end, on a small config of the same shape.
    tiny = OmniZenConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32,
        max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=None,
    )
    model = AutoModelForCausalLM.from_config(tiny, dtype=torch.bfloat16)
    if model.__class__ is not OmniZenForCausalLM:
        raise AssertionError(f"from_config built {model.__class__.__name__}")
    del model
    return "AutoConfig/AutoModelForCausalLM resolve the omnizen identity; from_config builds OmniZenForCausalLM"


@check("8b. vLLM integration")
def step8b_vllm(ctx: Ctx):
    try:
        import vllm  # noqa: F401
    except ImportError as exc:
        raise SkipCheck(
            f"vLLM is not installed here ({exc}); the plugin maps both 'OlmicroForCausalLM' and "
            "'OmniZenForCausalLM' to the same vLLM model class, but that path needs a CUDA vLLM build"
        )

    from vllm import ModelRegistry

    import vllm_plugin

    vllm_plugin.register()
    archs = set(ModelRegistry.get_supported_archs())
    for arch in ("OlmicroForCausalLM", "OmniZenForCausalLM"):
        if arch not in archs:
            raise AssertionError(f"{arch} not registered with vLLM")
    return "both architecture names registered with vLLM"


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def materialize(ctx: Ctx) -> None:
    if ctx.local_dir is not None:
        ctx.snapshot = ctx.local_dir
        return
    from huggingface_hub import snapshot_download

    ctx.snapshot = Path(snapshot_download(ctx.repo, revision=ctx.revision))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="allenai/olmicro-275m-base", help="original Olmicro checkpoint on the Hub")
    ap.add_argument("--revision", default="main", help="branch/tag/commit (default: main)")
    ap.add_argument("--local-dir", type=Path, default=None, help="use a local checkpoint directory instead of the Hub")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (default: cpu)")
    args = ap.parse_args()

    ctx = Ctx(repo=args.repo, revision=args.revision, local_dir=args.local_dir, device=args.device)

    print(f"OmniZen compatibility check\n  source: {args.local_dir or args.repo}@{args.revision}\n")

    import torch
    import transformers

    # A 275M model in bf16 is ~550 MB and two instances are alive at peak; keep the CPU arena small.
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    print(f"  transformers {transformers.__version__}, torch {torch.__version__}\n")

    print("Preparing the checkpoint ...")
    materialize(ctx)
    print(f"  at {ctx.snapshot}\n")

    print("Checks:")
    step1_config(ctx)
    step2_instantiate(ctx)
    step3_load_weights(ctx)
    step4_parameter_coverage(ctx)
    step5_inference(ctx)
    step6_parity(ctx)
    step7_tokenizer(ctx)
    step8a_transformers(ctx)
    step8b_vllm(ctx)

    passed = sum(1 for s, _, _ in RESULTS if s == "PASS")
    failed = sum(1 for s, _, _ in RESULTS if s == "FAIL")
    skipped = sum(1 for s, _, _ in RESULTS if s == "SKIP")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    if skipped:
        print("\nSkipped (NOT verified — do not read these as passing):")
        for status, name, detail in RESULTS:
            if status == "SKIP":
                print(f"  - {name}: {detail}")

    if failed:
        print("\nRESULT: FAIL")
        return 1
    if skipped:
        print("\nRESULT: PASS on every check that could run; see the skipped list above.")
        return 0
    print("\nRESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
