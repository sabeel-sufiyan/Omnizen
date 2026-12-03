<img src="docs/assets/omnizen-banner.png" alt="OmniZen" width="600">

# OmniZen

**OmniZen** is an open-source research and inference platform for exploring, training, resuming, evaluating,
converting and running compact **hybrid** language models — models that mix linear-attention (Gated DeltaNet) layers
with full softmax attention.

OmniZen is built on the **Olmicro** model family released by the Allen Institute for AI (Ai2). OmniZen is the
project, package and tooling identity; **Olmicro is the original model architecture and the pretrained weights**.
Nothing about the models themselves is changed here: same architecture, same weights, same tokenizer, same
configuration, same inference behaviour.

> ### Read this first
>
> - **These are base models, not instruction-tuned assistants.** They continue text. They do not follow
>   instructions, answer questions in a chat format, or refuse requests. There is no chat template.
> - **OmniZen did not train these weights.** The five checkpoints are Ai2's released Olmicro checkpoints, used
>   unmodified. OmniZen provides the branding, the tooling and the documentation around them. Credit for the
>   models, the data pipeline and the original training runs belongs to Ai2 and the Olmicro authors — see
>   [License and attribution](#16-license-and-attribution).
> - **Hugging Face model IDs are unchanged.** Loading `allenai/olmicro-1.4b-base` is the same model as
>   "OmniZen 1.4B". There is no `omnizen/*` weights repository, and this project does not create one.
> - **Two model identities exist on disk, and both work.** Checkpoints Ai2 published carry
>   `"model_type": "olmicro"`; checkpoints this project writes carry `"model_type": "omnizen"`. They are the same
>   model, and either one loads into the OmniZen classes with no tensor conversion — verified bit-for-bit against
>   real weights. See [Compatibility and verification](#18-compatibility-and-verification).

---

## 1. OmniZen

| | |
|---|---|
| Project | OmniZen |
| Repository | [`sabeel-sufiyan/omnizen`](https://github.com/sabeel-sufiyan/omnizen) |
| Upstream | [`allenai/olmicro`](https://github.com/allenai/olmicro) |
| Creator | Umaiz Sufiyan |
| License | Apache-2.0 (code and weights) |
| Python package | `omnizen` |
| Language models | 275M, 450M, 810M, 1.4B, 2.7B parameters |
| Original paper | [Olmicro: Scaling Down to Accelerate the Science of Language Models](https://allenai.org/papers/olmicro) |

## 2. Project overview

The five OmniZen models are a controlled scaling suite: the same block design at five widths and depths, released
with every intermediate checkpoint (1,707 checkpoints across the five sizes and three training stages). Because the
whole family shares one architecture and one data pipeline, it is a practical base for studying how behaviour
changes with scale at a size you can actually run.

This repository contains the code to:

- **train** any size from scratch, or resume an interrupted run;
- **run the three training stages** (pretraining, midtraining, long-context extension);
- **convert** Olmo-core training checkpoints into Hugging Face format;
- **run inference** with `transformers` or with vLLM;
- **evaluate** with the same harness the released evaluations used.

It also ships two plugins — a Hugging Face `transformers` plugin and a vLLM plugin — because the `olmicro`
architecture is not yet in either library.

## 3. The original model architecture

The architecture is Olmicro's, unchanged. It is a **hybrid** stack:

- **Layer mix.** Every 5th layer (layers 4, 9, 14, …) is **gated attention without positional encoding** (NoPE);
  the other four layers out of five are **Gated DeltaNet** (a linear-attention layer).
- **Blocks.** Every block is **peri-norm** — RMSNorm applied both before *and* after each sub-layer — with a
  **SwiGLU** feed-forward of hidden size `8 × d_model`.
- **Attention.** Head dimension 128; 8 key/value heads (grouped-query attention for the sizes with 16 query heads).
- **Embeddings.** Scaled by `sqrt(d_model)` and RMS-normalised.
- **Constant across sizes.** Only width, depth and head count change between the five sizes; the block design is
  identical.

The models are registered in Hugging Face `transformers` under the model type **`olmicro`**, with the classes
`OlmicroConfig`, `OlmicroModel` and `OlmicroForCausalLM`. Those identifiers, the module file names
(`configuration_olmicro.py`, `modeling_olmicro.py`) and the `auto_map` entries in each checkpoint are **deliberately
kept as-is**: they are the contract that makes `trust_remote_code=True` load the published checkpoints. They are
not branding and must not be renamed.

### The two identities

OmniZen is the public model identity. Ai2's checkpoints keep theirs, because changing it would stop them from
loading. Both are registered, side by side, and describe the same model:

| | OmniZen (public) | Olmicro (original) |
|---|---|---|
| `model_type` | `"omnizen"` | `"olmicro"` |
| `architectures` | `["OmniZenForCausalLM"]` | `["OlmicroForCausalLM"]` |
| Config class | `OmniZenConfig` | `OlmicroConfig` |
| Base model class | `OmniZenModel` | `OlmicroModel` |
| Causal LM class | `OmniZenForCausalLM` | `OlmicroForCausalLM` |
| `auto_map` | absent — resolved by the installed plugin | points at `configuration_olmicro` / `modeling_olmicro` |
| Used by | checkpoints this project writes | every checkpoint Ai2 published |

`OmniZenConfig` is a **subclass** of `OlmicroConfig` with a single change: `model_type`. Every field, default
and validator is inherited. `OmniZenModel` and `OmniZenForCausalLM` are subclasses of the Olmicro classes that
add **no module and no parameter**, so `state_dict()` keys are identical. That is what makes the weights portable
between the two identities without conversion.

```python
from transformers_plugin import OmniZenConfig, OmniZenForCausalLM, register

register()                                          # both identities, into the Auto* maps
config = OmniZenConfig.from_pretrained("allenai/olmicro-1.4b-base")
model = OmniZenForCausalLM.from_pretrained("allenai/olmicro-1.4b-base", config=config)
print(model.config.model_type, model.__class__.__name__)   # omnizen OmniZenForCausalLM
```

An OmniZen-native checkpoint needs `omnizen-transformers-plugin` installed, because it carries no embedded code.
An original Olmicro checkpoint needs nothing: its own `auto_map` still resolves, exactly as before.

There is **no `OmniZenTokenizer`**. The tokenizer is a stock `TokenizersBackend` reading `tokenizer.json`; a
wrapper would add a class without adding behaviour, so the project does not ship one.

## 4. The five model sizes

| OmniZen name | Parameters (total / non-embedding) | Width `d_model` | Layers | Heads | Hugging Face weights | Olmo-core checkpoints (with optimizer state) |
|---|---|---|---|---|---|---|
| OmniZen 275M | 275,493,760 / 211,268,480 | 640 | 10 | 8 | [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base) | [bucket](https://huggingface.co/buckets/allenai/olmicro-275m-base) |
| OmniZen 450M | 454,166,976 / 377,096,640 | 768 | 15 | 8 | [allenai/olmicro-450m-base](https://huggingface.co/allenai/olmicro-450m-base) | [bucket](https://huggingface.co/buckets/allenai/olmicro-450m-base) |
| OmniZen 810M | 810,354,816 / 707,594,368 | 1024 | 15 | 16 | [allenai/olmicro-810m-base](https://huggingface.co/allenai/olmicro-810m-base) | [bucket](https://huggingface.co/buckets/allenai/olmicro-810m-base) |
| OmniZen 1.4B | 1,422,110,720 / 1,293,660,160 | 1280 | 20 | 16 | [allenai/olmicro-1.4b-base](https://huggingface.co/allenai/olmicro-1.4b-base) | [bucket](https://huggingface.co/buckets/allenai/olmicro-1.4b-base) |
| OmniZen 2.7B | 2,688,613,632 / 2,534,472,960 | 1536 | 30 | 16 | [allenai/olmicro-2.7b-base](https://huggingface.co/allenai/olmicro-2.7b-base) | [bucket](https://huggingface.co/buckets/allenai/olmicro-2.7b-base) |

The OmniZen name is a display name only. In every command, config and API call, use the Hugging Face identifier in
the table. Upload-ready model cards for all five sizes are in [`model_cards/`](model_cards/).

Each model has three training stages — 1 pretraining, 2 midtraining, 3 long-context extension — and every
checkpoint is released as a branch of the model repo named `stage<k>-step<7-digit step>`. `main` is the final
long-context checkpoint. See [Checkpoint management](#11-checkpoint-management).

## 5. Features

- **One architecture, five sizes.** Same blocks from 275M to 2.7B, so results at small scale transfer.
- **Every intermediate checkpoint.** 1,707 checkpoints, in `transformers` (repo branches) and Olmo-core
  (bucket folders, with optimizer and data-loader state) formats.
- **Reproducible pretraining.** Same public data, same order, same seeds — resuming from a released checkpoint
  reproduces the logged loss step by step.
- **Hybrid attention that runs on stock kernels.** FlashAttention 2 on Ampere/Ada, 3 on Hopper, 4 on Blackwell
  when installed, PyTorch SDPA otherwise — no fork of PyTorch needed.
- **`transformers` and vLLM support** through two small bridge plugins, plus `trust_remote_code=True` with no
  install at all.
- **Checkpoint tooling.** Download from the public bucket, convert Olmo-core → Hugging Face, resume with a
  restored optimizer and data position.
- **The released evaluation harness.** `scripts/eval/` drives the same olmo-eval setup the published numbers used.
- **No credentials needed.** Training data comes from the public mirror `https://olmo-data.org`.

## 6. Installation

OmniZen requires **Python 3.12 or 3.13** (the package declares `>=3.12,<3.14`) and, for training, Linux with a
CUDA GPU.

### For training, conversion and scripts (recommended)

[uv](https://docs.astral.sh/uv/) sets up the whole training stack in `.venv`:

```bash
git clone https://github.com/sabeel-sufiyan/omnizen && cd omnizen
uv sync
```

This installs Olmo-core 2.6.0, torch 2.11, flash-linear-attention 0.5.2, liger-kernel 0.6.4, the Hugging Face
stack, and the `omnizen-transformers-plugin` workspace member.

### For inference only

You do not need this repository to run the models with `transformers`:

```bash
pip install "torch==2.11.0" "transformers>=5.12,<5.16" "flash-linear-attention==0.5.2"
```

### Optional extras

`uv sync` does not install these; add the ones you need after it.

| To | Install |
|---|---|
| run inference with vLLM | `uv pip install --python .venv/bin/python ./plugins/vllm_plugin` |
| train with FlashAttention 2 (A100 / Ampere) | `uv pip install --python .venv/bin/python flash-attn --no-build-isolation` |
| train with FlashAttention 3 (H100 / Hopper) | build from the `hopper/` directory of [flash-attention](https://github.com/Dao-AILab/flash-attention) into `.venv` |
| train with FlashAttention 4 (B200 / B300) | `uv pip install --python .venv/bin/python "flash-attn-4[cu13]==4.0.0b19" "quack-kernels==0.5.3"` |
| in-loop downstream evals (`--downstream-evals`) | `uv pip install --python .venv/bin/python ai2-olmo-eval==0.9.0` |
| log training to W&B (`--wandb-project`) | `uv pip install --python .venv/bin/python "wandb<0.29"` |

Keep `--python .venv/bin/python`: without it, `uv pip install` targets whichever environment is active in your
shell instead of `.venv`. A later plain `uv sync` removes these extras again; use `uv sync --inexact` to keep them.
vLLM and FlashAttention 4 cannot share an environment (conflicting `apache-tvm-ffi` pins) — use separate clones.

## 7. Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "allenai/olmicro-1.4b-base"          # OmniZen 1.4B
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, dtype=torch.bfloat16
).to("cuda")

inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**inputs, max_new_tokens=20)[0]))
```

From a clone of this repository, the same thing:

```bash
uv run scripts/inference/hf_generate.py allenai/olmicro-1.4b-base "The capital of France is"
```

## 8. Inference with `transformers`

Each model repo ships its own modeling code, so `trust_remote_code=True` is enough — no plugin install required.
Pass `revision=` to load any intermediate checkpoint:

```python
model = AutoModelForCausalLM.from_pretrained(
    "allenai/olmicro-810m-base",
    revision="stage1-step0100000",     # any branch: stage<k>-step<7 digits>
    trust_remote_code=True,
)
```

- **Pass `trust_remote_code=True` to the tokenizer too** — without it, the tokenizer does not resolve correctly
  for these repos.
- **`flash-linear-attention`** provides the fast Gated DeltaNet kernels. Without it the model falls back to a much
  slower pure-PyTorch path — same results, far less throughput.
- **`transformers` version range is pinned** to `>=5.12,<5.16`: 5.16 changed the cache API the modeling code uses.

To register the architecture with the `Auto*` classes instead (so plain `AutoModelForCausalLM.from_pretrained`
works without `trust_remote_code`), install the plugin:

```bash
uv pip install "omnizen-transformers-plugin @ git+https://github.com/sabeel-sufiyan/omnizen.git@main#subdirectory=plugins/transformers_plugin"
```

```python
import transformers_plugin
transformers_plugin.register()   # both identities: config + AutoModel + AutoModelForCausalLM
```

### Loading under the OmniZen classes

`transformers_plugin.compatibility` loads any checkpoint — original or OmniZen-native — into
`OmniZenForCausalLM`, without touching the weights:

```python
from transformers_plugin.compatibility import load_omnizen_model

model, tokenizer = load_omnizen_model("allenai/olmicro-1.4b-base", dtype="bfloat16", device_map="cuda")
print(model.__class__.__name__)   # OmniZenForCausalLM
```

The rest of that module:

| Function | Does |
|---|---|
| `load_omnizen_model(source)` | `(model, tokenizer)` with the OmniZen classes, weights read from `source` unchanged |
| `load_omnizen_config(source)` | the checkpoint's config as an `OmniZenConfig`, from either identity |
| `as_omnizen_config(config)` / `as_original_config(config)` | convert between identities in memory |
| `config_identity(x)` | `"olmicro"`, `"omnizen"`, or `None` |
| `write_omnizen_config(dir)` | rewrite a local checkpoint's `config.json` to OmniZen; backs the original up as `config.json.olmicro` |

`write_omnizen_config` touches `config.json` only. Weights, tokenizer files and every other file are left alone.

Full details: [`docs/inference.md`](docs/inference.md).

## 9. Inference with vLLM

The vLLM plugin is a standalone package (it is not part of `uv sync`, because it needs vLLM itself):

```bash
# into this repository's environment
uv pip install --python .venv/bin/python ./plugins/vllm_plugin

# or into another environment: install both plugins at the same ref
pip install "omnizen-vllm-plugin @ git+https://github.com/sabeel-sufiyan/omnizen.git@main#subdirectory=plugins/vllm_plugin" \
            "omnizen-transformers-plugin @ git+https://github.com/sabeel-sufiyan/omnizen.git@main#subdirectory=plugins/transformers_plugin"
```

```python
from vllm import LLM, SamplingParams

llm = LLM("allenai/olmicro-1.4b-base", revision="main", tokenizer_revision="main",
          dtype="bfloat16", mamba_ssm_cache_dtype="float32")
print(llm.generate(["The capital of France is"], SamplingParams(max_tokens=20))[0].outputs[0].text)
```

Or serve it:

```bash
vllm serve allenai/olmicro-1.4b-base --revision main --dtype bfloat16 --mamba-ssm-cache-dtype float32
```

`mamba_ssm_cache_dtype="float32"` matters for output quality — it is what the released evaluations used. Full
details: [`docs/inference.md`](docs/inference.md) and [`plugins/vllm_plugin`](plugins/vllm_plugin).

## 10. Training

`scripts/train/` has one script per stage. With default flags they rebuild the configuration each released run was
launched with.

| Stage | Script | Starts from | Data | Length |
|---|---|---|---|---|
| 1 pretrain | `pretrain.py` | random init | OLMo-mix-0925, 950 files | 100× Chinchilla (2,000 tokens per non-embedding parameter) |
| 2 midtrain | `midtrain.py` | stage 1 final, weights only | 61-source mixture | 100B tokens |
| 3 long-context extension | `long_context.py` | stage 2 final, weights only | 1,000 long-document files, 65,536-token sequences | 100B tokens |

```bash
# Stage 1 from scratch
torchrun --nproc-per-node 8 scripts/train/pretrain.py --size 275m --save-folder runs/275m-stage1

# Stage 2 from the released stage-1 final checkpoint
uv run scripts/download_checkpoint.py --size 275m --stage 1 --step final --out ckpts/275m-stage1-final
torchrun --nproc-per-node 8 scripts/train/midtrain.py --size 275m \
    --save-folder runs/275m-stage2 --load-path ckpts/275m-stage1-final

# Stage 3 from the stage-2 final checkpoint
uv run scripts/download_checkpoint.py --size 275m --stage 2 --step final --out ckpts/275m-stage2-final
torchrun --nproc-per-node 8 scripts/train/long_context.py --size 275m \
    --save-folder runs/275m-stage3 --load-path ckpts/275m-stage2-final

# Ten-step smoke test, no in-loop evals
torchrun --nproc-per-node 8 scripts/train/pretrain.py --size 275m --save-folder /tmp/smoke --no-evals \
    '--trainer.hard_stop={value: 10, unit: steps}'
```

- `--load-path` loads **weights only**: stages 2 and 3 start at step 0 with a fresh optimizer, as the original
  runs did.
- `--dry-run` prints the full config as JSON without touching a GPU or the data.
- Any config field can be overridden with a dotted flag, e.g. `--train_module.rank_microbatch_size=16384`.
- Seeds and hyperparameters live in `src/omnizen/recipes.py`; the model config in `src/omnizen/model.py`; the
  data config in `src/omnizen/data.py`.
- Training data is read from the public mirror `https://olmo-data.org` (ODC-BY 1.0), for research and educational
  use under [Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).

Full details, including resuming and per-GPU batch arithmetic: [`docs/training.md`](docs/training.md).

## 11. Checkpoint management

Every checkpoint is released twice: as a **branch** of the model repo (Hugging Face format) and as a **folder** of
the bucket (Olmo-core format, including optimizer state).

- Branches: `stage<k>-step<7-digit step>`. Steps restart at 0 for each stage. `main` = final long-context
  checkpoint.
- Bucket paths: `stage<k>/checkpoints/step<7-digit step>/`, containing `config.json`, `model_and_optim/`,
  `train/rank*.pt` and `data_paths.txt`. Each directory has a `SHA256SUMS` — verify a download with
  `sha256sum -c SHA256SUMS` inside it.

```bash
# Download an Olmo-core checkpoint (weights + optimizer + data-loader state)
uv run scripts/download_checkpoint.py --size 275m --stage 1 --step final --out ckpts/275m-stage1-final

# Convert an Olmo-core checkpoint into a transformers model directory
uv run scripts/convert/convert_olmo_core_to_hf.py ckpts/275m-stage1-final hf/275m-stage1-final

# Resume an interrupted run: re-run the same command (it continues from the latest checkpoint in
# --save-folder). To continue from a released checkpoint, use --resume with a new --save-folder:
uv run scripts/download_checkpoint.py --size 275m --stage 1 --step 100000 --out ckpts/275m-stage1-step100000
torchrun --nproc-per-node 8 scripts/train/pretrain.py --size 275m \
    --save-folder runs/275m-stage1-from-100k --resume ckpts/275m-stage1-step100000
```

`--resume` restores weights, optimizer, step and data position. A folder that already has checkpoints takes
precedence over `--resume`.

Stage finals:

| Size | Pretrain (stage 1) | Midtrain (stage 2) | Long-context (stage 3) = `main` |
|---|---|---|---|
| 275M | `stage1-step0161186` | `stage2-step0038147` | `stage3-step0047684` |
| 450M | `stage1-step0179814` | `stage2-step0038147` | `stage3-step0047684` |
| 810M | `stage1-step0269926` | `stage2-step0023842` | `stage3-step0023842` |
| 1.4B | `stage1-step0308433` | `stage2-step0011921` | `stage3-step0023842` |
| 2.7B | `stage1-step0604266` | `stage2-step0011921` | `stage3-step0023842` |

Checkpoint cadence: every 1,000 steps in stages 1 and 2, every 5,000 steps in stage 3, plus each stage's final
step. Stage 1 includes the step-0 initialization. Full details: [`docs/checkpoints.md`](docs/checkpoints.md).

## 12. Evaluation

`scripts/eval/olmo_eval/run.py` sets up [olmo-eval](https://github.com/allenai/olmo-eval) in its own environment
and runs the released evaluation template — you need none of the training extras for it.

```bash
# Default bundles: qa_likelihood, qa_generation, math
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base

# Long-context bundles on the stage-3 final checkpoint
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage3-step0023842 --bundles ruler helmet

# Single tasks, first 50 instances each
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base --limit 50

# Print the olmo-eval commands without running them
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base --bundles code --dry-run
```

The runner clones olmo-eval at each bundle's pinned commit into `~/.cache/omnizen/olmo-eval/<commit>`
(`--olmo-eval-dir` overrides this). Settings that move the numbers, and what was tested upstream, are documented
in [`docs/evaluation.md`](docs/evaluation.md). Published scores are Ai2's; this project does not publish new
benchmarks and does not re-report numbers it has not measured.

## 13. Project structure

```
src/omnizen/        training recipes (per size × stage), model and data configs, checkpoint helpers
  data_lists/       the exact pretraining file list and midtraining mixture
scripts/train/      pretrain.py, midtrain.py, long_context.py (torchrun; --dry-run prints the config)
scripts/eval/       the olmo-eval template the released evaluations used
scripts/inference/  transformers and vLLM generation
scripts/convert/    Olmo-core -> transformers checkpoint conversion (--identity olmicro|omnizen)
scripts/verify/     compatibility test: original checkpoint -> OmniZen classes, with output parity
plugins/
  transformers_plugin/   HF config + modeling + weight converter, both model identities, and the
                         compatibility layer (configuration_omnizen.py, modeling_omnizen.py, compatibility.py)
  vllm_plugin/           vLLM general plugin that registers both architecture names
model_cards/        upload-ready model cards, one per size, plus an index
docs/               checkpoints, training, evaluation, inference
```

## 14. Hardware requirements

**Inference.** A CUDA GPU is strongly recommended. In bf16, the weights alone are roughly:

| Model | Weights (bf16, approx.) |
|---|---|
| OmniZen 275M | 0.55 GB |
| OmniZen 450M | 0.9 GB |
| OmniZen 810M | 1.6 GB |
| OmniZen 1.4B | 2.8 GB |
| OmniZen 2.7B | 5.4 GB |

These are arithmetic from the parameter counts, not measurements — add KV/state cache and activations on top,
which grow with context length. The Gated DeltaNet layers keep a recurrent state instead of a growing KV cache,
so long-context memory is far below a pure-attention model of the same size.

**Training.** The scripts default to 8 GPUs. Any GPU count works as long as it divides the instances per batch
(global batch / sequence length: 320, 512, 640 or 1,024 in stages 1–2; 32 or 64 in stage 3), and the per-GPU
share divides into microbatches of `rank_microbatch_size` tokens. Lower the microbatch to fit memory. The 1.4B
long-context recipe splits each sequence over 4 GPUs (Ulysses context parallelism) and therefore needs a multiple
of 4 GPUs. Pretraining stage 1 is the expensive one: 100× Chinchilla on a 24 TB corpus.

**Attention kernels.** `--attn-backend auto` picks FlashAttention 2 on sm80 (A100), 3 on sm90 (H100) or 4 on
sm100 (B200/B300) when that kernel is installed, and PyTorch SDPA otherwise. The kernel changes numerics, never
the model or the data. `--dry-run` needs no GPU at all.

Upstream does not publish a minimum VRAM figure per size for training, so none is stated here.

## 15. Limitations

- **Base models, not assistants.** No instruction tuning, no chat template, no RLHF. They will not reliably follow
  instructions or refuse requests. Do not deploy them as a chatbot without tuning.
- **Small.** 275M–2.7B is small by current standards: expect weak factual recall, weak reasoning and limited
  multilingual ability relative to frontier models.
- **Research and educational use.** Per Ai2's Responsible Use Guidelines, these models are intended for research
  and educational purposes. Evaluate fitness for your use case before deploying.
- **Plugins are bridges.** `olmicro` is not yet in `transformers` or vLLM; once upstream support lands, the
  plugin class names may change.
- **Version pins are narrow.** `transformers` is pinned to `>=5.12,<5.16` because 5.16 changed the cache API;
  Olmo-core 2.6.0 and torch 2.11 are pinned to the stack the recipes were validated on.
- **Some upstream checks are not in this tree.** The verification scripts behind the reproducibility claims live
  on upstream's `testing` branch, not here.
- **No new benchmarks.** No benchmark numbers are published by this project.

## 16. License and attribution

**Code:** Apache License 2.0 — see [LICENSE](LICENSE).
**Models:** the Olmicro weights are licensed Apache 2.0 by Ai2.
**Third-party components:** listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), with their original
copyright notices intact.

### Upstream attribution

OmniZen is a rebranded and reorganised distribution of **`allenai/olmicro`**
(https://github.com/allenai/olmicro), Copyright © 2026 The Allen Institute for Artificial Intelligence, licensed
under Apache-2.0. The original copyright ownership is unchanged and is not transferred to this project.

- Architecture, pretrained weights, tokenizer, model configuration, training recipes and evaluation setup: Ai2.
- Upstream paper: *Olmicro: Scaling Down to Accelerate the Science of Language Models*, Yashas Samaga, Saumya
  Malik, Malia Morgan, Jacob Morrison, Tyler Murray, Michael Noukhovitch, Jackson Petty, Noah A. Smith and
  William Merrill — Allen Institute for AI, 2026. https://allenai.org/papers/olmicro
- Training data: ODC-BY 1.0, read from `https://olmo-data.org`.

The `testing` branch of the upstream repository holds the checks behind the reproducibility statements
(configs, data fingerprints, initialization, loss, conversion parity) and the provenance of every run.

### What changed in this fork

Branding, package name (`olmicro` → `omnizen`), distribution names, documentation and the project files. The
model architecture files, the `olmicro` model type, the class names and the Hugging Face model IDs are
deliberately untouched. See [CHANGELOG.md](CHANGELOG.md).

If you use these models or this code in research, **please cite the original Olmicro paper** — see
[CITATION.cff](CITATION.cff).

## 17. Creator credits

- **OmniZen** — created by **Umaiz Sufiyan** (https://github.com/sabeel-sufiyan).
- **Olmicro models and original code** — the Allen Institute for AI (Ai2) and the Olmicro authors named in
  [AUTHORS.md](AUTHORS.md).

```bibtex
@techreport{samaga2026olmicro,
  title       = {{Olmicro}: Scaling Down to Accelerate the Science of Language Models},
  author      = {Yashas Samaga and Saumya Malik and Malia Morgan and Jacob Morrison and Tyler Murray and Michael Noukhovitch and Jackson Petty and Noah A. Smith and William Merrill},
  institution = {Allen Institute for AI},
  year        = {2026},
  month       = nov,
  url         = {https://allenai.org/papers/olmicro}
}
```

## 18. Compatibility and verification

The compatibility claim is measured, not asserted. `scripts/verify/check_omnizen_compatibility.py` loads a real
published checkpoint into the OmniZen classes and compares the output against the original implementation:

```bash
uv run scripts/verify/check_omnizen_compatibility.py --repo allenai/olmicro-275m-base
```

It runs eight checks and prints PASS, FAIL or SKIP for each, exiting non-zero if anything fails:

1. load the original Olmicro configuration
2. instantiate the OmniZen public model class, and assert every config field except the identity is identical
3. read the checkpoint's tensor layout
4. verify every expected parameter is present and load it — no missing keys, no unexpected keys, no shape mismatch
5. run a forward pass and a greedy generation
6. compare against `OlmicroForCausalLM` with the same weights, inputs and settings
7. verify the tokenizer (vocabulary fits the embedding table, encode/decode round-trips exactly)
8. verify the `transformers` integration, and vLLM where it is installed

Result against `allenai/olmicro-275m-base` (`transformers` 5.15.1, `torch` 2.11.0+cpu):

| Check | Result |
|---|---|
| 192 expected tensors | all 192 copied in, no missing, no unexpected, no shape mismatch; 1 tied key satisfied by the embedding |
| Logits vs `OlmicroForCausalLM` | **bit-identical**, `max|diff| = 0` |
| Greedy generation vs `OlmicroForCausalLM` | **identical token ids** |
| Tokenizer | 100,278 tokens, within `vocab_size` 100,352 (74 padded rows); round-trip exact |
| vLLM | SKIP — needs a CUDA vLLM build; the plugin registers both architecture names for it |

The 74-token gap is upstream's design: `vocab_size` is rounded up to a multiple of 128 for the embedding
matrix, so the tokenizer is *smaller* than the embedding table. Any check should test "fits inside", not
"equals".

**What this does and does not prove.** It proves that original weights load into the OmniZen classes unchanged
and produce identical output, on CPU, for one size. It does not prove GPU numerics or vLLM serving; those need
the CUDA kernels and are marked NOT TESTED above. It also does not test the 450M–2.7B sizes: they use the same
code path and the same config fields, but only 275M was executed.

---

**[Paper](https://allenai.org/papers/olmicro) · [Models](https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1) · [Evaluations](https://huggingface.co/buckets/allenai/olmicro-evaluations) · [Upstream repository](https://github.com/allenai/olmicro)**
