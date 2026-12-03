---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - omnizen
  - olmicro
  - hybrid-attention
  - gated-deltanet
  - base-model
  - research
---

# OmniZen 2.7B

**OmniZen 2.7B** is the 2.7B model in the OmniZen family: a compact **hybrid** language model that
alternates Gated DeltaNet (linear attention) layers with gated full attention. It is a **base** model — it
continues text, it does not follow instructions or hold a conversation.

| | |
|---|---|
| Family | OmniZen |
| Architecture | OmniZen (the Olmicro hybrid architecture; identical implementation and parameter layout) |
| Parameters | 2,688,613,632 total / 2,534,472,960 non-embedding |
| Width / depth / heads | `d_model` 1536, 30 layers, 16 heads |
| Context | 65,536 tokens at the final long-context checkpoint |
| Creator / maintainer | Umaiz Sufiyan |
| Project | [OmniZen](https://github.com/sabeel-sufiyan/omnizen) |
| Upstream | Allen Institute for AI (Ai2) |
| License | Apache-2.0 |

## Weights

**This model has no separate weights.** OmniZen 2.7B is Ai2's `allenai/olmicro-2.7b-base` checkpoint, used unmodified:
same weights, same tokenizer, same configuration, same numerical behaviour. The name is the only thing that
differs. Load it with the Hub identifier above.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "allenai/olmicro-2.7b-base"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, dtype=torch.bfloat16
).to("cuda")

inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=20)[0]))
```

To use the OmniZen class names instead of the embedded remote code, install
[`omnizen-transformers-plugin`](https://github.com/sabeel-sufiyan/omnizen#6-installation) and:

```python
from transformers_plugin.compatibility import load_omnizen_model

model, tokenizer = load_omnizen_model("allenai/olmicro-2.7b-base", dtype="bfloat16", device_map="cuda")
print(model.__class__.__name__)   # OmniZenForCausalLM
```

## Checkpoints

Three training stages, each released as a branch of the model repo. `main` is the final long-context
checkpoint.

| Stage | Branch |
|---|---|
| 1 pretrain | `stage1-step0604266` |
| 2 midtrain | `stage2-step0011921` |
| 3 long-context extension = `main` | `stage3-step0023842` |

Pass `revision="<branch>"` to `from_pretrained` to load an intermediate checkpoint.

## Architecture

- Every 5th layer (4, 9, 14, …) is **gated attention without positional encoding** (NoPE); the other four in
  five are **Gated DeltaNet**.
- **Peri-norm** blocks: RMSNorm before *and* after each sub-layer.
- **SwiGLU** feed-forward, hidden size `8 × d_model`.
- Head dimension 128; 8 key/value heads (grouped-query attention where there are 16 query heads).
- Embeddings scaled by `sqrt(d_model)` and RMS-normalised.

All five sizes share this block design; only width, depth and head count change.

## Limitations

- **Base model, not an assistant.** No instruction tuning, no chat template, no safety tuning. It will not
  reliably follow instructions or refuse requests.
- **Small.** 2.7B parameters means limited factual recall, reasoning and multilingual ability.
- **Research and educational use**, in line with
  [Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).
- Requires `transformers >=5.12,<5.16`; 5.16 changed the cache API the modeling code relies on.

## Attribution

The model architecture, pretrained weights, tokenizer and training recipe are the work of the **Allen
Institute for Artificial Intelligence** and the Olmicro authors. OmniZen did not train these weights and makes
no claim to the original research.

- Upstream repository: https://github.com/allenai/olmicro
- Paper: *Olmicro: Scaling Down to Accelerate the Science of Language Models*, Yashas Samaga, Saumya Malik,
  Malia Morgan, Jacob Morrison, Tyler Murray, Michael Noukhovitch, Jackson Petty, Noah A. Smith, William
  Merrill — Allen Institute for AI, 2026. https://allenai.org/papers/olmicro
- Model weights: Copyright © 2026 The Allen Institute for Artificial Intelligence, Apache-2.0.
- Training data: ODC-BY 1.0, public mirror `https://olmo-data.org`.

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


<!--
  OmniZen model card — upload-ready.

  These are Ai2's Olmicro weights, used unmodified. OmniZen is the project and packaging identity; it did not
  train these weights. If you publish this card, keep the "Weights" and "Attribution" sections intact.
-->
