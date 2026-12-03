First OmniZen release. A rebrand and repackaging of `allenai/olmicro` — no
weights, tokenizer, configuration or training recipe changed.

## Highlights
- OmniZen public model identity: `OmniZenConfig`, `OmniZenModel`,
  `OmniZenForCausalLM`, registered alongside the original `Olmicro*` classes.
- Compatibility layer: original Olmicro checkpoints load into the OmniZen
  classes with no tensor conversion.
- Automated compatibility test, five model cards, dual-identity vLLM
  registration.

## Verified
Against `allenai/olmicro-275m-base` on CPU (transformers 5.15.1,
torch 2.11.0+cpu):
- 192/192 checkpoint tensors load into `OmniZenForCausalLM`; no missing,
  unexpected or mismatched keys
- logits bit-identical to `OlmicroForCausalLM` (max|diff| = 0)
- identical greedy token ids
- tokenizer round-trips exactly

## NOT TESTED
- GPU training, CUDA inference, FlashAttention kernels
- vLLM serving (no CUDA vLLM build in the test environment)
- model sizes 450M, 810M, 1.4B, 2.7B

## Attribution
Model architecture, pretrained weights, tokenizer and training recipe:
Allen Institute for AI (`allenai/olmicro`), Apache-2.0. OmniZen did not train
these weights. See CHANGELOG.md for the full list.
