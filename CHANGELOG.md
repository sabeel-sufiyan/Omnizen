# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-01

First OmniZen release. This is a **rebrand and repackaging** of `allenai/olmicro`, not a new model release:
no weights, tokenizer, configuration or training recipe were changed.

### Added

- **OmniZen model identity.** `OmniZenConfig` (`model_type = "omnizen"`), `OmniZenModel` and
  `OmniZenForCausalLM` are now public classes, registered alongside the original `Olmicro*` classes in the
  `transformers` `Auto*` maps. They are subclasses that add no module and no parameter, so `state_dict()` keys
  are identical to the Olmicro classes'.
- **Compatibility layer** (`transformers_plugin.compatibility`): `load_omnizen_model`, `load_omnizen_config`,
  `as_omnizen_config`, `as_original_config`, `config_identity`, `write_omnizen_config`. Original Olmicro
  checkpoints load into the OmniZen classes with no tensor conversion.
- **Automated compatibility test** (`scripts/verify/check_omnizen_compatibility.py`): loads a real published
  checkpoint, verifies parameter coverage, and compares logits and generation against `OlmicroForCausalLM`.
- **`model_cards/`** — five upload-ready model cards, one per size, plus an index.
- `scripts/convert/convert_olmo_core_to_hf.py --identity {olmicro,omnizen}`: `olmicro` (default) reproduces the
  published checkpoint format exactly; `omnizen` writes `model_type "omnizen"` with no `auto_map`, which needs
  the plugin to load.
- The vLLM plugin now registers both architecture names, `OlmicroForCausalLM` and `OmniZenForCausalLM`, against
  the same vLLM model class.
- `README.md` restructured into a full project document: overview, architecture, model table, features,
  installation, quickstart, `transformers` and vLLM inference, training, checkpoints, evaluation, structure,
  hardware, limitations, license and credits.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `AUTHORS.md`, `CITATION.cff`.
- `docs/assets/omnizen-banner.png` — new project banner.
- An explicit upstream-attribution section in `README.md` and in `THIRD_PARTY_NOTICES.md`.

### Changed

- **Project branding:** OmniZen is now the project, package and tooling name. Display names for the five
  models are OmniZen 275M / 450M / 810M / 1.4B / 2.7B.
- **Python package renamed:** `src/olmicro/` → `src/omnizen/`; imports are now `omnizen.*`
  (`from omnizen.recipes import ...`). No compatibility shim is provided — this is a breaking change for
  code that imported the old namespace.
- **Distribution names:** `olmicro` → `omnizen`, `olmicro-transformers-plugin` → `omnizen-transformers-plugin`,
  `olmicro-vllm-plugin` → `omnizen-vllm-plugin`. Updated in `pyproject.toml`, both plugin manifests, `uv.lock`
  and every install command in the docs.
- **Default run name** for training is now `omnizen-<size>-<stage>` (was `olmicro-<size>-<stage>`).
- **olmo-eval cache directory** is now `~/.cache/omnizen/olmo-eval/` (was `~/.cache/olmicro/olmo-eval/`).
  `--olmo-eval-dir` still overrides it.
- Documentation, docstrings, CLI help text and log messages rebranded throughout.

### Unchanged (deliberately)

- Model weights, tokenizer, vocabulary, model configuration fields and generation behaviour. The identity
  classes are subclasses; nothing in the numerical path is redefined.
- The `olmicro` Hugging Face model type, and the classes `OlmicroConfig`, `OlmicroModel`,
  `OlmicroForCausalLM` and the rest of the `Olmicro*` family.
- The module file names `configuration_olmicro.py`, `modeling_olmicro.py`, `modular_olmicro.py` and
  `convert_olmicro_weights_to_hf.py`, plus the `auto_map` entries that reference them.
- `plugins/vllm_plugin/src/vllm_plugin/olmicro.py`, the module the vLLM plugin imports.
- Hugging Face model identifiers (`allenai/olmicro-*-base`), buckets, collections and evaluation buckets.
- `LICENSE`, the copyright notices in `THIRD_PARTY_NOTICES.md`, and the upstream repository URL.
- Training recipes, data lists, evaluation suites and the third-party dependency pins.

### Verification

Against `allenai/olmicro-275m-base` on CPU (`transformers` 5.15.1, `torch` 2.11.0+cpu),
`scripts/verify/check_omnizen_compatibility.py` reports 8 passed, 0 failed, 1 skipped: all 192 checkpoint
tensors load into `OmniZenForCausalLM`, logits are **bit-identical** to `OlmicroForCausalLM`
(`max|diff| = 0`), and greedy generation produces the same token ids. vLLM is skipped (no CUDA vLLM build), as
are GPU training and FlashAttention.

See the project rebrand report for the full list of checks and the items that could not be executed in the build
environment.
