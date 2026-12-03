# omnizen-transformers-plugin

Hugging Face `transformers` implementation of the OmniZen models — config, modeling, the Olmo-core → HF weight
converter, and a compatibility layer between the two model identities. Registers the architecture with the
transformers `Auto*` classes, so no transformers fork is needed.

Two identities are registered, side by side, describing the same model:

| | OmniZen (public) | Olmicro (original) |
|---|---|---|
| `model_type` | `"omnizen"` | `"olmicro"` |
| Classes | `OmniZenConfig`, `OmniZenModel`, `OmniZenForCausalLM` | `OlmicroConfig`, `OlmicroModel`, `OlmicroForCausalLM` |
| Used by | checkpoints this project writes | every checkpoint Ai2 published |

The OmniZen classes are subclasses that add no module and no parameter, so `state_dict()` keys are identical and
weights move between identities with no conversion.

This is a bridge until the architecture is supported in transformers itself; the class names may change then.
The released model repos also ship this code, so `trust_remote_code=True` works without installing the plugin.

## Install as a dependency

From this repository's subdirectory, into the active environment (add `--python <env>/bin/python` to target another):

```bash
uv pip install "omnizen-transformers-plugin @ git+https://github.com/sabeel-sufiyan/Omnizen.git@main#subdirectory=plugins/transformers_plugin"
```

For local work in this repo it's already wired as an editable workspace package
(`uv sync`), so `import transformers_plugin` just works.

## Usage

```python
from transformers_plugin import register, OmniZenConfig, OmniZenForCausalLM

register()  # both identities: config + AutoModel + AutoModelForCausalLM (idempotent)

from transformers import AutoTokenizer
config = OmniZenConfig.from_pretrained("allenai/olmicro-1.4b-base")
model = OmniZenForCausalLM.from_pretrained("allenai/olmicro-1.4b-base", config=config)
tokenizer = AutoTokenizer.from_pretrained("allenai/olmicro-1.4b-base")
```

- `register_config()` — registers only the HF *configs* with `AutoConfig` (all the
  vLLM path needs; no torch modeling imported).
- `register()` — full registration (configs + `AutoModel` + `AutoModelForCausalLM`).

### Loading any checkpoint under the OmniZen classes

`transformers_plugin.compatibility` is the compatibility layer. It reads a checkpoint — original or
OmniZen-native — and hands back `OmniZenForCausalLM`, with the weights untouched:

```python
from transformers_plugin.compatibility import load_omnizen_model

model, tokenizer = load_omnizen_model("allenai/olmicro-1.4b-base", dtype="bfloat16")
print(model.__class__.__name__)   # OmniZenForCausalLM
```

| Function | Does |
|---|---|
| `load_omnizen_model(source, ...)` | `(model, tokenizer)`, weights read from `source` unchanged |
| `load_omnizen_config(source, ...)` | the config as an `OmniZenConfig`, from either identity |
| `as_omnizen_config(config)` / `as_original_config(config)` | convert between identities in memory |
| `config_identity(x)` | `"olmicro"`, `"omnizen"` or `None`, from a config, dict, path or `config.json` |
| `write_omnizen_config(dir)` | rewrite a local checkpoint's `config.json` to OmniZen (original kept as `.json.olmicro`) |

Only `config.json` is rewritten: `model_type`, the `architectures` prefix and `auto_map`. Tensor names, shapes,
dtypes, tokenizer files and the numerical path are never touched.

Verified against real weights by `scripts/verify/check_omnizen_compatibility.py` at the repository root: 192
tensors load with no missing or unexpected keys, and logits are bit-identical to `OlmicroForCausalLM`.

### Weight converter

To convert an Olmo-core checkpoint the way the release did (weights, the Olmo 3 tokenizer, the modeling code and
`auto_map`), run from the repository root:

```bash
uv run scripts/convert/convert_olmo_core_to_hf.py /path/to/olmo-core/checkpoint /path/to/out
```

Pass `--identity omnizen` to write an OmniZen-native directory instead: `model_type "omnizen"`,
`architectures ["OmniZenForCausalLM"]` and no embedded remote code, so loading it needs this plugin installed.
The default, `--identity olmicro`, reproduces the published checkpoint format exactly. The weights are identical
either way.

It calls `transformers_plugin.convert_olmicro_weights_to_hf` for the weights. Run on its own, that module needs
`TRUST_REMOTE_CODE=True` (it unpickles the checkpoint index; only convert checkpoints you trust) and by default saves
the tokenizer named in the checkpoint config (`allenai/dolma2-tokenizer`), not the one the models ship; pass
`--no_tokenizer` to skip it.

## Regenerating the model files

The model's source of truth is `src/transformers_plugin/modular_olmicro.py`, vendored
in this package (not in any transformers fork). The
`configuration_olmicro.py` / `modeling_olmicro.py` files are
**generated** from it by the transformers modular converter — do not edit them by hand;
edit the modular file and regenerate:

```bash
python scripts/regenerate_hf_from_modular.py
```

The converter ships only in a transformers *source tree*, not the pip wheel, so the
script needs a checkout. By default it shallow-clones **stock upstream** transformers
(pinned to the version recorded in `_generated.json`, 5.12.1, which already contains the
`olmo_hybrid` base class the modular inherits from) into a git-ignored `.transformers-src/` and runs the
converter there.
