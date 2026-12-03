# Contributing to OmniZen

Thanks for helping. OmniZen is a rebranded distribution of Ai2's `allenai/olmicro`, so there are two kinds of
contribution and they go to different places.

## Where does my change belong?

**Upstream (`allenai/olmicro`)** — anything about the models or the science:

- the model architecture, model code, tokenizer
- training recipes, hyperparameters, seeds
- data lists and the data pipeline
- evaluation suites and evaluation results
- checkpoint conversion correctness

These belong upstream. Send them to https://github.com/allenai/olmicro/issues so every downstream project gets
the fix, and so this fork can merge it back.

**This repository (`sabeel-sufiyan/omnizen`)** — anything about the packaging and developer experience:

- the `omnizen` package layout, scripts and CLI ergonomics
- the project documentation (`README.md`, `docs/`)
- the branding layer, project files and repository metadata
- packaging, dependency pins and the plugin distributions

## Ground rules

- **Never change the model.** No edits to weights, tokenizer, the `olmicro` model type, `Olmicro*` class names,
  `configuration_olmicro.py` / `modeling_olmicro.py` / `modular_olmicro.py`, `auto_map` entries, or the
  Hugging Face model IDs. These are the compatibility contract with the published checkpoints. A pull request
  that renames them will be declined.
- **OmniZen classes are additive.** `OmniZenConfig`, `OmniZenModel` and `OmniZenForCausalLM` must stay subclasses
  that add no module and no parameter — that is what keeps `state_dict()` keys identical and the weights
  portable. If you touch `modeling_omnizen.py`, run the compatibility test.
- **Never fabricate results.** No invented benchmarks, timings or "tested on" claims. If you did not run it,
  say so.
- **Do not remove license notices.** `LICENSE`, `THIRD_PARTY_NOTICES.md` and the copyright headers stay.
- **Keep the dependency set tight.** Do not add a dependency for something the standard library does.
- **One logical change per pull request**, with a message that says what and why.

## Development setup

Requires Python 3.12 or 3.13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sabeel-sufiyan/omnizen && cd omnizen
git remote add upstream https://github.com/allenai/olmicro   # if it is not already there
uv sync
```

`uv sync` installs the full training stack, so it downloads torch. If you only need to work on the package
layout, scripts or docs, that is still the environment the project is tested in.

## Before you open a pull request

Run what your change touches:

```bash
# 1. The package imports cleanly
uv run python -c "import omnizen, omnizen.model, omnizen.data, omnizen.recipes, omnizen.checkpoints"

# 2. Training configs still build (no GPU, no data access)
uv run scripts/train/pretrain.py --size 275m --save-folder /tmp/dry --dry-run > /dev/null
uv run scripts/train/midtrain.py --size 275m --save-folder /tmp/dry --dry-run > /dev/null
uv run scripts/train/long_context.py --size 275m --save-folder /tmp/dry --dry-run > /dev/null

# 3. The scripts still parse and show help
uv run scripts/download_checkpoint.py --help
uv run scripts/inference/hf_generate.py --help

# 4. The transformers plugin still registers both identities
uv run python -c "import transformers_plugin; transformers_plugin.register()"

# 5. Model-identity compatibility: original weights still load into the OmniZen classes with identical output
#    (downloads a ~550 MB checkpoint; CPU is enough)
uv run scripts/verify/check_omnizen_compatibility.py --repo allenai/olmicro-275m-base

# 6. No stale branding crept in (should print only genuine identifiers)
grep -rn --exclude-dir=.git -i olmicro . | grep -v 'allenai/olmicro'
```

`uv sync` does not install vLLM or FlashAttention; if your change touches those paths, say in the pull request
which of them you actually ran and which you could not.

State clearly in the pull request which commands you ran and their outcome, and mark anything you could not
test as **NOT TESTED** with the reason.

## Code style

- Match the file you are editing. The existing code is formatted with `ruff` defaults at 100 columns; there is
  no lint configuration checked in, so do not reformat unrelated lines.
- Type hints where the surrounding code has them.
- Docstrings: explain *why*, not *what*. Keep the existing comment density.
- Do not reflow or reword documentation you were not asked to change — it makes review harder.

## Keeping up with upstream

This fork keeps `upstream` as a remote so improvements can be merged:

```bash
git fetch upstream
git merge upstream/main        # resolve branding conflicts in docs and pyproject.toml
```

When you resolve such a conflict, re-apply the branding rules from [CHANGELOG.md](CHANGELOG.md): rename the
project, package and distribution names, but leave the model identifiers alone.

## Reporting a bug

Include: the command you ran, the full traceback, your OS, Python version, GPU and CUDA version, and the
versions of `torch`, `transformers` and `ai2-olmo-core`. For a model-behaviour problem (bad generations, a
load error from a published checkpoint), please check whether it reproduces with upstream
`allenai/olmicro` first — if it does, it belongs upstream.

## Security

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
