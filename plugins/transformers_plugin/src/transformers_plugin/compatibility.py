# Copyright 2026 The Allen Institute for Artificial Intelligence.
# Modifications Copyright 2026 Umaiz Sufiyan (OmniZen project).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Compatibility layer between the original Olmicro checkpoints and the OmniZen public classes.

The goal is narrow and testable: **an original Olmicro checkpoint must load into the OmniZen classes with
no tensor conversion, no key renaming and no change to the learned weights.** This module is how that
happens.

What actually differs between the two identities is exactly one string in ``config.json``:

===============  ==============================  ==============================
                 original (Ai2)                  OmniZen
===============  ==============================  ==============================
``model_type``   ``"olmicro"``                   ``"omnizen"``
``architectures`` ``["OlmicroForCausalLM"]``      ``["OmniZenForCausalLM"]``
``auto_map``     points at ``configuration_olmicro`` / ``modeling_olmicro``   absent
===============  ==============================  ==============================

Everything else — ``state_dict`` keys, shapes, dtypes, tokenizer files, context length — is identical, because
:class:`OmniZenConfig` is a subclass of ``OlmicroConfig`` with no field changed and the OmniZen model classes
add no module and no parameter. So the translation is a config rewrite, and the tensors are never touched.

``auto_map`` is dropped rather than repointed: with it present, ``transformers`` prefers the code shipped
inside the checkpoint repo (which defines ``OlmicroForCausalLM``); dropping it makes the loader use the
locally registered OmniZen classes instead.

Typical use:

```python
from transformers_plugin.compatibility import load_omnizen_model

model, tokenizer = load_omnizen_model("allenai/olmicro-1.4b-base", dtype="bfloat16")
print(model.__class__.__name__)   # OmniZenForCausalLM
```

For a local Olmo-core checkpoint, convert first (``scripts/convert/convert_olmo_core_to_hf.py --identity
omnizen``), or rewrite the config of an already-converted directory with :func:`write_omnizen_config`.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from .configuration_olmicro import OlmicroConfig
from .configuration_omnizen import OmniZenConfig

logger = logging.getLogger(__name__)

#: ``model_type`` of the checkpoints Ai2 published.
ORIGINAL_MODEL_TYPE = "olmicro"
#: ``model_type`` of OmniZen-native checkpoints.
OMNIZEN_MODEL_TYPE = "omnizen"

#: ``architectures`` entries that map one-to-one between the two identities.
_ARCHITECTURE_ALIASES = {
    "OlmicroForCausalLM": "OmniZenForCausalLM",
    "OlmicroModel": "OmniZenModel",
    "OlmicroPreTrainedModel": "OmniZenPreTrainedModel",
}
_ARCHITECTURE_ALIASES.update({v: k for k, v in _ARCHITECTURE_ALIASES.items()})


# ---------------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------------


def config_identity(config: Any) -> str | None:
    """Return the model identity of a config, dict, ``config.json`` path or checkpoint directory.

    Returns ``"olmicro"``, ``"omnizen"``, or ``None`` when the ``model_type`` is neither.
    """
    model_type = None
    if isinstance(config, dict):
        model_type = config.get("model_type")
    elif isinstance(config, (str, Path)):
        path = Path(config)
        if path.is_dir():
            path = path / "config.json"
        if path.is_file():
            with path.open(encoding="utf-8") as fh:
                model_type = json.load(fh).get("model_type")
        else:
            model_type = str(config)
    else:
        model_type = getattr(config, "model_type", None)

    if model_type in (ORIGINAL_MODEL_TYPE, OMNIZEN_MODEL_TYPE):
        return model_type
    return None


def is_original_checkpoint(config: Any) -> bool:
    """True if the config describes an original Olmicro checkpoint."""
    return config_identity(config) == ORIGINAL_MODEL_TYPE


def is_omnizen_checkpoint(config: Any) -> bool:
    """True if the config describes an OmniZen-native checkpoint."""
    return config_identity(config) == OMNIZEN_MODEL_TYPE


# ---------------------------------------------------------------------------------------------
# Config translation
# ---------------------------------------------------------------------------------------------


def _as_dict(config: Any) -> dict:
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    raise TypeError(f"cannot read a config out of {type(config)!r}")


def _translate_architectures(architectures: list[str] | None, target: str) -> list[str]:
    """Map ``architectures`` entries to the target identity, leaving unknown names alone."""
    if not architectures:
        return []
    translated = []
    for name in architectures:
        alias = _ARCHITECTURE_ALIASES.get(name)
        if alias is None:
            translated.append(name)
            continue
        # Only swap the prefix; anything else about the name is upstream's business.
        translated.append(alias)
    return translated


def as_omnizen_config(config: Any) -> OmniZenConfig:
    """Return ``config`` as an :class:`OmniZenConfig`.

    Accepts an ``OlmicroConfig``, an ``OmniZenConfig``, a plain dict, or a ``config.json`` path. Every field
    is carried over verbatim; only ``model_type`` and the ``Olmicro``/``OmniZen`` prefix in ``architectures``
    change, and ``auto_map`` is dropped so the local classes are used.
    """
    if isinstance(config, OmniZenConfig):
        return config

    data = _as_dict(config)
    data.pop("model_type", None)
    data.pop("auto_map", None)
    data.pop("_name_or_path", None)
    if "architectures" in data:
        data["architectures"] = _translate_architectures(data["architectures"], OMNIZEN_MODEL_TYPE)
    return OmniZenConfig(**data)


def as_original_config(config: Any) -> OlmicroConfig:
    """Return ``config`` as an ``OlmicroConfig`` (the identity Ai2's checkpoints use)."""
    if isinstance(config, OlmicroConfig) and not isinstance(config, OmniZenConfig):
        return config

    data = _as_dict(config)
    data.pop("model_type", None)
    data.pop("auto_map", None)
    data.pop("_name_or_path", None)
    if "architectures" in data:
        data["architectures"] = _translate_architectures(data["architectures"], ORIGINAL_MODEL_TYPE)
    return OlmicroConfig(**data)


def omnizen_config_dict(config: Any) -> dict:
    """The ``config.json`` payload for an OmniZen-native checkpoint."""
    data = as_omnizen_config(config).to_dict()
    data["model_type"] = OMNIZEN_MODEL_TYPE
    data.pop("auto_map", None)
    return data


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def load_omnizen_config(
    source: str | Path,
    *,
    revision: str | None = None,
    **kwargs: Any,
) -> OmniZenConfig:
    """Load a checkpoint's config from a Hub id or a local directory, as an :class:`OmniZenConfig`.

    Works for both identities. The original ``model_type`` is registered locally by
    ``transformers_plugin.register_config()``, so no remote code is needed for an Olmicro checkpoint.
    """
    from transformers import AutoConfig

    from . import register_config

    register_config()
    raw = AutoConfig.from_pretrained(source, revision=revision, **kwargs)
    return as_omnizen_config(raw)


def load_omnizen_model(
    source: str | Path,
    *,
    revision: str | None = None,
    dtype: Any = None,
    device_map: Any = None,
    load_tokenizer: bool = True,
    **model_kwargs: Any,
):
    """Load a checkpoint — original Olmicro or OmniZen — into the OmniZen public classes.

    The weights are read from ``source`` unchanged: the only thing this does differently from
    ``AutoModelForCausalLM.from_pretrained`` is pass an :class:`OmniZenConfig` explicitly, which selects the
    local OmniZen classes instead of the code embedded in the checkpoint repo.

    Returns ``(model, tokenizer)``, or ``(model, None)`` when ``load_tokenizer=False``.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import register

    register()
    config = load_omnizen_config(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        config=config,
        revision=revision,
        dtype=dtype,
        device_map=device_map,
        **model_kwargs,
    )
    tokenizer = (
        AutoTokenizer.from_pretrained(source, revision=revision) if load_tokenizer else None
    )
    return model, tokenizer


def write_omnizen_config(directory: str | Path, *, overwrite: bool = True) -> Path:
    """Rewrite ``<directory>/config.json`` in place to the OmniZen identity.

    Touches the config only — weights, tokenizer and every other file are left exactly as they are. Returns
    the path written. Pass ``overwrite=False`` to refuse to replace an existing OmniZen config.
    """
    directory = Path(directory)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"no config.json in {directory}")

    with config_path.open(encoding="utf-8") as fh:
        original = json.load(fh)
    if original.get("model_type") == OMNIZEN_MODEL_TYPE and not overwrite:
        return config_path

    payload = omnizen_config_dict(original)
    backup = config_path.with_suffix(".json.olmicro")
    if not backup.exists():
        shutil.copy2(config_path, backup)
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info("rewrote %s as an OmniZen checkpoint (original kept at %s)", config_path, backup.name)
    return config_path


__all__ = [
    "OMNIZEN_MODEL_TYPE",
    "ORIGINAL_MODEL_TYPE",
    "as_omnizen_config",
    "as_original_config",
    "config_identity",
    "is_omnizen_checkpoint",
    "is_original_checkpoint",
    "load_omnizen_config",
    "load_omnizen_model",
    "omnizen_config_dict",
    "write_omnizen_config",
]
