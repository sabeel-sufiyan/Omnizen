# Copyright 2026 The Allen Institute for Artificial Intelligence.
# Modifications Copyright 2026 Umaiz Sufiyan (OmniZen project).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The OmniZen public configuration class.

``OmniZenConfig`` is the OmniZen-branded name for the Olmicro configuration. It is a **subclass** with a
single change: ``model_type = "omnizen"``. Every field, default, validator and post-init hook is inherited
unchanged, so a config produced by this class describes exactly the same model as ``OlmicroConfig``.

Two identities therefore coexist, and both are supported:

- ``model_type = "olmicro"`` — the identity baked into every checkpoint Ai2 has published
  (``allenai/olmicro-*-base``). It keeps loading, untouched, through :class:`OlmicroConfig`.
- ``model_type = "omnizen"`` — the OmniZen identity, for checkpoints written by this project (for example by
  ``scripts/convert/convert_olmo_core_to_hf.py --identity omnizen``).

Nothing about the model changes between them. See :mod:`.compatibility` for moving between the two.
"""

from .configuration_olmicro import OlmicroConfig


class OmniZenConfig(OlmicroConfig):
    """Configuration for the OmniZen models (identical to Olmicro's, under the OmniZen identity).

    The OmniZen model family is Ai2's Olmicro architecture. This class exists so that the project's public
    API, ``config.json`` and model metadata can carry the OmniZen name, without touching a single field of the
    original configuration or a single weight of the original checkpoints.

    Args:
        Inherits every argument of :class:`~transformers_plugin.configuration_olmicro.OlmicroConfig`.
        See that class for the full list and their defaults.

    Example:

    ```python
    >>> from transformers_plugin import OmniZenConfig, OmniZenForCausalLM

    >>> config = OmniZenConfig(vocab_size=100352, hidden_size=640, num_hidden_layers=10)
    >>> config.model_type
    'omnizen'

    >>> model = OmniZenForCausalLM(config)
    ```
    """

    model_type = "omnizen"


__all__ = ["OmniZenConfig"]
