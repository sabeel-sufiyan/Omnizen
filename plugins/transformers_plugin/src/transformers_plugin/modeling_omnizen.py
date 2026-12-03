# Copyright 2026 The Allen Institute for Artificial Intelligence.
# Modifications Copyright 2026 Umaiz Sufiyan (OmniZen project).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The OmniZen public model classes.

These are thin subclasses of the Olmicro implementation. **No layer, parameter, projection, kernel or
numerical path is redefined here** — the forward pass, the Gated DeltaNet recurrence, the gated full
attention and the weight layout are all inherited verbatim. The subclasses add only:

- a ``config_class`` of :class:`OmniZenConfig`, so the ``Auto*`` maps resolve the OmniZen identity;
- a class name that the project's public API, docs and model metadata can use.

Because no module or parameter is added or renamed, ``state_dict()`` keys are identical to
``OlmicroForCausalLM``'s. That is the property that lets an original Olmicro checkpoint load into these
classes with ``load_state_dict`` and no key remapping; ``scripts/verify/check_omnizen_compatibility.py``
asserts it rather than assuming it.

``OmniZenForCausalLM.__init__`` is the one place with duplicated logic: it mirrors
``OlmicroForCausalLM.__init__`` so that the inner module is an :class:`OmniZenModel` rather than an
``OlmicroModel``. The parity test checks that the two state dicts still match key for key, so if upstream
ever changes its ``__init__`` the test fails instead of the weights silently diverging.
"""

import torch
import torch.nn as nn

from .configuration_omnizen import OmniZenConfig
from .modeling_olmicro import (
    OlmicroForCausalLM,
    OlmicroModel,
    OlmicroPreTrainedModel,
)


class OmniZenPreTrainedModel(OlmicroPreTrainedModel):
    """Base class for OmniZen models: the Olmicro base class under the OmniZen identity."""

    config: OmniZenConfig
    config_class = OmniZenConfig


class OmniZenModel(OlmicroModel):
    """The OmniZen base model (embeddings, hybrid decoder layers, final norm) — no language-model head."""

    config: OmniZenConfig
    config_class = OmniZenConfig

    def __init__(self, config: OmniZenConfig):
        super().__init__(config)


class OmniZenForCausalLM(OlmicroForCausalLM):
    """OmniZen model with a causal language-modeling head, for generation.

    Example:

    ```python
    >>> from transformers import AutoTokenizer
    >>> from transformers_plugin import register, OmniZenForCausalLM

    >>> register()
    >>> tokenizer = AutoTokenizer.from_pretrained("allenai/olmicro-1.4b-base")
    >>> model = OmniZenForCausalLM.from_pretrained("allenai/olmicro-1.4b-base")
    ```
    """

    config: OmniZenConfig
    config_class = OmniZenConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: OmniZenConfig):
        # Deliberately mirrors OlmicroForCausalLM.__init__ with OmniZenModel in place of OlmicroModel.
        # Keep in sync with upstream; the compatibility test asserts key-for-key state-dict parity.
        OlmicroPreTrainedModel.__init__(self, config)
        self.model = OmniZenModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()


__all__ = [
    "OmniZenForCausalLM",
    "OmniZenModel",
    "OmniZenPreTrainedModel",
]
