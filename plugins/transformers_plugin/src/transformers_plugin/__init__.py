"""HuggingFace transformers implementation of the OmniZen models (Ai2's Olmicro architecture).

Two model identities are supported, side by side:

- **OmniZen** — ``model_type = "omnizen"``, classes :class:`OmniZenConfig`, :class:`OmniZenModel`,
  :class:`OmniZenForCausalLM`. This is the project's public identity.
- **Olmicro** — ``model_type = "olmicro"``, classes ``OlmicroConfig``, ``OlmicroModel``,
  ``OlmicroForCausalLM``. This is the identity baked into every checkpoint Ai2 published, and it keeps
  loading untouched.

They describe the same model. ``OmniZenConfig`` subclasses ``OlmicroConfig`` with no field changed, and the
OmniZen model classes add no module and no parameter, so weights move between them with no conversion — see
:mod:`.compatibility`.

Two registration entry points, with different weights of import:

- ``register_config()`` — registers the HF *configs* with ``AutoConfig`` (both identities).
  This is all the vLLM path needs (vLLM parses ``config.json`` via
  ``AutoConfig.from_pretrained`` and uses its own model executor).
- ``register()`` — full registration (configs + ``AutoModel`` + ``AutoModelForCausalLM``)
  for the HuggingFace provider path and the weight converter. Imports the torch
  modeling module.
"""

from typing import TYPE_CHECKING


#: ``model_type`` of OmniZen-native checkpoints.
MODEL_TYPE = "omnizen"
#: ``model_type`` of the original Ai2 checkpoints, still supported unchanged.
ORIGINAL_MODEL_TYPE = "olmicro"

_CONFIG_REGISTERED = False
_FULL_REGISTERED = False


def _safe_register(register_fn, *args):
    """Call a transformers ``Auto*.register`` tolerating older signatures.

    Newer transformers supports ``exist_ok=True`` (idempotent re-registration);
    older versions don't. Try with it first, fall back without, and treat an
    "already registered" ValueError as success.
    """

    def _is_already_registered_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "already" in msg and "register" in msg

    try:
        return register_fn(*args, exist_ok=True)
    except TypeError:
        # Older transformers: no exist_ok parameter.
        pass
    except ValueError as exc:
        if _is_already_registered_error(exc):
            return None
        raise

    try:
        return register_fn(*args)
    except ValueError as exc:
        if _is_already_registered_error(exc):
            return None
        raise


def register_config() -> None:
    """Register both configs with ``AutoConfig`` (lightweight; all vLLM needs)."""
    global _CONFIG_REGISTERED
    if _CONFIG_REGISTERED:
        return
    from transformers import AutoConfig

    from .configuration_olmicro import OlmicroConfig
    from .configuration_omnizen import OmniZenConfig

    _safe_register(AutoConfig.register, ORIGINAL_MODEL_TYPE, OlmicroConfig)
    _safe_register(AutoConfig.register, MODEL_TYPE, OmniZenConfig)
    _CONFIG_REGISTERED = True


def register() -> None:
    """Full HF registration: both configs + ``AutoModel`` + ``AutoModelForCausalLM``.

    Use this for the transformers (``hf``) provider path or the weight converter.
    Idempotent.
    """
    global _FULL_REGISTERED
    if _FULL_REGISTERED:
        return
    register_config()
    from transformers import AutoModel, AutoModelForCausalLM

    from .configuration_olmicro import OlmicroConfig
    from .configuration_omnizen import OmniZenConfig
    from .modeling_olmicro import (
        OlmicroForCausalLM,
        OlmicroModel,
    )
    from .modeling_omnizen import (
        OmniZenForCausalLM,
        OmniZenModel,
    )

    # Original identity (unchanged).
    _safe_register(AutoModel.register, OlmicroConfig, OlmicroModel)
    _safe_register(
        AutoModelForCausalLM.register, OlmicroConfig, OlmicroForCausalLM
    )

    # OmniZen identity.
    _safe_register(AutoModel.register, OmniZenConfig, OmniZenModel)
    _safe_register(
        AutoModelForCausalLM.register, OmniZenConfig, OmniZenForCausalLM
    )
    _FULL_REGISTERED = True


__all__ = [
    "MODEL_TYPE",
    "ORIGINAL_MODEL_TYPE",
    "OlmicroConfig",
    "OlmicroForCausalLM",
    "OlmicroModel",
    "OlmicroPreTrainedModel",
    "OmniZenConfig",
    "OmniZenForCausalLM",
    "OmniZenModel",
    "OmniZenPreTrainedModel",
    "register",
    "register_config",
]

if TYPE_CHECKING:
    from .configuration_olmicro import OlmicroConfig
    from .configuration_omnizen import OmniZenConfig
    from .modeling_olmicro import (
        OlmicroForCausalLM,
        OlmicroModel,
        OlmicroPreTrainedModel,
    )
    from .modeling_omnizen import (
        OmniZenForCausalLM,
        OmniZenModel,
        OmniZenPreTrainedModel,
    )


def __getattr__(name: str):
    # Lazy class exports: avoid importing torch modeling unless actually accessed.
    if name == "OlmicroConfig":
        from .configuration_olmicro import OlmicroConfig

        return OlmicroConfig
    if name == "OmniZenConfig":
        from .configuration_omnizen import OmniZenConfig

        return OmniZenConfig
    if name in (
        "OlmicroForCausalLM",
        "OlmicroModel",
        "OlmicroPreTrainedModel",
    ):
        from . import modeling_olmicro as _m

        return getattr(_m, name)
    if name in (
        "OmniZenForCausalLM",
        "OmniZenModel",
        "OmniZenPreTrainedModel",
    ):
        from . import modeling_omnizen as _m

        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
