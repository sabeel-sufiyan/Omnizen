import logging

logger = logging.getLogger(__name__)


def register():
    """vLLM general plugin hook: register the OmniZen models (both model identities).

    Invoked by vLLM at engine startup in every (driver and worker) process via the
    ``vllm.general_plugins`` entry point. It does two things:

    1. Registers the transformers-side HF *config* with ``AutoConfig`` (via
       ``transformers_plugin.register_config``). vLLM parses the checkpoint's
       ``config.json`` through ``transformers.AutoConfig.from_pretrained``, which only
       recognizes ``model_type="olmicro"`` once the config is registered. Only
       the config is imported here (no torch modeling), so this can't crash a worker on
       a transformers-internal import change.
    2. Maps the architecture ``OlmicroForCausalLM`` to this package's vLLM
       model implementation. The class is given as a lazy ``module:ClassName`` string
       so vLLM imports the heavy model module only when the arch is actually loaded.

    The two registries are independent and both finish here at engine startup, so
    order is not load-bearing; we register the config first to mirror the order vLLM
    consumes them at model-load time (parse config, then resolve architecture). Both
    calls are hard on purpose: if either fails, the model cannot load.

    The HF config/modeling code lives in the separate ``transformers_plugin`` package (not
    vendored here). It is an undeclared runtime requirement: this plugin declares no
    dependency on it so it can't disturb the pinned ``transformers``/``torch`` builds
    in a serving environment. Install it alongside this plugin at the same ref (see
    README); a missing install surfaces here as an ImportError.
    """
    # 1. HF configs, so vLLM's AutoConfig.from_pretrained recognizes the model_type.
    #    Both identities are registered: "olmicro" (every checkpoint Ai2 published) and
    #    "omnizen" (OmniZen-native checkpoints).
    from transformers_plugin import register_config

    register_config()
    logger.warning(
        "PLUGIN-MARKER registered HF configs for model_type in ('olmicro', 'omnizen')"
    )

    # 2. vLLM architecture -> this package's executor (lazy module:ClassName string).
    #    Both architecture names resolve to the same vLLM model implementation, which is
    #    the Olmicro model under the OmniZen name; nothing about the executor changes.
    from vllm import ModelRegistry

    supported = set(ModelRegistry.get_supported_archs())
    for arch in ("OlmicroForCausalLM", "OmniZenForCausalLM"):
        # Diagnostic: was the arch already in the registry before us? If True, the
        # running vLLM (e.g. a fork baked into the image) already provides it, so a
        # successful eval would NOT prove this plugin did anything. Logged at WARNING
        # so it is easy to grep in job logs.
        logger.warning(
            "PLUGIN-MARKER vllm_plugin.register() called; "
            "%s already registered before plugin = %s",
            arch,
            arch in supported,
        )
        ModelRegistry.register_model(
            arch,
            "vllm_plugin.olmicro:OlmicroForCausalLM",
        )
        logger.warning(
            "PLUGIN-MARKER registered %s -> vllm_plugin.olmicro", arch
        )
