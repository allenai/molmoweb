from contextlib import contextmanager

try:
    from megatron.core.utils import unwrap_model
except ImportError:
    unwrap_model = None


@contextmanager
def patch_megatron_model(model):
    unwrapped_model = unwrap_model(model)[0]
    model_config = unwrapped_model.config
    attribute_was_added = False
    if not hasattr(model_config, "share_embeddings_and_output_weights"):
        model_config.share_embeddings_and_output_weights = unwrapped_model.share_embeddings_and_output_weights
        attribute_was_added = True

    try:
        yield
    finally:
        if attribute_was_added:
            delattr(model_config, "share_embeddings_and_output_weights")


@contextmanager
def mirror_tied_lm_head(bridge):
    """Megatron-Bridge copies tied embeddings to lm_head.weight only under the text-model name
    "model.embed_tokens.weight". A vision-language checkpoint that ties them but still stores
    lm_head.weight (Qwen3.5-4B) would then be exported without its weights file; emit it here."""
    source = getattr(getattr(bridge.hf_pretrained, "state", None), "source", None)
    if source is None or "lm_head.weight" not in source.get_all_keys():
        yield
        return
    cls = type(bridge._model_bridge)
    stream = cls.stream_weights_megatron_to_hf

    def stream_with_lm_head(self, *args, **kwargs):
        has_lm_head, embed = False, None
        for item in stream(self, *args, **kwargs):
            has_lm_head |= item.param_name == "lm_head.weight"
            if item.param_name.endswith("embed_tokens.weight"):
                embed = item
            yield item
        if not has_lm_head and embed is not None:
            yield embed._replace(param_name="lm_head.weight", weight=embed.weight.clone())

    cls.stream_weights_megatron_to_hf = stream_with_lm_head
    try:
        yield
    finally:
        cls.stream_weights_megatron_to_hf = stream
