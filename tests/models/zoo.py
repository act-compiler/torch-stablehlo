"""Models across domains, all but one pretrained, as modules and the inputs they run on."""

import torch


class Fields(torch.nn.Module):
    """`model`'s output fields, named by dotted path, as a tuple of tensors."""

    def __init__(self, model, fields, **kwargs):
        super().__init__()
        self.model, self.fields, self.kwargs = model, fields, kwargs

    def forward(self, *args):
        out = self.model(*args, **self.kwargs)
        found = []
        for path in self.fields:
            value = out
            for key in path.split('.'):
                value = getattr(value, key)
            found.append(value)
        return tuple(found)


def ready(model, fields, **kwargs):
    """`model` in eval mode, without gradients, wrapped as `Fields`."""
    model.requires_grad_(False)
    return Fields(model, fields, **kwargs).eval()


def ids(batch, seq, seed, vocab):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (batch, seq), generator=g)


def normal(shape, seed, dtype):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(dtype)


def llm(repo, dtype, image_text=False, seq=7):
    """A causal LM's logits for a batch of 2 and `seq` tokens, with eager attention."""
    import transformers

    cls = (
        transformers.AutoModelForImageTextToText
        if image_text
        else transformers.AutoModelForCausalLM
    )
    model = cls.from_pretrained(repo, dtype=dtype, attn_implementation='eager')
    module = ready(model, ('logits',), use_cache=False)
    # Token ids below 1000: ordinary text tokens.
    return module, (ids(2, seq, 1, 1000),)


def qwen3_moe(dtype):
    """The logits of a randomly initialized two-layer Qwen3-MoE, whose experts use `_grouped_mm`."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config).to(dtype)
    module = ready(model, ('logits',), use_cache=False)
    return module, (ids(1, 7, 1, 128),)


def resnet(dtype):
    from transformers import ResNetForImageClassification

    model = ResNetForImageClassification.from_pretrained('microsoft/resnet-18', dtype=dtype)
    module = ready(model, ('logits',))
    return module, (normal((2, 3, 224, 224), 10, dtype),)


def dinov2(dtype, attn):
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(
        'facebook/dinov2-small', dtype=dtype, attn_implementation=attn
    )
    module = ready(model, ('last_hidden_state', 'pooler_output'))
    return module, (normal((2, 3, 224, 224), 20, dtype),)


def ddpm(dtype):
    """The DDPM UNet's predicted noise at timestep 500 of the 1000-step schedule."""
    from diffusers import UNet2DModel

    model = UNet2DModel.from_pretrained('google/ddpm-cifar10-32', torch_dtype=dtype)
    module = ready(model, ('sample',))
    return module, (normal((2, 3, 32, 32), 30, dtype), torch.full((2,), 500, dtype=torch.long))


def vjepa2(dtype, attn):
    """V-JEPA 2's video encoder and world-model predictor on 4 frames of 256 x 256 pixels."""
    from transformers import VJEPA2Model

    model = VJEPA2Model.from_pretrained(
        'facebook/vjepa2-vitl-fpc64-256', dtype=dtype, attn_implementation=attn
    )
    module = ready(model, ('last_hidden_state', 'predictor_output.last_hidden_state'))
    return module, (normal((2, 4, 3, 256, 256), 40, dtype),)


FLOAT32, BFLOAT16 = torch.float32, torch.bfloat16

# Case id -> builder, each model in its checkpoint dtype and in bf16
CASES = {
    'qwen3-0.6b-bf16': lambda: llm('Qwen/Qwen3-0.6B', BFLOAT16),
    # Gated DeltaNet prefill over a static 64-token sequence
    'qwen3.5-0.8b-bf16': lambda: llm('Qwen/Qwen3.5-0.8B', BFLOAT16, image_text=True, seq=64),
    'qwen3-moe-tiny-bf16': lambda: qwen3_moe(BFLOAT16),
    'resnet18-f32': lambda: resnet(FLOAT32),
    'resnet18-bf16': lambda: resnet(BFLOAT16),
    'dinov2-small-f32-eager': lambda: dinov2(FLOAT32, 'eager'),
    'dinov2-small-bf16-eager': lambda: dinov2(BFLOAT16, 'eager'),
    'dinov2-small-f32-sdpa': lambda: dinov2(FLOAT32, 'sdpa'),
    'dinov2-small-bf16-sdpa': lambda: dinov2(BFLOAT16, 'sdpa'),
    'ddpm-cifar10-f32': lambda: ddpm(FLOAT32),
    'ddpm-cifar10-bf16': lambda: ddpm(BFLOAT16),
    'vjepa2-vitl-f32-eager': lambda: vjepa2(FLOAT32, 'eager'),
    'vjepa2-vitl-bf16-eager': lambda: vjepa2(BFLOAT16, 'eager'),
    'vjepa2-vitl-f32-sdpa': lambda: vjepa2(FLOAT32, 'sdpa'),
    'vjepa2-vitl-bf16-sdpa': lambda: vjepa2(BFLOAT16, 'sdpa'),
}
