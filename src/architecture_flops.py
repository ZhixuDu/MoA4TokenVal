"""Architecture-derived matrix-multiplication FLOPs for causal LM inference.

Counts Q/K/V/output projections, gated MLPs (active experts for sparse MoE),
MoE router projections, causal attention products, and vocabulary projection.
A multiply-add is two FLOPs. Embedding lookup and elementwise operations
(normalization, activation, bias, RoPE, softmax, routing/combine) are excluded.
These logical arithmetic counts are independent of padding/kernel execution.
The cached next-token count assumes the model's prefix KV state is available.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'configs/model_architectures.json'
COST_MODEL = 'architecture_causal_matmul_flops_v1'


@dataclass(frozen=True)
class ArchitectureFlops:
    body: int  # All context-independent transformer matrix products per input token.
    attention: int  # Attention FLOPs per query/key position pair, all layers.
    logits: int  # One full vocabulary projection.

    @classmethod
    def from_config(cls, config):
        if config['model_type'] not in {'qwen2', 'olmo2', 'llama', 'qwen3_moe'}:
            raise ValueError('Unsupported architecture')
        h = config['hidden_size']; layers = config['num_hidden_layers']
        heads = config['num_attention_heads']
        head_dim = config.get('head_dim', h // heads)
        q = heads * head_dim
        kv = config.get('num_key_value_heads', heads) * head_dim
        if config.get('use_sliding_window', False):
            raise ValueError('Sliding attention needs a separate pair-count convention')
        # Q, K, V and output projections: 2*h*q + 4*h*kv + 2*q*h.
        projections = 4 * h * (q + kv)
        body = 0
        for layer in range(layers):
            sparse = (config.get('num_experts', 0) > 0
                      and layer not in config.get('mlp_only_layers', [])
                      and (layer+1) % config.get('decoder_sparse_step', 1) == 0)
            if sparse:
                # Each selected expert executes gate, up and down matrices.
                active = config['num_experts_per_tok']
                mlp = 6*h*config['moe_intermediate_size']*active
                router = 2*h*config['num_experts']
            else:
                mlp = 6*h*config['intermediate_size']; router = 0
            body += projections + mlp + router
        return cls(body, 4*layers*q, 2*h*config['vocab_size'])

    def prediction(self, prefix_tokens):
        """Predict the next token at a prefix of length p, with preceding KV cached."""
        if prefix_tokens < 1:
            raise ValueError('A prediction requires at least one prefix token')
        return self.body + self.attention*prefix_tokens + self.logits

    def request(self, input_tokens, output_tokens):
        """Causal prefill then cached decode; last generated token is not forwarded.

        Prefill computes hidden states for all input positions and logits only
        for the last. Each subsequent generated token needs one cached forward.
        For zero requested outputs only prefill hidden-state work is counted.
        """
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError('Token counts must be nonnegative')
        if output_tokens and not input_tokens:
            raise ValueError('Generation requires a nonempty prompt')
        m=input_tokens
        prefill=m*self.body+self.attention*m*(m+1)//2
        if output_tokens==0:
            return prefill
        r=output_tokens-1
        pairs=r*m+r*(r+1)//2
        return prefill+output_tokens*self.logits+r*self.body+self.attention*pairs


@lru_cache(None)
def architecture(model):
    return ArchitectureFlops.from_config(json.loads(CONFIG_PATH.read_text())[model]['config'])


def request_cost(model, input_tokens, output_tokens):
    return architecture(model).request(input_tokens, output_tokens)
