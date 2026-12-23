import pytest
from src.architecture_flops import ArchitectureFlops, architecture


def tiny(**kw):
    return dict(model_type='qwen2', hidden_size=8, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                intermediate_size=12, vocab_size=16, **kw)


def test_dense_count_by_explicit_matrix_shapes():
    a=ArchitectureFlops.from_config(tiny())
    # Per layer: Q(8x8), K/V(8x4 each), O(8x8), 3 MLP matrices(8x12).
    expected_body=2*2*(8*8+2*8*4+8*8+3*8*12)
    assert a.body==expected_body
    assert a.logits==2*8*16
    assert a.attention==2*4*2*4


def test_request_matches_sum_over_causal_prefill_and_cached_steps():
    a=ArchitectureFlops.from_config(tiny())
    m,l=7,5
    explicit=sum(a.body+a.attention*p for p in range(1,m+1))+a.logits
    explicit+=sum(a.prediction(p) for p in range(m+1,m+l))
    assert a.request(m,l)==explicit
    assert a.request(m,1)==sum(a.body+a.attention*p for p in range(1,m+1))+a.logits
    assert a.request(m,l+1)-a.request(m,l)==a.prediction(m+l)


def test_moe_uses_active_experts_and_router_not_total_expert_matrices():
    cfg=tiny(num_experts=8,num_experts_per_tok=2,moe_intermediate_size=6)
    cfg['model_type']='qwen3_moe'
    a=ArchitectureFlops.from_config(cfg)
    assert a.body==2*(4*8*(8+4)+6*8*6*2+2*8*8)
    cfg['num_experts']=16
    b=ArchitectureFlops.from_config(cfg)
    assert b.body-a.body==2*2*8*(16-8)  # Only the router grows.
    cfg['num_experts_per_tok']=4
    c=ArchitectureFlops.from_config(cfg)
    assert c.body-b.body==2*6*8*6*(4-2)


def test_qwen3_head_width_can_differ_from_hidden_width():
    a=architecture('qwen3-30b-a3b')
    assert a.attention==4*48*32*128
    assert a.prediction(1000)<architecture('qwen7b').prediction(1000)


def test_prompt_and_output_monotonicity_and_invalid_lengths():
    a=architecture('qwen72b')
    assert a.request(200,64)>a.request(100,64)>a.request(100,32)
    for m,l in [(-1,2),(1,-1),(0,1)]:
        with pytest.raises(ValueError):a.request(m,l)
