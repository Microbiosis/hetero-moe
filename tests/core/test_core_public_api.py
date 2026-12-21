"""Public API contract for the modularized core package."""
import hetero_moe.core as core


def test_core_public_api_unchanged():
    expected = {
        "ExpertSpec",
        "HeteroExpert",
        "LoRALinearAdapter",
        "make_heterogeneous_specs",
        "DeCollapsedLocalInterface",
        "FakeQuantSTE",
        "fake_quant",
        "quantization_error",
        "SparseRouterSTE",
        "CapacityRouterSTE",
        "capacity_route",
        "capacity_route_ste",
        "swiglu_forward",
        "HeteroFusionLayer",
        "lm_loss",
        "balance_loss",
        "z_loss",
        "total_loss",
        "tensor_parallel_split",
        "tp_shard_ffn",
        "tp_swiglu_forward",
        "TensorParallelSwiGLU",
        "recommend_strategy",
        "EP_THRESHOLD",
    }
    assert expected <= set(core.__all__)
