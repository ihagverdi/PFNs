import pytest
import torch

from pfns.model.multi_head_attention import MultiHeadAttention

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Testing attention on {device=}.")
n_batch = 7
nhead = 4
n_seq_q = 534
n_seq_kv = 316
embed_dim = 128

dtype = torch.float16 if device == "cuda" else torch.float32

x_q = torch.normal(
    torch.tensor(0.0),
    torch.tensor(1.0),
    size=(n_batch, n_seq_q, embed_dim),
)
x_kv = torch.normal(
    torch.tensor(0.0),
    torch.tensor(1.0),
    size=(n_batch, n_seq_kv, embed_dim),
)
x_q = x_q.to(device, dtype)
x_kv = x_kv.to(device, dtype)


def test_attention():
    att_ref = torch.nn.MultiheadAttention(
        embed_dim,
        nhead,
        batch_first=True,
        bias=False,
        device=device,
        dtype=dtype,
    )
    att_test = MultiHeadAttention(
        input_size=embed_dim,
        output_size=embed_dim,
        d_k=embed_dim // nhead,
        d_v=embed_dim // nhead,
        nhead=nhead,
        device=device,
        dtype=dtype,
    )

    att_test.load_state_dict(
        MultiHeadAttention.convert_torch_nn_multihead_attention_state_dict(
            att_ref.state_dict(), nhead
        )
    )

    y, _ = att_ref(x_q, x_kv, x_kv)
    y_ = att_test(x_q, x_kv)
    assert torch.sqrt(torch.nn.functional.mse_loss(y, y_)) < 5e-5

    x_q_ = x_q.clone()
    y__ = att_test(x_q_, x_kv, add_input=True)
    assert torch.sqrt(torch.nn.functional.mse_loss(y + x_q, y__)) < 5e-5

    x_q_ = x_q.clone()
    with torch.no_grad():
        y__ = att_test(
            x_q_,
            x_kv,
            add_input=True,
            allow_inplace=True,
            save_peak_mem_factor=7,
        )
    assert torch.sqrt(torch.nn.functional.mse_loss(y + x_q, y__)) < 5e-5

    # Multiquery.
    share_kv_across_n_heads = 2
    att_multi_test = MultiHeadAttention(
        input_size=embed_dim,
        output_size=embed_dim,
        d_k=embed_dim // nhead,
        d_v=embed_dim // nhead,
        nhead=nhead,
        device=device,
        dtype=dtype,
        share_kv_across_n_heads=share_kv_across_n_heads,
    )
    w_kv = (
        att_multi_test.w_kv.unsqueeze(2)
        .expand(-1, -1, share_kv_across_n_heads, -1, -1)
        .reshape(2, nhead, embed_dim // nhead, embed_dim)
    )
    state_dict_to_load = {
        "_w_qkv": torch.cat([att_multi_test.w_q.unsqueeze(0), w_kv], dim=0),
        "_w_out": att_multi_test.w_out,
    }
    att_multi_ref = MultiHeadAttention(
        input_size=embed_dim,
        output_size=embed_dim,
        d_k=embed_dim // nhead,
        d_v=embed_dim // nhead,
        nhead=nhead,
        device=device,
        dtype=dtype,
    )
    att_multi_ref.load_state_dict(state_dict_to_load)
    y = att_multi_ref(x_q, x_kv)
    y_ = att_multi_test(x_q, x_kv)
    assert torch.sqrt(torch.nn.functional.mse_loss(y, y_)) < 5e-5


def test_attention_caching():
    att_test = MultiHeadAttention(
        input_size=embed_dim,
        output_size=embed_dim,
        d_k=embed_dim // nhead,
        d_v=embed_dim // nhead,
        nhead=nhead,
        device=device,
        dtype=dtype,
    )
    y = att_test(x_q, x_kv, cache_kv=True)
    y_ = att_test(x_q, use_cached_kv=True)
    assert torch.sqrt(torch.nn.functional.mse_loss(y, y_)) < 5e-5

    # gradients should fail for train part
    x_q_ = x_q.clone().requires_grad_(True)
    with pytest.raises(AssertionError):
        att_test(x_q_, x_kv, cache_kv=True)

    # gradients should not fail for test part
    x_q_ = x_q.clone().requires_grad_(True)
    y_ = att_test(x_q_, x_kv, use_cached_kv=True)
    y_.mean().backward()
    assert x_q_.grad is not None
    grads_with_cache = x_q_.grad.clone()

    # compute gradients without caching
    x_q_ = x_q.clone().requires_grad_(True)
    y_ = att_test(x_q_, x_kv)
    y_.mean().backward()
    assert x_q_.grad is not None

    grads_without_cache = x_q_.grad.clone()
    assert torch.isclose(grads_with_cache, grads_without_cache).all()


if __name__ == "__main__":
    test_attention()
    test_attention_caching()


def _reference_attention(q, k, v, softmax_scale):
    """Softmax attention in float32; q: (b, s_q, h, d_k), k: (b, s_kv, h, d_k)."""
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    logits = torch.einsum("bqhd,bkhd->bqkh", q.float(), k.float()) * scale
    return torch.einsum("bqkh,bkhd->bqhd", torch.softmax(logits, dim=2), v.float())


def _unflatten(t, cu_seqlens, max_seqlen):
    return t.reshape(len(cu_seqlens) - 1, max_seqlen, *t.shape[1:])


def _fake_flash_unpadded(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, **_):
    """Stand-in for flash_attn_unpadded_func: same arguments, same default scale."""
    out = _reference_attention(
        _unflatten(q, cu_q, max_q),
        _unflatten(k, cu_k, max_k),
        _unflatten(v, cu_k, max_k),
        softmax_scale,
    )
    return out.reshape(-1, *out.shape[2:]).to(q.dtype)


def _fake_flash_kvpacked(q, kv, cu_q, cu_k, max_q, max_k, softmax_scale=None, **_):
    return _fake_flash_unpadded(
        q, kv[:, 0], kv[:, 1], cu_q, cu_k, max_q, max_k, softmax_scale
    )


def _fake_flash_qkvpacked(qkv, cu, max_s, softmax_scale=None, **_):
    return _fake_flash_unpadded(
        qkv[:, 0], qkv[:, 1], qkv[:, 2], cu, cu, max_s, max_s, softmax_scale
    )


@pytest.mark.parametrize(
    "capability,uses_gqa",
    [((7, 5), False), ((8, 0), True), ((9, 0), True), ((10, 0), True), ((12, 0), True)],
)
def test_grouped_query_attention_by_compute_capability(
    monkeypatch, capability, uses_gqa
):
    """GPUs from compute capability 8.0 on, 10.x and 12.x included, use enable_gqa."""
    import pfns.model.multi_head_attention as mha

    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def recording_sdpa(*args, **kwargs):
        calls.append(kwargs)
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(mha, "HAVE_FLASH_ATTN", False)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", recording_sdpa
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )

    gen = torch.Generator().manual_seed(0)
    q = torch.randn(2, 5, 4, 8, generator=gen)
    k = torch.randn(2, 7, 2, 8, generator=gen)  # two query heads share a kv head
    v = torch.randn(2, 7, 2, 8, generator=gen)
    out = MultiHeadAttention.compute_attention_heads(
        q, k, v, None, None, positions_num_measures=0
    )

    assert calls[-1].get("enable_gqa", False) == uses_gqa
    expected = _reference_attention(
        q,
        MultiHeadAttention.broadcast_kv_across_heads(k, 2),
        MultiHeadAttention.broadcast_kv_across_heads(v, 2),
        None,
    )
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize(
    "packing,d_k,d_v,softmax_scale",
    [
        ("qkv", 8, 8, None),
        ("kv", 8, 8, None),
        ("kv", 8, 8, 0.1),
        ("separate", 8, 8, None),
        ("separate", 4, 8, None),
        ("separate", 4, 8, 0.1),
    ],
)
def test_flash_attention_branch(monkeypatch, packing, d_k, d_v, softmax_scale):
    """The flash-attn branch must compute the same attention as the other branches.

    flash-attn is not needed: its functions are replaced by a reference
    implementation with the same signature and the same default scale
    1 / sqrt(head size of q).
    """
    import pfns.model.multi_head_attention as mha

    monkeypatch.setattr(mha, "HAVE_FLASH_ATTN", True)
    monkeypatch.setattr(
        mha, "flash_attn_unpadded_func", _fake_flash_unpadded, raising=False
    )
    monkeypatch.setattr(
        mha, "flash_attn_unpadded_kvpacked_func", _fake_flash_kvpacked, raising=False
    )
    monkeypatch.setattr(
        mha, "flash_attn_unpadded_qkvpacked_func", _fake_flash_qkvpacked, raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))

    gen = torch.Generator().manual_seed(0)
    seqlen_kv = 5 if packing == "qkv" else 7
    q = torch.randn(2, 5, 2, d_k, generator=gen).half()
    k = torch.randn(2, seqlen_kv, 2, d_k, generator=gen).half()
    v = torch.randn(2, seqlen_kv, 2, d_v, generator=gen).half()
    if packing == "qkv":
        inputs = dict(q=None, k=None, v=None, kv=None, qkv=torch.stack([q, k, v], 2))
    elif packing == "kv":
        inputs = dict(q=q, k=None, v=None, kv=torch.stack([k, v], 2), qkv=None)
    else:
        inputs = dict(q=q, k=k, v=v, kv=None, qkv=None)

    out = MultiHeadAttention.compute_attention_heads(
        **inputs, softmax_scale=softmax_scale, positions_num_measures=0
    )

    scale = d_k**-0.5 if softmax_scale is None else softmax_scale
    expected = _reference_attention(q, k, v, scale)
    assert out.shape == expected.shape
    assert torch.allclose(out.float(), expected, atol=2e-3)
