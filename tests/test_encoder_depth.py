"""Numerical and causal checks for the new edge-aware attention encoder."""
from types import SimpleNamespace
import pytest
import torch
from src.models.graph_survival import GAT, GraphSurvivalNet, Batch, resolve_device, survival_nll, distribution


@pytest.mark.parametrize("layers", [1,2,3,4,5,6,10])
@pytest.mark.parametrize("encoder", ["gine", "gat"])
def test_depth_forward_backward(layers, encoder):
    torch.manual_seed(12)
    net = GraphSurvivalNet(7, 10, layers=layers, encoder=encoder, dropout=0)
    bt = fixture()
    y = net(bt)
    assert y.shape == (2, 10) and torch.isfinite(y).all()
    y.square().mean().backward()
    for conv in net.convs:
        assert conv.edge.weight.grad is not None
        assert torch.isfinite(conv.edge.weight.grad).all()
        assert conv.edge.weight.grad.abs().sum() > 0


def fixture():
    return SimpleNamespace(x=torch.randn(6, 10), src=torch.tensor([0,1,1,2,3,4,4,5]),
                           dst=torch.tensor([1,0,2,1,4,3,5,4]), ea=torch.randn(8, 9),
                           graph_id=torch.tensor([0,0,0,1,1,1]), n_graphs=2,
                           n_nodes=torch.tensor([3.,3.]), cur=torch.tensor([2,5]),
                           steps=torch.randn(2,7), B=1, L=2, b=torch.tensor([0,0]), pos=torch.tensor([0,1]))


def test_attention_normalized_and_node_equivariant():
    torch.manual_seed(13)
    conv = GAT(16, 9, 0, 4).eval()
    h = torch.randn(4,16)
    src, dst, ea = torch.tensor([0,1,2,3]), torch.tensor([1,2,1,2]), torch.randn(4,9)
    out, (_, dest, a) = conv(h,src,dst,ea,True)
    sums = torch.zeros(4,4).index_add_(0,dest,a)
    torch.testing.assert_close(sums, torch.ones_like(sums))
    perm = torch.tensor([2,0,3,1])
    inv = torch.argsort(perm)
    other = conv(h[perm],inv[src],inv[dst],ea)
    torch.testing.assert_close(other, out[perm])
    assert torch.isfinite(conv(h,torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long),torch.empty(0,9))).all()


@pytest.mark.parametrize("encoder", ["gine", "gat"])
def test_future_graph_does_not_change_earlier_forecast(encoder):
    torch.manual_seed(14)
    net = GraphSurvivalNet(7,10,encoder=encoder,dropout=0).eval()
    bt = fixture()
    before = net(bt).detach()
    bt.x[3:] += 10
    bt.steps[1] += 10
    after = net(bt).detach()
    torch.testing.assert_close(before[0],after[0])
    assert not torch.allclose(before[1],after[1])


def test_default_remains_gine():
    torch.manual_seed(21)
    default = GraphSurvivalNet(7,10)
    torch.manual_seed(21)
    explicit = GraphSurvivalNet(7,10,encoder="gine",layers=3)
    for key, value in default.state_dict().items():
        torch.testing.assert_close(value,explicit.state_dict()[key])


def test_bad_head_width_rejected():
    with pytest.raises(ValueError):
        GAT(15,9,0,4)


def test_requested_gpu_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        resolve_device("cuda")
    assert resolve_device("auto").type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize("encoder", ["gine", "gat"])
@pytest.mark.parametrize("layers", [1,2,3,4,5,6,10])
def test_gpu_end_to_end(encoder, layers):
    torch.manual_seed(90)
    cpu = GraphSurvivalNet(7,10,encoder=encoder,layers=layers,dropout=0).eval()
    gpu = GraphSurvivalNet(7,10,encoder=encoder,layers=layers,dropout=0).to("cuda").eval()
    gpu.load_state_dict(cpu.state_dict())
    bt = fixture()
    expected = cpu(bt).detach()
    # Exercise Batch.to without loading the full dataset.
    gb = Batch.__new__(Batch)
    gb.__dict__.update(vars(bt))
    gb.to("cuda")
    output = gpu(gb)
    assert output.device.type == "cuda" and torch.isfinite(output).all()
    torch.testing.assert_close(output.detach().cpu(), expected, atol=1e-4, rtol=1e-4)
    # cuDNN/MIOpen needs a training-mode forward to retain RNN backward buffers.
    gpu.train()
    output = gpu(gb)
    loss = survival_nll(output,torch.tensor([1,4]),torch.tensor([1,0]))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in gpu.parameters())
    torch.optim.AdamW(gpu.parameters()).step()
    p,tail,_ = distribution(output)
    import numpy as np
    np.testing.assert_allclose(p.sum(axis=1)+tail,1,atol=1e-6)
