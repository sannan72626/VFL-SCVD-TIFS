"""FunctionGATv3: typed edges used, norm variants, checkpoint identity."""

import pytest
import torch
from torch_geometric.data import Batch, Data

from src.gat_model import FunctionGAT
from src.gat_model_v3 import FunctionGATv3, load_checkpoint, save_checkpoint

F, R = 12, 4


def toy(seed, n=7):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, 3 * n), generator=g)
    return Data(x=torch.randn(n, F, generator=g), edge_index=ei,
                edge_type=torch.randint(0, R, (3 * n,), generator=g))


def model(norm="groupnorm", **kw):
    torch.manual_seed(0)
    return FunctionGATv3(node_feature_dim=F, num_relations=R, hidden_dim=16, num_heads=2,
                         dropout=0.0, norm=norm, norm_groups=4, **kw).eval()


def run(m, graphs):
    b = Batch.from_data_list(graphs)
    with torch.no_grad():
        return m(b.x, b.edge_index, b.edge_type, b.batch)[0]


def test_edge_types_change_the_output():
    m, d = model(), toy(1)
    e = d.clone()
    e.edge_type = (d.edge_type + 1) % R
    assert not torch.allclose(run(m, [d]), run(m, [e]))


def test_groupnorm_output_does_not_depend_on_batch_or_mode():
    m = model("groupnorm")
    a, b, c = toy(1), toy(2), toy(3)
    alone = run(m, [a])
    assert torch.allclose(alone, run(m, [a, b, c])[:1], atol=1e-6)
    m.train()                               # dropout is 0, so train mode must agree too
    assert torch.allclose(alone, run(m, [a, b])[:1], atol=1e-6)


def test_relation_absent_from_a_graph_does_not_leak_through_the_batch():
    m = model("groupnorm")
    for conv in (c for layer in m.layers for c in layer.convs):     # make any bias visible
        for p in conv.parameters():
            torch.nn.init.normal_(p)
    a, b = toy(1), toy(2)
    a.edge_type = torch.zeros_like(a.edge_type)                     # a uses relation 0 only
    assert torch.allclose(run(m, [a]), run(m, [a, b])[:1], atol=1e-5)


def test_batchnorm_variant_is_batch_dependent_in_train_mode():
    m = model("batchnorm").train()
    a, b = toy(1), toy(2)
    assert not torch.allclose(run(m, [a, b])[:1], run(m, [a, toy(5)])[:1])


def test_identity_distinguishes_norms_and_checkpoints_refuse_mismatch(tmp_path):
    gn, bn = model("groupnorm"), model("batchnorm")
    assert gn.identity()["identity_sha256"] != bn.identity()["identity_sha256"]
    p = tmp_path / "gn.pt"
    save_checkpoint(gn, p)
    with pytest.raises(FileExistsError):
        save_checkpoint(gn, p)
    load_checkpoint(model("groupnorm"), p)
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(bn, p)
    hist = tmp_path / "historical.pt"
    torch.save(FunctionGAT(node_feature_dim=F, hidden_dim=16, num_heads=2).state_dict(), hist)
    with pytest.raises(ValueError, match="no FunctionGATv3 identity"):
        load_checkpoint(gn, hist)


def test_historical_function_gat_unchanged_signature():
    m = FunctionGAT(node_feature_dim=41, hidden_dim=16, num_heads=2).eval()
    d = Data(x=torch.randn(5, 41), edge_index=torch.tensor([[0, 1], [1, 2]]))
    b = Batch.from_data_list([d, d])
    logits, _ = m(b.x, b.edge_index, b.batch)
    assert logits.shape == (2, 4)
    assert any(isinstance(x, torch.nn.BatchNorm1d) for x in m.modules())


def test_unknown_or_missing_relation_ids_are_refused():
    m, d = model(), toy(1)
    b = Batch.from_data_list([d])
    with pytest.raises(ValueError, match="outside"):
        m(b.x, b.edge_index, torch.full_like(b.edge_type, R), b.batch)
    with pytest.raises(ValueError, match="one relation id per edge"):
        m(b.x, b.edge_index, None, b.batch)
    with pytest.raises(ValueError, match="one relation id per edge"):
        m(b.x, b.edge_index, b.edge_type[:-1], b.batch)


class _Pickled:
    pass


def test_checkpoints_are_loaded_without_arbitrary_unpickling(tmp_path):
    p = tmp_path / "foreign.pt"
    torch.save({"identity": model().identity(), "state_dict": {}, "extra": _Pickled()}, p)
    with pytest.raises(Exception, match="(?i)weights only|unpickl|unsupported"):
        load_checkpoint(model(), p)
