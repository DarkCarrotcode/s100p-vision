import torch

from tools.train_goose_dual_semantic_lraspp import DualLRASPP


def test_dual_lraspp_shares_backbone_and_keeps_separate_outputs() -> None:
    model = DualLRASPP().eval()
    with torch.no_grad():
        leaf, surface = model(torch.zeros((1, 3, 64, 96)))
    assert leaf.shape == (1, 2, 64, 96)
    assert surface.shape == (1, 2, 64, 96)
    assert model.leaf_classifier is not model.surface_classifier
    assert sum(p.numel() for p in model.parameters()) < 4_000_000


def test_dual_model_outputs_have_independent_storage() -> None:
    model = DualLRASPP().eval()
    with torch.no_grad():
        leaf, surface = model(torch.zeros((1, 3, 64, 96)))
    assert leaf.data_ptr() != surface.data_ptr()
    assert leaf.shape == surface.shape
