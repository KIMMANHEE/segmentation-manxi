import pytest
import torch

from cellseg.models import MODEL_REGISTRY, build_model
from cellseg.training import LossCombiner, Trainer


def test_registry_contains_builtin_models():
    assert "roi_parser_fastscnn" in MODEL_REGISTRY.names()
    assert "unet_slim_d8" in MODEL_REGISTRY.names()


def test_m1_output_shape():
    m1 = build_model({"model": {"name": "roi_parser_fastscnn", "num_classes": 4, "width": 8}})
    out = m1(torch.randn(2, 1, 64, 128))
    assert out["logits"].shape == (2, 4, 64, 128)


def test_m2_multihead_full_resolution():
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                "heads": {"electrode": 9, "insulation": 4, "tab": 4}}})
    out = m2(torch.randn(1, 1, 64, 64))["logits"]
    assert out["electrode"].shape == (1, 9, 64, 64)  # 1/1 해상도 복원
    assert out["insulation"].shape[1] == 4


def test_m2_head_expansion_warm_start():
    m2 = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                "heads": {"electrode": 3}}})
    old_w = m2.heads["electrode"].weight.detach().clone()
    m2.expand_head("electrode", 5)
    assert m2.heads["electrode"].out_channels == 5
    assert torch.equal(m2.heads["electrode"].weight[:3], old_w)  # warm-start (MDL-08)


def test_loss_combiner_multihead():
    lc = LossCombiner({"ce_weight": 1.0, "dice_weight": 1.0,
                       "boundary_weight": 0.5, "ohem_topk": 0.2})
    logits = {"electrode": torch.randn(2, 3, 32, 32, requires_grad=True)}
    targets = {"electrode": torch.randint(0, 3, (2, 32, 32))}
    out = lc({"logits": logits}, targets)
    assert "total" in out and "electrode/ce" in out
    out["total"].backward()


def test_loss_auto_class_weights():
    w = LossCombiner.auto_class_weights(torch.tensor([1000, 10, 1]))
    assert w[0] == 1.0 and w[2] == 10.0  # 빈도 역수, 클립 10


def test_trainer_learns_and_checkpoints(tmp_path):
    model = build_model({"model": {"name": "unet_slim_d8", "width": 8,
                                   "heads": {"electrode": 2}}})

    def batch_fn():
        x = torch.rand(2, 1, 32, 32)
        y = (x[:, 0] > 0.5).long()
        return x, {"electrode": y}

    trainer = Trainer(model, {
        "train": {"max_iters": 30, "eval_interval": 10, "seed": 0, "amp": False},
        "optim": {"lr": 3e-3}, "loss": {"ce_weight": 1.0}},
        batch_fn, work_dir=tmp_path)
    state = trainer.train()
    assert state.iteration == 30
    assert (tmp_path / "ckpt_best.pt").exists()
    assert (tmp_path / "ckpt_last.pt").exists()
    assert state.history[-1]["loss"] < state.history[0]["loss"]

    # resume (TRN-13)
    t2 = Trainer(model, {"train": {"max_iters": 40, "eval_interval": 10, "amp": False},
                         "optim": {}, "loss": {}}, batch_fn, work_dir=tmp_path)
    t2.resume(tmp_path / "ckpt_last.pt")
    assert t2.state.iteration == 30
