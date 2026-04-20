"""
tests/unit/test_classifier.py
Unit tests for SkinLesionClassifier architecture and builders.
"""
import pytest
import torch

from training.models.classifier import SkinLesionClassifier, LabelSmoothingCrossEntropy


DUMMY_CFG = {
    "model": {"name": "mobilenetv3_large", "pretrained": False, "num_classes": 7,
               "freeze_backbone_epochs": 5, "dropout": 0.3},
    "optimizer": {"name": "adamw", "lr": 1e-4, "weight_decay": 1e-5},
    "scheduler": {"name": "cosine_annealing_warm_restarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-6},
    "loss": {"name": "label_smoothing_cross_entropy", "smoothing": 0.1},
}


class TestSkinLesionClassifier:
    def setup_method(self):
        self.model = SkinLesionClassifier(DUMMY_CFG)

    def test_output_shape(self):
        x = torch.randn(2, 3, 224, 224)
        out = self.model(x)
        assert out.shape == (2, 7)

    def test_frozen_backbone_initially(self):
        for param in self.model._feature_layers.parameters():
            assert not param.requires_grad

    def test_unfreeze_backbone(self):
        self.model.unfreeze_backbone()
        for param in self.model._feature_layers.parameters():
            assert param.requires_grad

    def test_refreeze_backbone(self):
        self.model.unfreeze_backbone()
        self.model.freeze_backbone()
        for param in self.model._feature_layers.parameters():
            assert not param.requires_grad

    def test_build_criterion_returns_module(self):
        criterion = self.model.build_criterion()
        assert isinstance(criterion, torch.nn.Module)

    def test_build_criterion_with_weights(self):
        weights = torch.ones(7)
        criterion = self.model.build_criterion(class_weights=weights)
        assert isinstance(criterion, LabelSmoothingCrossEntropy)

    def test_build_optimizer(self):
        from torch.optim import AdamW
        opt = self.model.build_optimizer()
        assert isinstance(opt, AdamW)

    def test_unsupported_model_raises(self):
        bad_cfg = {**DUMMY_CFG, "model": {**DUMMY_CFG["model"], "name": "nonexistent_model"}}
        with pytest.raises(ValueError, match="Unsupported model"):
            SkinLesionClassifier(bad_cfg)


class TestLabelSmoothingCrossEntropy:
    def test_forward_returns_scalar(self):
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        logits = torch.randn(4, 7)
        labels = torch.randint(0, 7, (4,))
        loss = criterion(logits, labels)
        assert loss.shape == ()

    def test_loss_positive(self):
        criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        logits = torch.randn(8, 7)
        labels = torch.randint(0, 7, (8,))
        loss = criterion(logits, labels)
        assert loss.item() > 0

    def test_perfect_prediction_low_loss(self):
        criterion = LabelSmoothingCrossEntropy(smoothing=0.0)
        logits = torch.zeros(1, 7)
        logits[0, 3] = 100.0  # Very confident on class 3
        labels = torch.tensor([3])
        loss = criterion(logits, labels)
        assert loss.item() < 0.01
