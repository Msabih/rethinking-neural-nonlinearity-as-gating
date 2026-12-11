#!/usr/bin/env python3
"""
Model configurations for baseline testing.

Provides unified interface to load pretrained models from various sources.
"""

import torch
import torch.nn as nn
from typing import Tuple


def get_model(model_name: str, pretrained: bool = True) -> Tuple[nn.Module, str]:
    """
    Load pretrained model.

    Args:
        model_name: Model identifier
        pretrained: Load pretrained weights

    Returns:
        (model, source_name)
    """

    # Try torchvision first
    if model_name in ['resnet18', 'resnet50', 'resnet34', 'resnet101',
                      'vgg16', 'vgg19', 'alexnet', 'densenet121',
                      'mobilenet_v2', 'mobilenet_v3_large', 'mobilenet_v3_small']:
        return _load_torchvision(model_name, pretrained), 'torchvision'

    # Try timm for transformers and efficientnets
    elif 'vit_' in model_name or 'efficientnet' in model_name or 'convnext' in model_name or 'swin' in model_name:
        return _load_timm(model_name, pretrained), 'timm'

    # Custom models (CIFAR, LSTM, etc.)
    elif 'cifar' in model_name:
        return _load_cifar_model(model_name, pretrained), 'custom_cifar'

    elif 'lstm' in model_name:
        return _load_lstm_model(model_name, pretrained), 'custom_lstm'

    else:
        raise ValueError(f"Unknown model: {model_name}")


def _load_torchvision(model_name: str, pretrained: bool) -> nn.Module:
    """Load from torchvision.models"""
    import torchvision.models as models

    model_fn = getattr(models, model_name)

    if pretrained:
        # Use 'weights' parameter (new API)
        try:
            model = model_fn(weights='DEFAULT')
        except TypeError:
            # Fallback for older torchvision
            model = model_fn(pretrained=True)
    else:
        model = model_fn()

    return model


def _load_timm(model_name: str, pretrained: bool) -> nn.Module:
    """Load from timm"""
    try:
        import timm
    except ImportError:
        raise ImportError("timm not installed. Run: pip install timm")

    model = timm.create_model(model_name, pretrained=pretrained)
    return model


def _load_cifar_model(model_name: str, pretrained: bool) -> nn.Module:
    """
    Load CIFAR models.

    For P1, we use:
    - resnet18_cifar: ResNet-18 adapted for CIFAR-10 (32x32 images)
    - resnet20_cifar: Standard CIFAR ResNet-20
    """

    if 'resnet18' in model_name:
        # ResNet-18 adapted for CIFAR (smaller initial conv, no maxpool)
        import torchvision.models as models
        model = models.resnet18(weights=None)  # Start from scratch architecture

        # Modify for CIFAR: smaller input
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()  # Remove maxpool for 32x32 images

        if pretrained:
            # Try to load pretrained CIFAR weights if available
            # For P1, we may need to train this ourselves or skip
            print("WARNING: No pretrained CIFAR-10 ResNet-18 available")
            print("         Using ImageNet-pretrained (will have lower acc on CIFAR)")
            # Alternative: load from a checkpoint if we have one
            # model.load_state_dict(torch.load('resnet18_cifar10.pth'))

        return model

    elif 'resnet20' in model_name:
        # Standard CIFAR ResNet-20
        # We'd need to implement or import this
        raise NotImplementedError("ResNet-20 for CIFAR not yet implemented")

    else:
        raise ValueError(f"Unknown CIFAR model: {model_name}")


def _load_lstm_model(model_name: str, pretrained: bool) -> nn.Module:
    """
    Load LSTM models for language modeling.

    For P1, we use simple LSTMs on WikiText-2 or PTB.
    """

    if 'lstm_wikitext2' in model_name:
        # Simple LSTM for WikiText-2
        vocab_size = 33278  # WikiText-2 vocab size
        embed_size = 400
        hidden_size = 1150
        num_layers = 3
        dropout = 0.4

        class LSTMLanguageModel(nn.Module):
            def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_size)
                self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                                   dropout=dropout, batch_first=True)
                self.fc = nn.Linear(hidden_size, vocab_size)
                self.dropout = nn.Dropout(dropout)

            def forward(self, x, hidden=None):
                embed = self.dropout(self.embedding(x))
                output, hidden = self.lstm(embed, hidden)
                output = self.dropout(output)
                logits = self.fc(output)
                return logits, hidden

        model = LSTMLanguageModel(vocab_size, embed_size, hidden_size, num_layers, dropout)

        if pretrained:
            # Try to load checkpoint
            print("WARNING: No pretrained WikiText-2 LSTM checkpoint")
            print("         Returning untrained model")
            # Alternative: download from somewhere
            # model.load_state_dict(torch.load('lstm_wikitext2.pth'))

        return model

    else:
        raise ValueError(f"Unknown LSTM model: {model_name}")


# Model metadata (expected accuracies)
MODEL_METADATA = {
    'resnet18': {'dataset': 'imagenet', 'expected_acc': 0.6976, 'activation': 'ReLU'},
    'resnet50': {'dataset': 'imagenet', 'expected_acc': 0.7613, 'activation': 'ReLU'},
    'vgg16': {'dataset': 'imagenet', 'expected_acc': 0.7159, 'activation': 'ReLU'},
    'mobilenet_v2': {'dataset': 'imagenet', 'expected_acc': 0.7188, 'activation': 'ReLU6'},
    'mobilenet_v3_large': {'dataset': 'imagenet', 'expected_acc': 0.7404, 'activation': 'HardSwish'},
    'vit_base_patch16_224': {'dataset': 'imagenet', 'expected_acc': 0.8107, 'activation': 'GELU'},
    'vit_large_patch16_224': {'dataset': 'imagenet', 'expected_acc': 0.826, 'activation': 'GELU'},
    'efficientnet_b0': {'dataset': 'imagenet', 'expected_acc': 0.7769, 'activation': 'SiLU'},
    'efficientnet_b4': {'dataset': 'imagenet', 'expected_acc': 0.8294, 'activation': 'SiLU'},
}


def get_model_metadata(model_name: str):
    """Get metadata for a model"""
    return MODEL_METADATA.get(model_name, {})
