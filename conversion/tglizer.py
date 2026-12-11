#!/usr/bin/env python3
"""
TGLizer - Convert PyTorch models to TGL

Main class for model conversion with equivalence verification.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import copy
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

from tg.tsl_core import TSL, TSLConfig
from conversion.activation_registry import get_activation_registry


@dataclass
class ConversionStats:
    """Track conversion statistics"""
    num_activations_replaced: int = 0
    activation_breakdown: Dict[str, int] = field(default_factory=dict)
    layer_names: List[str] = field(default_factory=list)
    configs_used: List[Dict] = field(default_factory=list)

    def record_replacement(self, name: str, original: str, config: TSLConfig):
        self.num_activations_replaced += 1
        self.activation_breakdown[original] = \
            self.activation_breakdown.get(original, 0) + 1
        self.layer_names.append(name)
        self.configs_used.append({
            'name': name,
            'original': original,
            'K': config.K,
            'mode': config.mode,
            'activation_type': config.activation_type
        })

    def summary(self) -> str:
        """Generate summary string"""
        lines = []
        lines.append(f"Total activations replaced: {self.num_activations_replaced}")
        lines.append("\nBreakdown:")
        for act_type, count in sorted(self.activation_breakdown.items()):
            lines.append(f"  {act_type}: {count}")
        return "\n".join(lines)


@dataclass
class VerificationResult:
    """Equivalence verification results"""
    max_error: float
    mean_error: float
    rms_error: float
    relative_error: float
    passed: bool
    threshold: float = 1e-3

    def summary(self) -> str:
        """Generate summary string"""
        status = "✅ PASS" if self.passed else "❌ FAIL"
        lines = []
        lines.append(f"Status: {status}")
        lines.append(f"Max Error: {self.max_error:.6f}")
        lines.append(f"Mean Error: {self.mean_error:.6f}")
        lines.append(f"RMS Error: {self.rms_error:.6f}")
        lines.append(f"Relative Error: {self.relative_error:.4%}")
        return "\n".join(lines)


@dataclass
class ConvertedModel:
    """Result of TGL conversion"""
    model: nn.Module
    stats: Optional[ConversionStats]
    verification: Optional[VerificationResult]


class TGLizer:
    """
    Convert PyTorch models to TGL equivalents.

    Usage:
        tglizer = TGLizer()
        converted = tglizer.convert(model, test_input=x)
        print(converted.stats.summary())
        print(converted.verification.summary())
    """

    def __init__(self,
                 mode: str = 'auto',
                 preserve_structure: bool = True,
                 track_stats: bool = True,
                 verbose: bool = True):
        """
        Args:
            mode: 'auto' (use optimal mode per activation), 'soft', or 'hard'
            preserve_structure: Clone model instead of in-place modification
            track_stats: Record conversion statistics
            verbose: Print progress
        """
        self.activation_registry = get_activation_registry()
        self.mode = mode
        self.preserve_structure = preserve_structure
        self.track_stats = track_stats
        self.verbose = verbose
        self.stats = ConversionStats() if track_stats else None

    def convert(self,
                model: nn.Module,
                test_input: Optional[torch.Tensor] = None,
                verify: bool = True,
                error_threshold: float = 1e-3) -> ConvertedModel:
        """
        Convert PyTorch model to TGL.

        Args:
            model: PyTorch model to convert
            test_input: Sample input for verification (auto-generated if None)
            verify: Run equivalence verification
            error_threshold: Max acceptable error for pass/fail

        Returns:
            ConvertedModel with model, stats, and verification results
        """
        if self.verbose:
            print("\n" + "="*80)
            print("TGL CONVERSION")
            print("="*80)

        # Clone model if requested
        if self.preserve_structure:
            if self.verbose:
                print("\nCloning model...")
            model_tgl = copy.deepcopy(model)
            model_orig = model
        else:
            model_tgl = model
            model_orig = None

        # Replace activations
        if self.verbose:
            print("\nReplacing activations...")

        self._replace_activations(model_tgl)

        if self.stats and self.verbose:
            print(f"\n{self.stats.summary()}")

        # Verify equivalence
        verification = None
        if verify:
            if model_orig is None:
                print("WARNING: Cannot verify without original model (preserve_structure=False)")
            else:
                if test_input is None:
                    test_input = self._generate_test_input(model_orig)

                if self.verbose:
                    print("\nVerifying equivalence...")

                verification = self._verify_equivalence(
                    model_orig, model_tgl, test_input, error_threshold
                )

                if self.verbose:
                    print(f"\n{verification.summary()}")

        if self.verbose:
            print("\n" + "="*80)
            print("CONVERSION COMPLETE")
            print("="*80 + "\n")

        return ConvertedModel(
            model=model_tgl,
            stats=self.stats,
            verification=verification
        )

    def _replace_activations(self, model: nn.Module, parent_name: str = ''):
        """Recursively replace all activations in model"""

        for name, module in list(model.named_children()):
            full_name = f"{parent_name}.{name}" if parent_name else name

            # Check if this module is an activation
            config = self.activation_registry.get_config(module, mode=self.mode)

            if config is not None:
                # Replace with TSL
                tsl_module = TSL(config)
                setattr(model, name, tsl_module)

                if self.verbose:
                    print(f"  {full_name:40s} | {type(module).__name__:15s} → "
                          f"TSL(K={config.K}, mode={config.mode})")

                # Track stats
                if self.stats:
                    self.stats.record_replacement(
                        name=full_name,
                        original=type(module).__name__,
                        config=config
                    )
            else:
                # Recurse into child modules
                self._replace_activations(module, full_name)

    def _generate_test_input(self, model: nn.Module) -> torch.Tensor:
        """Generate dummy input for testing"""
        # Try to infer input shape from first conv/linear layer
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                # Image model
                in_channels = module.in_channels
                # Assume 224×224 for ImageNet models
                return torch.randn(4, in_channels, 224, 224)
            elif isinstance(module, nn.Linear):
                # MLP model
                in_features = module.in_features
                return torch.randn(4, in_features)

        # Fallback: assume ImageNet input
        return torch.randn(4, 3, 224, 224)

    def _verify_equivalence(self,
                           model_orig: nn.Module,
                           model_tgl: nn.Module,
                           test_input: torch.Tensor,
                           threshold: float) -> VerificationResult:
        """Verify output equivalence between original and TGL models"""

        device = next(model_orig.parameters()).device
        test_input = test_input.to(device)

        model_orig.eval()
        model_tgl.eval()

        with torch.no_grad():
            y_orig = model_orig(test_input)
            y_tgl = model_tgl(test_input)

        # Compute errors
        error = (y_orig - y_tgl).abs()
        max_error = error.max().item()
        mean_error = error.mean().item()
        rms_error = error.pow(2).mean().sqrt().item()

        # Relative error
        y_orig_abs = y_orig.abs()
        relative_error = (error / (y_orig_abs + 1e-8)).mean().item()

        # Pass/fail
        passed = max_error < threshold

        return VerificationResult(
            max_error=max_error,
            mean_error=mean_error,
            rms_error=rms_error,
            relative_error=relative_error,
            passed=passed,
            threshold=threshold
        )


# Convenience function
def tglize(model: nn.Module, **kwargs) -> nn.Module:
    """
    Quick conversion function.

    Usage:
        model_tgl = tglize(model)
    """
    tglizer = TGLizer(**kwargs)
    result = tglizer.convert(model, verify=False)
    return result.model
