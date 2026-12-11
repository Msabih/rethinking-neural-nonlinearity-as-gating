#!/usr/bin/env python3
"""
Activation Registry - Maps PyTorch nn.Module activations to TSLConfig

This module provides the bridge between PyTorch activation modules (nn.ReLU, nn.GELU, etc.)
and the TSL framework. It uses TSLConfig.from_activation() as the SINGLE SOURCE OF TRUTH.

The registry handles:
- Extracting parameters from parameterized activations (e.g., LeakyReLU.negative_slope)
- Mapping nn.Module types to activation names
- Providing the correct TSLConfig for model conversion
"""

import torch.nn as nn
from tg.tsl_core import TSLConfig
from typing import Optional, Dict, Callable


# =============================================================================
# Module Type -> Activation Name Mapping
# =============================================================================

ACTIVATION_NAME_MAP = {
    # Category 1: K=2 Hard (Exact)
    nn.ReLU: 'relu',
    nn.LeakyReLU: 'leaky_relu',
    nn.PReLU: 'prelu',

    # Category 2: K=3 Hard (Exact)
    nn.Hardtanh: 'hardtanh',
    nn.Hardsigmoid: 'hardsigmoid',
    nn.ReLU6: 'relu6',
    nn.Hardswish: 'hardswish',

    # Category 3: K=2 Soft (Exact or Approximate)
    nn.GELU: 'gelu',
    nn.SiLU: 'silu',
    nn.Sigmoid: 'sigmoid',
    nn.Tanh: 'tanh',
    nn.ELU: 'elu',
    nn.Mish: 'mish',
}


class ActivationRegistry:
    """
    Registry mapping PyTorch nn.Module activations to TSLConfig.

    Uses TSLConfig.from_activation() as the single source of truth for
    all activation decomposition parameters.
    """

    def __init__(self):
        self._name_map = ACTIVATION_NAME_MAP

    def get_config(self,
                   module: nn.Module,
                   mode: str = 'auto') -> Optional[TSLConfig]:
        """
        Get TSLConfig for a PyTorch activation module.

        Args:
            module: PyTorch activation (nn.ReLU, nn.GELU, etc.)
            mode: 'auto' (use optimal), 'soft', or 'hard'

        Returns:
            TSLConfig if activation recognized, None otherwise
        """
        module_type = type(module)

        if module_type not in self._name_map:
            return None

        activation_name = self._name_map[module_type]

        # Extract module-specific parameters
        extra_kwargs = self._extract_module_params(module, module_type)

        # Get config from the single source of truth
        config = TSLConfig.from_activation(activation_name, mode=mode, **extra_kwargs)

        return config

    def _extract_module_params(self, module: nn.Module, module_type: type) -> Dict:
        """
        Extract parameters from parameterized activation modules.

        For example:
        - nn.LeakyReLU(0.2) -> branch_scales=[0.2, 1.0]
        - nn.Hardtanh(-2, 2) -> thresholds=[-2, 2], branch_offsets=[-2, 0, 2]
        """
        params = {}

        if module_type == nn.LeakyReLU:
            params['branch_scales'] = [module.negative_slope, 1.0]

        elif module_type == nn.PReLU:
            # PReLU has learnable weight, use mean for conversion
            params['branch_scales'] = [module.weight.mean().item(), 1.0]

        elif module_type == nn.Hardtanh:
            params['thresholds'] = [module.min_val, module.max_val]
            params['branch_offsets'] = [module.min_val, 0.0, module.max_val]

        elif module_type == nn.ELU:
            # ELU: LeakyReLU-like approximation, both branches through origin
            # Negative slope ~0.32*alpha matches ELU(-3) saturation
            params['branch_scales'] = [0.32 * module.alpha, 1.0]
            params['branch_offsets'] = [0.0, 0.0]

        return params

    def get_activation_name(self, module: nn.Module) -> Optional[str]:
        """Get activation type name for a module"""
        module_type = type(module)
        return self._name_map.get(module_type)

    def is_supported(self, module: nn.Module) -> bool:
        """Check if a module is a supported activation"""
        return type(module) in self._name_map

    def list_supported(self) -> Dict[str, Dict]:
        """
        List all supported activations with their properties.

        Returns dict mapping activation name to metadata.
        """
        result = {}

        for module_type, name in self._name_map.items():
            config = TSLConfig.from_activation(name, mode='auto')
            result[name] = {
                'module_type': module_type.__name__,
                'K': config.K,
                'mode': config.mode,
                'sharpness': getattr(config, 'init_sharpness', None),
                'category': self._categorize(config),
            }

        return result

    def _categorize(self, config: TSLConfig) -> str:
        """Categorize activation by K and mode"""
        if config.K == 2 and config.mode == 'hard':
            return 'Category 1 (K=2 Exact)'
        elif config.K == 3 and config.mode == 'hard':
            return 'Category 2 (K=3 Exact)'
        elif config.mode == 'soft':
            return 'Category 3 (Soft)'
        else:
            return 'Other'


# =============================================================================
# Singleton Instance
# =============================================================================

_registry = None

def get_activation_registry() -> ActivationRegistry:
    """Get global activation registry instance"""
    global _registry
    if _registry is None:
        _registry = ActivationRegistry()
    return _registry


# =============================================================================
# Convenience Functions
# =============================================================================

def get_tsl_config(module: nn.Module, mode: str = 'auto') -> Optional[TSLConfig]:
    """
    Convenience function to get TSLConfig for a module.

    Usage:
        config = get_tsl_config(nn.ReLU())
        config = get_tsl_config(nn.GELU(), mode='soft')
    """
    return get_activation_registry().get_config(module, mode)


def is_activation(module: nn.Module) -> bool:
    """Check if a module is a supported activation"""
    return get_activation_registry().is_supported(module)


# =============================================================================
# Self-Test
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("ACTIVATION REGISTRY - SUPPORTED ACTIVATIONS")
    print("=" * 70)

    registry = get_activation_registry()
    activations = registry.list_supported()

    print(f"\n{'Activation':<15} | {'Module':<15} | {'K':>2} | {'Mode':<6} | {'τ':>5} | Category")
    print("-" * 70)

    for name, info in sorted(activations.items()):
        tau = f"{info['sharpness']:.2f}" if info['sharpness'] else "N/A"
        print(f"{name:<15} | {info['module_type']:<15} | {info['K']:>2} | "
              f"{info['mode']:<6} | {tau:>5} | {info['category']}")

    print("\n" + "=" * 70)
    print("VERIFICATION: Config extraction")
    print("=" * 70)

    # Test each activation
    test_modules = [
        nn.ReLU(),
        nn.LeakyReLU(0.2),
        nn.GELU(),
        nn.SiLU(),
        nn.Sigmoid(),
        nn.Tanh(),
        nn.Hardtanh(-2, 2),
        nn.ReLU6(),
    ]

    for module in test_modules:
        config = registry.get_config(module)
        if config:
            print(f"\n{type(module).__name__}:")
            print(f"  K={config.K}, mode={config.mode}")
            print(f"  thresholds={config.thresholds}")
            print(f"  scales={config.branch_scales}")
            print(f"  offsets={config.branch_offsets}")
