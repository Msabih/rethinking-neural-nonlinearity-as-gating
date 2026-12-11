#!/usr/bin/env python3
"""
TGL Calibration - Optimize τ (and θ) per layer using calibration data.

For Category 3 (smooth activations), we can improve accuracy by:
1. Collecting pre-activation statistics from calibration data
2. Fitting optimal τ (sharpness) per layer to minimize error
3. Optionally fitting θ (threshold) and using K=3 for better fit
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from typing import Dict, List, Tuple, Callable
from dataclasses import dataclass

from tg.tsl_core import TSL, TSLConfig


@dataclass
class CalibrationResult:
    """Results from calibrating a single layer"""
    layer_name: str
    activation_type: str
    original_config: TSLConfig
    calibrated_config: TSLConfig
    original_error: float
    calibrated_error: float
    improvement: float
    n_samples: int


class TGLCalibrator:
    """
    Calibrate TGL parameters per layer using data.

    Methods:
    1. calibrate_tau(): Optimize τ only (K=2)
    2. calibrate_tau_theta(): Optimize τ and θ (K=2)
    3. calibrate_k3(): Use K=3 with fitted parameters
    """

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.calibration_data = {}  # Store pre-activations per layer

    def collect_preactivations(self,
                               model: nn.Module,
                               model_tgl: nn.Module,
                               dataloader,
                               max_batches: int = 10,
                               samples_per_batch: int = 20000) -> Dict[str, torch.Tensor]:
        """
        Collect pre-activation data from original model.

        Args:
            model: Original PyTorch model
            model_tgl: TGL-converted model (to identify which layers to calibrate)
            dataloader: Calibration data
            max_batches: Number of batches to collect
            samples_per_batch: Pre-activation values kept per batch and layer, drawn
                uniformly at random. calibrate_tau fits on a 100K-value random sample,
                so keeping everything (about 19 GB for 640 ViT-B/16 images) is not needed.

        Returns:
            Dict[layer_name -> pre_activations] (CPU tensors)
        """
        print(f"\nCollecting pre-activation data ({max_batches} batches)...")

        model.eval()
        preactivations = {}

        # Find activation layers to calibrate
        activation_layers = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh)):
                activation_layers.append(name)

        print(f"  Found {len(activation_layers)} activation layers")

        # Register hooks
        gen = torch.Generator().manual_seed(0)
        handles = []
        def make_hook(layer_name):
            def hook(module, input, output):
                # Store pre-activation (input to activation)
                x = input[0].detach().reshape(-1)
                if samples_per_batch and x.numel() > samples_per_batch:
                    idx = torch.randperm(x.numel(), generator=gen, device='cpu')[:samples_per_batch]
                    x = x[idx.to(x.device)]
                x = x.cpu()
                if layer_name not in preactivations:
                    preactivations[layer_name] = []
                preactivations[layer_name].append(x)
            return hook

        for name in activation_layers:
            module = model.get_submodule(name)
            handle = module.register_forward_hook(make_hook(name))
            handles.append(handle)

        # Collect data
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(dataloader):
                if batch_idx >= max_batches:
                    break

                images = images.to(self.device)
                _ = model(images)

                if (batch_idx + 1) % 5 == 0:
                    print(f"  Batch {batch_idx+1}/{max_batches}")

        # Remove hooks
        for handle in handles:
            handle.remove()

        # Concatenate batches
        for name in preactivations:
            preactivations[name] = torch.cat(preactivations[name], dim=0)
            print(f"  {name}: {preactivations[name].shape}")

        self.calibration_data = preactivations
        return preactivations

    def calibrate_tau(self,
                     layer_name: str,
                     activation_fn: Callable,
                     K: int = 2) -> CalibrationResult:
        """
        Calibrate τ for a single layer (K=2).

        Args:
            layer_name: Layer to calibrate
            activation_fn: PyTorch activation (nn.GELU(), etc.)
            K: Number of branches (2 or 3)

        Returns:
            CalibrationResult with optimized config
        """
        if layer_name not in self.calibration_data:
            raise ValueError(f"No calibration data for {layer_name}")

        x = self.calibration_data[layer_name]
        # Flatten to 1D for fitting
        x_flat = x.reshape(-1)

        # Sample if too large
        if len(x_flat) > 100000:
            indices = torch.randperm(len(x_flat))[:100000]
            x_flat = x_flat[indices]

        y_true = activation_fn(x_flat).numpy()
        x_np = x_flat.numpy()

        print(f"\nCalibrating {layer_name} (K={K})...")
        print(f"  Data range: [{x_np.min():.2f}, {x_np.max():.2f}]")
        print(f"  Samples: {len(x_np)}")

        if K == 2:
            # Optimize τ only (θ=0, s=[0,1], c=[0,0])
            def objective_tau(tau):
                # TSL K=2: gate * (s₂*x) = σ(τx) * x
                gate = 1 / (1 + np.exp(-tau * x_np))
                y_pred = gate * x_np  # s₁=0, s₂=1 → only second branch active
                error = np.sqrt(np.mean((y_true - y_pred)**2))
                return error

            result = minimize_scalar(objective_tau, bounds=(0.5, 5.0), method='bounded')
            tau_opt = result.x
            error_opt = result.fun

            # Original error with τ=1.702
            error_orig = objective_tau(1.702)

            calibrated_config = TSLConfig(
                K=2, mode='soft',
                thresholds=[0.0],
                branch_scales=[0.0, 1.0],
                branch_offsets=[0.0, 0.0],
                init_sharpness=tau_opt,
                learnable_sharpness=False
            )

            print(f"  Original τ=1.702: RMS error = {error_orig:.6f}")
            print(f"  Optimal τ={tau_opt:.3f}: RMS error = {error_opt:.6f}")
            print(f"  Improvement: {(error_orig - error_opt)/error_orig*100:.1f}%")

        elif K == 3:
            # K=3 soft: Fit with 3 soft gates for better GELU approximation
            # Parameters: θ₁, θ₂, τ, s₁, s₂, s₃, c₁, c₂, c₃

            def objective_k3(params):
                theta1, theta2, tau = params[0], params[1], params[2]
                s0, s1, s2 = params[3], params[4], params[5]
                c0, c1, c2 = params[6], params[7], params[8]

                # Ensure thresholds are sorted
                if theta1 >= theta2:
                    return 1e6
                if tau <= 0:
                    return 1e6

                # K=3 soft gates (like in tsl_core.py)
                gate_low = 1 / (1 + np.exp(-tau * (theta1 - x_np)))
                gate_high = 1 / (1 + np.exp(-tau * (x_np - theta2)))
                gate_mid_raw = (1 / (1 + np.exp(-tau * (x_np - theta1)))) * \
                              (1 / (1 + np.exp(-tau * (theta2 - x_np))))

                # Normalize
                gates_sum = gate_low + gate_mid_raw + gate_high + 1e-7
                gate_low_n = gate_low / gates_sum
                gate_mid_n = gate_mid_raw / gates_sum
                gate_high_n = gate_high / gates_sum

                # Branches
                branch0 = s0 * x_np + c0
                branch1 = s1 * x_np + c1
                branch2 = s2 * x_np + c2

                # Output
                y_pred = gate_low_n * branch0 + gate_mid_n * branch1 + gate_high_n * branch2

                error = np.sqrt(np.mean((y_true - y_pred)**2))
                return error

            # Initial guess: symmetric around 0, similar to GELU shape
            init_params = [
                -1.0,  # θ₁
                1.0,   # θ₂
                1.8,   # τ
                0.0,   # s₀ (low saturation)
                1.0,   # s₁ (middle linear)
                1.0,   # s₂ (high saturation ~= x)
                0.0,   # c₀
                0.0,   # c₁
                0.0,   # c₂
            ]

            # Optimize
            result = minimize(objective_k3, init_params, method='Nelder-Mead',
                            options={'maxiter': 3000, 'xatol': 1e-6})

            opt_params = result.x
            error_opt = result.fun

            # Original error with K=2 naive (for comparison)
            def objective_tau_k2(tau):
                gate = 1 / (1 + np.exp(-tau * x_np))
                y_pred = gate * x_np
                return np.sqrt(np.mean((y_true - y_pred)**2))

            error_orig = objective_tau_k2(1.702)

            calibrated_config = TSLConfig(
                K=3, mode='soft',
                thresholds=[opt_params[0], opt_params[1]],
                branch_scales=[opt_params[3], opt_params[4], opt_params[5]],
                branch_offsets=[opt_params[6], opt_params[7], opt_params[8]],
                init_sharpness=opt_params[2],
                learnable_sharpness=False
            )

            print(f"  K=2 τ=1.702: RMS error = {error_orig:.6f}")
            print(f"  K=3 optimized: RMS error = {error_opt:.6f}")
            print(f"  Improvement: {(error_orig - error_opt)/error_orig*100:.1f}%")
            print(f"  Params: θ=[{opt_params[0]:.2f}, {opt_params[1]:.2f}], τ={opt_params[2]:.3f}")

        return CalibrationResult(
            layer_name=layer_name,
            activation_type=type(activation_fn).__name__,
            original_config=TSLConfig(K=2, mode='soft', init_sharpness=1.702,
                                     thresholds=[0.0], branch_scales=[0.0, 1.0],
                                     branch_offsets=[0.0, 0.0]),
            calibrated_config=calibrated_config,
            original_error=error_orig,
            calibrated_error=error_opt,
            improvement=(error_orig - error_opt) / error_orig,
            n_samples=len(x_np)
        )

    def calibrate_all_layers(self,
                            model: nn.Module,
                            model_tgl: nn.Module,
                            dataloader,
                            K: int = 2,
                            max_batches: int = 10) -> List[CalibrationResult]:
        """Calibrate all GELU layers"""

        # Collect data
        self.collect_preactivations(model, model_tgl, dataloader, max_batches=max_batches)

        # Calibrate each layer
        results = []
        for name in self.calibration_data.keys():
            module = model.get_submodule(name)

            # Get activation function
            if isinstance(module, nn.GELU):
                activation_fn = nn.GELU()
            elif isinstance(module, nn.SiLU):
                activation_fn = nn.SiLU()
            else:
                continue

            result = self.calibrate_tau(name, activation_fn, K=K)
            results.append(result)

        return results

    def apply_calibration(self,
                         model_tgl: nn.Module,
                         calibration_results: List[CalibrationResult]):
        """
        Apply calibrated parameters to TGL model.

        For K=2: Updates τ
        For K=3: Replaces entire module (θ, τ, s, c all change)
        """
        print("\nApplying calibration...")

        for result in calibration_results:
            try:
                cal = result.calibrated_config

                # If K changed (K=2 → K=3), replace entire module
                if cal.K != result.original_config.K:
                    print(f"  {result.layer_name}: Upgrading K={result.original_config.K} → K={cal.K}")

                    # Create new TSL module with calibrated config
                    from tg.tsl_core import TSL
                    new_tsl = TSL(cal)

                    # Get device from original module
                    tsl_module = model_tgl.get_submodule(result.layer_name)
                    device = next(tsl_module.parameters()).device
                    new_tsl = new_tsl.to(device)

                    # Replace in parent
                    if '.' in result.layer_name:
                        parent_name, child_name = result.layer_name.rsplit('.', 1)
                        parent = model_tgl.get_submodule(parent_name)
                        setattr(parent, child_name, new_tsl)
                    else:
                        setattr(model_tgl, result.layer_name, new_tsl)

                    print(f"    → K={cal.K}, τ={cal.init_sharpness:.3f}, "
                          f"θ={cal.thresholds}")

                else:
                    # Same K: update parameters in-place
                    tsl_module = model_tgl.get_submodule(result.layer_name)

                    # Update sharpness (τ)
                    if hasattr(tsl_module, 'gate') and hasattr(tsl_module.gate, 'log_sharpness'):
                        tsl_module.gate.log_sharpness.data = torch.tensor(
                            np.log(cal.init_sharpness))

                    # Update thresholds
                    if hasattr(tsl_module, 'thresholds'):
                        new_thresh = torch.tensor(
                            cal.thresholds if isinstance(cal.thresholds, list)
                            else [cal.thresholds], dtype=torch.float32)
                        device = tsl_module.thresholds.device
                        if isinstance(tsl_module.thresholds, nn.Parameter):
                            tsl_module.thresholds.data = new_thresh.to(device)
                        else:
                            tsl_module.thresholds = new_thresh.to(device)

                    # Update scales
                    if hasattr(tsl_module, 'scales'):
                        new_scales = torch.tensor(
                            cal.branch_scales if isinstance(cal.branch_scales, list)
                            else [cal.branch_scales], dtype=torch.float32)
                        device = tsl_module.scales.device
                        if isinstance(tsl_module.scales, nn.Parameter):
                            tsl_module.scales.data = new_scales.to(device)
                        else:
                            tsl_module.scales = new_scales.to(device)

                    # Update offsets
                    if hasattr(tsl_module, 'offsets'):
                        new_offsets = torch.tensor(
                            cal.branch_offsets if isinstance(cal.branch_offsets, list)
                            else [cal.branch_offsets], dtype=torch.float32)
                        device = tsl_module.offsets.device
                        tsl_module.offsets = new_offsets.to(device)

                    print(f"  {result.layer_name}: τ={cal.init_sharpness:.3f}")

            except Exception as e:
                print(f"  ERROR updating {result.layer_name}: {e}")
                import traceback
                traceback.print_exc()

        print("Calibration applied!")
