# Export a denoising step

AxonMill isolates the stateless tensor computation of one diffusion step for offline inspection and rewriting. The engine supplies the noisy sample and the time embedding, owns the recurrence and schedules the next step. No engine sources or CUDA runtime are needed to export on CPU.

Use a trusted local Diffusers DDPM CIFAR-10 32 checkpoint with FP32 safetensors. The tested environment used PyTorch 2.14, Diffusers 0.37.0, ONNX 1.24 and safetensors. Run the exporter in its own process because it temporarily registers Torch ONNX symbolics.

```sh
python -m axonmill.compilers.export_denoiser "$CHECKPOINT" "$EXPORTS"
```

Both denoiser.pt2 and denoiser.onnx contain weights. Keep these files outside Git. Inputs are sample [1,3,32,32] and code [1,128] in FP32. Output is predicted noise with the sample shape. The adapter retains the original UNet forward, supplies precomputed positional codes and expresses the single-head attention projections as spatial 1×1 convolutions. Torch uses denoise::attention. ONNX uses opset 17 and muxrt.denoise version 1 for GroupNorm (32 groups, epsilon 1e-6), SiLU and Attention (NCHW Q/K/V, scale 1/16, unmasked softmax over positions). A generic ONNX runtime needs definitions for these operators.

With seed 7 and timesteps 0, 123 and 999 the reloaded Torch export differed from the unmodified Diffusers model by at most 1.67e-6, 1.91e-6 and 9.54e-7 in absolute value. Each probe must pass torch.testing.assert_close with absolute and relative tolerances of 1e-4. ONNX is checked structurally. MuxRT's denoise_import replay checks both imports against the same checkpoint and native descriptor. Neither check establishes a speedup or a distributional image quality result.
