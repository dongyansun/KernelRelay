# Standalone CUDA contract

Every candidate is a CUDA source file defining this host entry point:

```cpp
extern "C" void launch(const float* x, const float* residual, const float* weight,
 float* y, float* residual_out, float* scratch,
 int B, int D, int x_row_stride, int x_col_stride,
 int residual_row_stride, int output_row_stride,
 int layout, float eps, cudaStream_t stream);
```

Include `<cuda_runtime.h>`. Launch all device work on `stream`, and return without host synchronization. Do not allocate, copy, time, inspect input data on the CPU, or modify any input or padding. `scratch` has B floats; other storage cannot be assumed. The evaluator compiles with `-O3 -arch=sm_86 -lineinfo` and does not enable global fast-math. Candidates may use intrinsics if correctness passes.

RMS: `z[b,d] = float32(x[b*x_row_stride+d*x_col_stride] + residual[b*residual_row_stride+d])`; `y[b*output_row_stride+d] = z[b,d] * rsqrt(mean_d(z^2)+eps) * weight[d]`; write `residual_out[b*output_row_stride+d] = z[b,d]`. Output normalization uses FP32 arithmetic, CPU oracle accumulates the rounded FP32 z squares in FP64. Tolerances are atol=2e-5, rtol=2e-4 for y; residual_out must match atol=1e-6, rtol=1e-6. eps=1e-6. Neither input may be modified. This explicit out-of-place adapter requires two outputs and is not the original SGLang in-place API.

SiLU: layout 0 is concatenated input `[x_0..x_D-1,g_0..g_D-1]`; layout 1 is interleaved `[x_0,g_0,x_1,g_1,...]`. Multiply all logical column offsets by x_col_stride and add b*x_row_stride. Write `y[b*output_row_stride+d] = x_d/(1+exp(-x_d))*g_d`. Ignore residual/weight/scratch; residual_out must remain unchanged. Same y tolerances. Inputs and output padding must be preserved.

A task fixes shape/layout/dtype but not values. Search and held-out validation use independent deterministic random seeds and five value distributions including zeros, small values, cancellation/extreme mixed inputs. The output buffers start with sentinel values; validation examines every output and padding element. Kernel timings exclude compilation, correctness checks, host launch-loop overhead through CUDA graph replay, and profiling. Run controller separately records these optimization costs.

Source programs reproduce the core computational structure of Astra's public v1 examples, with a common standalone wrapper and explicit output contract. The source RMS assumes unit column stride; source SiLU assumes concatenated layout. Baselines are deterministic generalizations that honor target strides/layout. These are Astra-derived baselines, not exact SGLang runtimes and not agent-produced results. Both source examples and target-compatible deterministic baselines are intentionally simple; later publication claims require strong expert/tuned runtime comparisons.
