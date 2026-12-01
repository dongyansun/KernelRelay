"""Public Astra fixture contracts, transcribed from its pinned test scripts.

Upstream: Anjiang-Wei/Astra 34380e20a6714794202c0079d397b00c1b71b6f2.
The upstream README declares Apache-2.0. The upstream files remain unmodified.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASTRA = ROOT / 'vendor/Astra'
UPSTREAM_COMMIT = '34380e20a6714794202c0079d397b00c1b71b6f2'
FLAGS = ['-O3', '--use_fast_math', '-std=c++17']
SHAPES = {
    'rms': [(128, 4096), (256, 4096), (1024, 4096), (2048, 8192),
            (128, 11008), (256, 13824), (512, 14336), (1024, 8192)],
    'silu': [(16, 4096), (32, 5120), (32, 8192), (16, 12288), (64, 8192)],
    'merge': [(512, 32, 256), (512, 40, 128), (768, 32, 256),
              (768, 40, 128), (512, 64, 128)],
}
DTYPES = {'rms': ['fp32'], 'silu': ['fp16', 'bf16'], 'merge': ['fp16', 'bf16']}
EXPORTS = {'rms': 'sgl_fused_add_rmsnorm', 'silu': 'sgl_silu_mul', 'merge': 'merge_state'}
SOURCES = {
    'rms': {'v1': 'test/rms/rms_v1.cu', 'ultimate': 'test/rms/rms_ultimate.cu'},
    'silu': {'v1': 'test/silu/silu_mul_v1.cu', 'ultimate': 'test/silu/silu_mul_ultimate.cu'},
    'merge': {'v1': 'test/merge/merge_v1.cu', 'ultimate': 'test/merge/merge_ultimate.cu'},
}
TEST_SCRIPTS = {'rms': 'test/rms/rmsnorm_test.py', 'silu': 'test/silu/test_silu.py',
                'merge': 'test/merge/merge_test.py'}


def cases(family):
    return [{'case_id': family + '-' + dtype + '-' + 'x'.join(map(str, shape)),
             'family': family, 'dtype': dtype, 'shape': list(shape)}
            for dtype in DTYPES[family] for shape in SHAPES[family]]


def specification(family, contract='sgl_full'):
    common = {
        'family': family, 'contract': contract, 'export': EXPORTS[family],
        'cases': cases(family), 'contiguous_cuda_tensors': True,
        'input_values_vary': True, 'stream': 'current PyTorch CUDA stream',
        'compile_cuda_flags': FLAGS,
        'timing': '20 warmups, 100 individual CUDA-event measurements; latency in microseconds',
        'prohibited': ['test-data special cases', 'host reads of input values',
                       'external files or private evaluator access', 'changing numerical contract'],
    }
    if family == 'rms':
        common.update(signature='sgl_fused_add_rmsnorm(input, residual, weight, eps, enable_pdl)',
            inputs='input/residual FP32[B,D], weight FP32[D], eps=1e-5, enable_pdl=False',
            formula='z=FP32(input+residual); input <- z*rsqrt(mean(z*z)+eps)*weight',
            mutation=('input and residual are updated; residual <- z' if contract == 'sgl_full'
                      else 'input updated; residual unchanged, matching Astra public v1/ultimate'),
            immutable=['weight'], rtol=1e-5, atol=1e-6,
            caveat='Public Astra tests check input only; SGL fused_add_rmsnorm also updates residual. Both qualifications are reported separately.')
    elif family == 'silu':
        common.update(signature='sgl_silu_mul(input, output)',
            inputs='input FP16 or BF16[B,2D] concatenates activation and gate; output same dtype[B,D]',
            formula='output <- cast(input[:,:D] / (1+exp(-input[:,:D])) * input[:,D:])',
            mutation='only provided output is written', immutable=['input'],
            public_input_distribution='Gaussian activation[B,D], Gaussian gate[D] broadcast across rows',
            tolerances={'fp16': {'rtol': 1e-2, 'atol': 5e-3}, 'bf16': {'rtol': 2e-2, 'atol': 1e-2}})
    else:
        common.update(signature='merge_state(v_a, s_a, v_b, s_b, v_out, s_out)',
            inputs='values FP16/BF16[N,H,D]; scores FP32[N,H]; preallocated outputs with matching types/shapes',
            formula='m=max(sa,sb); a=exp2(sa-m); b=exp2(sb-m); vout=cast((a*va+b*vb)/(a+b)); sout=log2(a+b)+m',
            mutation='only v_out and s_out written', immutable=['v_a', 's_a', 'v_b', 's_b'],
            score_log_base=2,
            tolerances={'fp16': {'rtol': 1e-2, 'atol': 5e-3}, 'bf16': {'rtol': 2e-2, 'atol': 1e-2},
                        'scores': {'rtol': 1e-6, 'atol': 1e-6}},
            timing_caveat='Trial preallocates outputs for both SGL and extension. The original public script allocated SGL outputs; this difference is explicit.')
    return common
