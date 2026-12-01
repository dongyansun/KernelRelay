#!/usr/bin/env python3
"""Serial, paired local-Qwen comparison. No paid provider is used."""
import argparse
import hashlib
import json
from pathlib import Path

from runner import parser, run_trial, ROOT, dump


def report(output):
    rows = []
    for directory in sorted(output.iterdir()):
        path = directory / 'result.json'
        if directory.is_dir() and path.exists():
            r = json.loads(path.read_text())
            if r.get('run_id') == directory.name:
                rows.append(r)
    lines = ['# KernelRelay debate: local Qwen development pilot', '',
        'One run per condition per workload; this is exploratory, not a statistical superiority claim.',
        'Same frozen source history, qualified initial kernel, model, decoding seed, candidate cap and soft token/time thresholds within each pair.',
        'Debate adds critic and strategist-response calls. Actual compute is not equalized; overhead is reported.', '',
        '| Workload | Method | Final valid | Valid generated / generated | Selected kernel (µs) | Speedup vs SGLang | Model calls | Tokens | Search (s) |',
        '|---|---|---|---|---|---|---|---|---|']
    def num(value, fmt='.2f'):
        return format(value, fmt) if isinstance(value, (int, float)) else '—'
    for r in rows:
        lines.append('| ' + ' | '.join([
            r['family'], 'Relay + debate' if r.get('debate') else 'Relay',
            'yes' if r.get('correct') else 'no',
            f"{r.get('correct_generated_candidates', 0)} / {r.get('generated_candidates', 0)}",
            num(r.get('best_latency_us')), num(r.get('speedup')),
            str(r.get('model_calls')), str(r.get('tokens')), num(r.get('search_elapsed_s'), '.1f')]) + ' |')
    lines += ['', 'Final correctness includes fallback to the validated starting kernel; it does not mean every generated edit passed.',
        'Latency covers the complete extension/API call between CUDA events, including launch overhead. Final measurements use three repetitions with 100 samples each.',
        'Wall time includes qualification, compilation, evaluation and model inference; it is not kernel execution latency.',
        'No NCU profiling is used. Debate claims are hypotheses until checked by the unchanged trusted evaluator.']
    (output / 'results.md').write_text('\n'.join(lines) + '\n')
    dump(output / 'summary.json', rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--report-only', action='store_true')
    opts = p.parse_args()
    output = opts.output.resolve()
    if opts.report_only:
        report(output)
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty pilot directory')
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, family in enumerate(['silu', 'rms', 'merge']):
        for debate in ([False, True] if i % 2 == 0 else [True, False]):
            bank = ROOT / f'results/astra-qwen-dev02/source-{family}/source_bank.json'
            argv = ['--family', family, '--variant', 'relay', '--output', str(output / (family + ('-debate' if debate else '-control'))),
                '--historical-bank', str(bank), '--rounds', '3', '--seed', str(7300 + i),
                '--token-budget', '100000', '--search-seconds', '900',
                '--ssh-address', 'GPU_HOST_ADDRESS',
                '--remote-python', '/dev/shm/jack-kernelrelay-astra-env-20261105/run-python']
            if debate:
                argv.append('--debate')
            jobs.append({'argv': argv, 'bank_sha256': hashlib.sha256(bank.read_bytes()).hexdigest()})
    dump(output / 'manifest.json', {'phase': 'local_qwen_debate_development', 'repeats': 1,
        'comparison': 'incremental effect and cost of one critic/rebuttal exchange in KernelRelay',
        'not_isolated': 'Extra calls versus debate structure are not separately isolated; no self-refinement control.',
        'jobs': jobs})
    if not opts.execute:
        print(json.dumps(jobs, indent=2))
        return
    try:
        for job in jobs:
            args = parser().parse_args(job['argv'])
            bank = Path(args.historical_bank[0])
            if hashlib.sha256(bank.read_bytes()).hexdigest() != job['bank_sha256']:
                raise ValueError('Frozen source bank changed')
            print('START ' + Path(args.output).name, flush=True)
            result = run_trial(args)
            print(json.dumps({k: result.get(k) for k in ['run_id', 'correct', 'best_latency_us', 'generated_candidates', 'correct_generated_candidates', 'model_calls', 'tokens', 'search_elapsed_s']}), flush=True)
            report(output)
    finally:
        report(output)


if __name__ == '__main__':
    main()
