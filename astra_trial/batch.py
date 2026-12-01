"""Serial nine-run local-Qwen trial. Prints commands unless --execute is set.

Execution requires successful strict SGL baseline/seed qualification for all
source and target cases. Remote code synchronization and environment setup must
precede this command. Existing result directories are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
FAMILIES = ('rms', 'silu', 'merge')
CASES = {
    'rms': ('rms-fp32-128x4096', 'rms-fp32-1024x8192'),
    'silu': ('silu-fp16-16x4096', 'silu-fp16-32x8192'),
    'merge': ('merge-fp16-512x40x128', 'merge-fp16-768x32x256'),
}
INITIAL_SOURCES = {
    'rms': HERE / 'evaluation/fixtures/rms_v1_sgl_contract.cu',
    'silu': HERE.parent / 'vendor/Astra/test/silu/silu_mul_v1.cu',
    'merge': HERE.parent / 'vendor/Astra/test/merge/merge_v1.cu',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def commands(args):
    output = Path(args.output).resolve()
    common = ['--rounds', '5', '--contract', 'sgl_full', '--merge-outputs', 'preallocated',
              '--model', args.model, '--base-url', args.base_url, '--ssh-host', args.ssh_host,
              '--remote-root', args.remote_root, '--remote-python', args.remote_python]
    if args.ssh_address:
        common += ['--ssh-address', args.ssh_address]
    steps = []
    for family in FAMILIES:
        run_id = 'source-' + family
        argv = [sys.executable, str(HERE / 'runner.py'), '--family', family,
                '--variant', 'source', '--output', str(output / run_id), '--seed', str(args.seed), *common]
        steps.append({'run_id': run_id, 'family': family, 'variant': 'source', 'argv': argv})
    # Alternate target ordering by family; each pair uses the same generation seed.
    # The complete source bank is frozen before any target call.
    for index, family in enumerate(FAMILIES):
        for variant in (('astra_style', 'relay') if index % 2 == 0 else ('relay', 'astra_style')):
            run_id = 'target-' + family + '-' + variant
            argv = [sys.executable, str(HERE / 'runner.py'), '--family', family,
                    '--variant', variant, '--output', str(output / run_id),
                    '--seed', str(args.seed + 100 + index), *common]
            if variant == 'relay':
                argv += ['--historical-bank', str(output / ('source-' + family) / 'source_bank.json')]
            steps.append({'run_id': run_id, 'family': family, 'variant': variant, 'argv': argv})
    return steps


def qualification(directory):
    records = {}
    for family in FAMILIES:
        path = Path(directory) / family / 'result.json'
        record = json.loads(path.read_text())
        if not (record.get('phase') == 'qualification' and record.get('family') == family
                and record.get('correct') is True and record.get('status') == 'valid'
                and record.get('contract') == 'sgl_full'
                and record.get('merge_baseline_outputs') == 'preallocated'):
            raise ValueError('Missing successful strict qualification for ' + family)
        if record.get('code_sha256') != digest(INITIAL_SOURCES[family]):
            raise ValueError('Qualification does not match the common initial source for ' + family)
        observed = {case['case_id'] for case in record.get('cases', []) if case.get('correct') is True}
        if not set(CASES[family]).issubset(observed):
            raise ValueError('Qualification must include source and target cases for ' + family)
        environment = record.get('environment', {})
        if list(environment.get('capability', [])) != [8, 6]:
            raise ValueError('This cohort is fixed to SM86; qualify a new protocol for different hardware')
        if not environment.get('sgl_kernel', {}).get('version'):
            raise ValueError('Qualification lacks the real SGL kernel package identity')
        if record.get('evaluator_sha256') != digest(HERE / 'evaluation/evaluate.py'):
            raise ValueError('Evaluator changed after qualification')
        if record.get('contracts_sha256') != digest(HERE / 'evaluation/contracts.py'):
            raise ValueError('Contracts changed after qualification')
        records[family] = {'path': str(path.resolve()), 'sha256': digest(path), 'environment': environment}
    return records


def sources_hashes():
    paths = [HERE / p for p in ['runner.py', 'roles_adapter.py', 'protocol.md', 'batch.py',
             'evaluation/evaluate.py', 'evaluation/contracts.py', 'evaluation/fixtures/rms_v1_sgl_contract.cu']]
    paths += [HERE.parent / 'model_client.py', HERE.parent / 'vendor/Astra/prompts.py']
    paths += list(INITIAL_SOURCES.values())
    return {str(p): digest(p) for p in paths}


def execute(args):
    steps = commands(args)
    if not args.execute:
        for step in steps:
            print(shlex.join(step['argv']))
        return
    if not args.qualification_dir:
        raise ValueError('--qualification-dir is required before execution')
    qualified = qualification(args.qualification_dir)
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory; existing trials are preserved')
    with urllib.request.urlopen(args.base_url.rstrip('/') + '/models', timeout=10) as response:
        models = json.load(response)
    if args.model not in {item.get('id') for item in models.get('data', [])}:
        raise ValueError('The intended local Qwen model is not served at this endpoint')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'running', 'provider': 'local_http_qwen', 'qualification': qualified,
                'sources': sources_hashes(), 'steps': steps, 'completed': [], 'frozen_source_banks': {}}
    save(output / 'batch_manifest.json', manifest)
    try:
        for step in steps:
            if sources_hashes() != manifest['sources']:
                raise RuntimeError('Trial code/protocol changed during execution')
            for bank, expected in manifest['frozen_source_banks'].items():
                if digest(bank) != expected:
                    raise RuntimeError('Frozen source bank changed during target evaluation')
            print('Running ' + step['run_id'], flush=True)
            log = output / (step['run_id'] + '.console.log')
            with log.open('w') as stream:
                result = subprocess.run(step['argv'], stdout=stream, stderr=subprocess.STDOUT)
            result_path = output / step['run_id'] / 'result.json'
            if result.returncode or not result_path.exists():
                raise RuntimeError('Run stopped; preserve the attempt and inspect ' + str(log))
            row = json.loads(result_path.read_text())
            manifest['completed'].append({'run_id': step['run_id'], 'result_sha256': digest(result_path),
                                          'status': row.get('status'), 'correct': row.get('correct')})
            if step['variant'] == 'source':
                bank = output / step['run_id'] / 'source_bank.json'
                if not bank.exists() or not row.get('correct'):
                    raise RuntimeError('Source run did not produce a validated implementation; stop before targets')
                manifest['frozen_source_banks'][str(bank)] = digest(bank)
            save(output / 'batch_manifest.json', manifest)
        manifest['status'] = 'complete'
    except Exception as error:
        manifest['status'] = 'interrupted'
        manifest['error'] = str(error)
        raise
    finally:
        save(output / 'batch_manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--remote-python', required=True)
    parser.add_argument('--remote-root', default='/path/to/kernelrelay')
    parser.add_argument('--ssh-host', default='user@gpu-host')
    parser.add_argument('--ssh-address', help='Optional DNS-verified address; retains the hostname SSH host key')
    parser.add_argument('--base-url', default='http://127.0.0.1:18080/v1')
    parser.add_argument('--model', default='kernelrelay-qwen3-coder-q4km')
    parser.add_argument('--seed', type=int, default=1105)
    parser.add_argument('--qualification-dir')
    parser.add_argument('--execute', action='store_true')
    execute(parser.parse_args())
