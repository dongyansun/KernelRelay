#!/usr/bin/env python3
"""Build an isolated next-version bank. No model/GPU calls or active-bank writes."""
import hashlib
import json
from pathlib import Path
import subprocess
from prior_bank import (ROOT, COMMIT, SOURCE_FILE, MEASURED_FILE, STUDY,
                        STATE_MAP, convert_priors, combine_records, file_sha, canonical_hash)

HERE = Path(__file__).resolve().parent


def build():
    revision = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/KernelBlaster'),
                                        'rev-parse', 'HEAD'], text=True).strip()
    if revision != COMMIT:
        raise ValueError('Local KernelBlaster revision does not match pinned provenance')
    source_sha, measured_sha = file_sha(SOURCE_FILE), file_sha(MEASURED_FILE)
    pinned_bytes = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/KernelBlaster'),
                                            'show', COMMIT + ':' + str(SOURCE_FILE.relative_to(ROOT / 'vendor/KernelBlaster'))])
    if hashlib.sha256(pinned_bytes).hexdigest() != source_sha:
        raise ValueError('Working-tree strategy JSON differs from the pinned Git source')
    freeze = json.loads((STUDY / 'freeze.json').read_text())
    if measured_sha != freeze['experience_bank_sha256']:
        raise ValueError('Source bank no longer matches pilot freeze')
    source = json.loads(SOURCE_FILE.read_text())
    measured = json.loads(MEASURED_FILE.read_text())
    priors = convert_priors(source, source_sha)
    combined = combine_records(measured, priors)
    if len(priors) != 73 or len(measured) != 12 or len(combined) != 85:
        raise ValueError('Unexpected source counts; review before producing a new bank')
    output = HERE / 'artifacts'
    output.mkdir(exist_ok=True)
    for name, records in [('expert_priors.json', priors), ('next_bank.json', combined)]:
        (output / name).write_text(json.dumps(records, indent=2) + '\n')
    manifest = {
        'status': 'isolated_next_version_offline_only',
        'connected_to_live_controller': False,
        'counts': {'expert_priors': len(priors), 'measured_records': len(measured), 'combined': len(combined)},
        'upstream_commit': revision, 'upstream_source_sha256': source_sha,
        'measured_source_path': str(MEASURED_FILE.relative_to(ROOT)),
        'measured_source_sha256': measured_sha, 'matches_pilot_freeze': True,
        'measured_records_preserved_exactly': combined[:len(measured)] == measured,
        'bank_canonical_sha256': canonical_hash(combined),
        'next_bank_file_sha256': file_sha(output / 'next_bank.json'),
        'state_mapping': STATE_MAP,
        'mapping_status': 'KernelRelay coarse retrieval heuristic; not a fine-grained target diagnosis',
        'active_bank_unchanged': measured_sha == file_sha(MEASURED_FILE),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    build()
