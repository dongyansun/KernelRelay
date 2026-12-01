#!/usr/bin/env python3
"""Replay only recorded queries against v1 and the isolated next-version bank."""
import collections
import datetime
import json
from pathlib import Path
from prior_bank import ROOT, STUDY, MEASURED_FILE, NextVersionBank, file_sha
from memory import ExperienceBank
from run import task_spec, profile_query

HERE = Path(__file__).resolve().parent


def read_json(path, consumed):
    payload = path.read_bytes()
    import hashlib
    consumed[str(path.relative_to(ROOT))] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def replay():
    consumed, skipped, rows = {}, [], []
    manifest = read_json(HERE / 'artifacts/manifest.json', consumed)
    next_path = HERE / 'artifacts/next_bank.json'
    if file_sha(next_path) != manifest['next_bank_file_sha256']:
        raise ValueError('Next-version bank differs from its build manifest')
    before_sha = file_sha(MEASURED_FILE)
    if before_sha != manifest['measured_source_sha256']:
        raise ValueError('Pilot historical bank changed since isolated build')
    v1 = ExperienceBank(read_json(MEASURED_FILE, consumed))
    v2 = NextVersionBank(read_json(next_path, consumed))
    for selection_path in sorted(STUDY.glob('study-*/step-*-retrieval.json')):
        run_dir = selection_path.parent
        try:
            config = read_json(run_dir / 'config.json', consumed)
            if config['variant'] not in ('M2', 'M2-random', 'S2'):
                continue
            selected = read_json(selection_path, consumed)
            step = int(selection_path.name.split('-')[1])
            child_id = f'candidate-{step:02d}'
            transitions_path = run_dir / 'transitions.json'
            transitions = read_json(transitions_path, consumed) if transitions_path.exists() else []
            matches = [r for r in transitions if r.get('child_candidate_id') == child_id]
            _, spec = task_spec(config['task'])
            parent_hash = None
            if len(matches) == 1:
                transition = matches[0]
                diagnosis = transition['diagnosis']
                query_source = 'exact_recorded_transition_diagnosis'
                query_path = str(transitions_path.relative_to(ROOT))
                parent_id = transition.get('parent_candidate_id')
                parent_hash = transition.get('parent_code_hash')
            elif step == 1:
                initial = next((run_dir / name / 'result.json' for name in ('seed', 'retrieved_source')
                                if (run_dir / name / 'result.json').exists()), None)
                if initial is None:
                    skipped.append({'run': run_dir.name, 'step': step, 'reason': 'no recorded initial parent profile'})
                    continue
                diagnosis = profile_query(read_json(initial, consumed), spec)
                query_source = 'derived_only_from_actual_initial_parent_profile'
                query_path = str(initial.relative_to(ROOT))
                parent_id = initial.parent.name
            else:
                skipped.append({'run': run_dir.name, 'step': step,
                                'reason': 'no exact transition query; later parent state is not guessed'})
                continue
            first = v1.retrieve(spec, diagnosis, mode='matched', k=2)
            second = v2.retrieve(spec, diagnosis, mode='matched', k=2)
            first_ids = [r['experience_id'] for r in first['records']]
            second_ids = [r['experience_id'] for r in second['records']]
            observed_ids = [r['experience_id'] for r in selected['records']]
            rank_by_id = {rid: rank for rank, rid in enumerate(second['ranked_ids'], 1)}
            priors = sorted((rid for rid in second['eligible_ids'] if rid.startswith('kb_prior_')),
                            key=lambda rid: rank_by_id[rid])
            measured_ids = [rid for rid in second['eligible_ids'] if not rid.startswith('kb_prior_')]
            best_prior_score = max((second['scores'][rid]['total'] for rid in priors), default=None)
            best_measured_score = max((second['scores'][rid]['total'] for rid in measured_ids), default=None)
            history_path = run_dir / 'history.json'
            history = read_json(history_path, consumed) if history_path.exists() else []
            events = [event for event in history if event.get('candidate') == step]
            rows.append({
                'run': run_dir.name, 'task': config['task'], 'variant': config['variant'], 'step': step,
                'query_source': query_source, 'query_path': query_path, 'parent_candidate_id': parent_id,
                'query_file_sha256_at_read': consumed[query_path],
                'parent_code_hash': parent_hash, 'diagnosis': diagnosis,
                'offline_comparison': 'v1 matched top-2 vs v2 matched top-2 on the same recorded query',
                'observed_mode': selected['mode'], 'observed_selected_ids': observed_ids,
                'observed_agent_reported_used_ids': events[0].get('used') if len(events) == 1 else None,
                'use_label': 'agent self-report, not verification that a transformation was applied',
                'v1_matched_ids': first_ids, 'v2_matched_ids': second_ids,
                'overlap_count': len(set(first_ids) & set(second_ids)),
                'same_ordered_selection': first_ids == second_ids,
                'v1_replays_observed_matched_selection': first_ids == observed_ids if selected['mode'] == 'matched' else None,
                'v2_selected_evidence_kinds': [r['evidence_kind'] for r in second['records']],
                'v1_eligible_count': len(first['eligible_ids']), 'v2_eligible_count': len(second['eligible_ids']),
                'v2_eligible_expert_prior_count': len(priors),
                'score_bias_diagnostic': {
                    'max_expert_prior_score': best_prior_score,
                    'max_measured_record_score': best_measured_score,
                    'measured_minus_prior_max_score': best_measured_score - best_prior_score
                        if best_measured_score is not None and best_prior_score is not None else None,
                    'structural_advantage': 'Measured records may receive family=1 and exact task-feature '
                        'bonuses; generic priors receive neither. No prior-specific boost is applied.',
                    'interpretation': 'Selection rank is policy behavior, not validation that measured '
                        'records are more applicable, more accurate, or better optimization advice.',
                },
                'v2_selected_scores': {rid: second['scores'][rid] for rid in second_ids},
                'top_expert_priors': [{'experience_id': rid, 'rank': rank_by_id[rid],
                                      'score': second['scores'][rid]} for rid in priors[:5]],
            })
        except (json.JSONDecodeError, FileNotFoundError) as error:
            # A live controller may be replacing a file while we take a snapshot.
            # Skip incomplete artifacts; never wait on or alter the controller.
            skipped.append({'run': run_dir.name, 'file': selection_path.name,
                            'reason': f'incomplete live snapshot: {type(error).__name__}'})
    if file_sha(MEASURED_FILE) != before_sha:
        raise ValueError('Historical bank changed during read-only replay')
    selected_kinds = collections.Counter(kind for row in rows for kind in row['v2_selected_evidence_kinds'])
    summary = {
        'query_events': len(rows), 'runs': len({row['run'] for row in rows}),
        'tasks': sorted({row['task'] for row in rows}),
        'query_sources': dict(collections.Counter(row['query_source'] for row in rows)),
        'v2_selected_record_slots_by_evidence_kind': dict(selected_kinds),
        'same_ordered_top2_events': sum(row['same_ordered_selection'] for row in rows),
        'events_with_any_prior_selected': sum('expert_prior' in row['v2_selected_evidence_kinds'] for row in rows),
        'observed_matched_reconstruction_mismatches': sum(row['v1_replays_observed_matched_selection'] is False for row in rows),
        'skipped_unreconstructable_or_incomplete_events': len(skipped),
        'active_bank_unchanged': file_sha(MEASURED_FILE) == before_sha,
    }
    output = {
        'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'next_version_offline_query_replay_only',
        'claims_not_established': ['target correctness', 'target speedup', 'optimization success', 'causal experience use'],
        'summary': summary, 'queries': rows, 'skipped': skipped, 'input_snapshot_sha256': consumed,
    }
    (HERE / 'artifacts/offline_replay.json').write_text(json.dumps(output, indent=2) + '\n')
    lines = ['# Next-version offline retrieval replay', '',
             'No model or GPU calls were made. These selections do not establish correctness, speedup or optimization benefit.',
             'The running 32-run pilot uses its original frozen bank. This is a separate candidate bank and policy replay.', '',
             f'- Bank: 12 unchanged measured records + 73 unmeasured expert priors = 85 records.',
             f'- Replayed {len(rows)} actual query events across {summary["runs"]} runs and {len(summary["tasks"])} tasks.',
             f'- Selected expert-prior slots: {selected_kinds.get("expert_prior", 0)}; measured-observation slots: {selected_kinds.get("measured", 0)}.',
             f'- Same ordered top-2 as v1: {summary["same_ordered_top2_events"]}/{len(rows)} events.',
             f'- Observed matched-selection reconstruction mismatches: {summary["observed_matched_reconstruction_mismatches"]}.',
             f'- Skipped events without a safely reconstructable query: {len(skipped)}.', '',
             'Queries come from recorded transition diagnoses (with parent candidate and code hash), or the actual initial parent profile for step 1. Later missing parent states are never inferred. Several events may share a query; this count is not a count of independent workloads.', '',
             '| Task | Query events | Events selecting a prior | Same ordered top-2 | Best prior rank range |',
             '|---|---:|---:|---:|---|']
    for task in summary['tasks']:
        subset = [row for row in rows if row['task'] == task]
        ranks = [row['top_expert_priors'][0]['rank'] for row in subset if row['top_expert_priors']]
        lines.append(f'| {task} | {len(subset)} | {sum("expert_prior" in row["v2_selected_evidence_kinds"] for row in subset)} | '
                     f'{sum(row["same_ordered_selection"] for row in subset)} | {min(ranks)}–{max(ranks)} |')
    lines += ['', 'The score structurally favors measured records that share family and task features: e.g. memory-bound RMS history receives bottleneck 4 + family 1 + features 2 = 7 even for an invalid historical patch, while a generic matching expert prior receives 4. Unknown-query records receive no bottleneck match, but specific history still receives family/feature bonuses. The JSON reports maximum prior and measured scores per query. No prior-specific boost is applied. An unchanged top-2 is policy behavior, not evidence that the old records are more applicable, more accurate, or better advice, nor that expert rules are ineffective.', '',
              'The JSON records every selected ID, score component, top prior rank, input file hash and observed selection. Agent-reported used IDs are retained as self-reports only.']
    (HERE / 'artifacts/offline_replay.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, indent=2))
    return output


if __name__ == '__main__':
    replay()
