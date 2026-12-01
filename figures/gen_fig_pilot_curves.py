#!/usr/bin/env python3
"""Plot recorded E1 search checkpoints, without inferring unlogged acquisition times.

Requires matplotlib. No model inference or GPU evaluation is performed.
The final independently validated performance is reported by report.py, not here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('kernelrelay_report', ROOT / 'report.py')
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)
TASKS = ('rms_shape', 'rms_strided', 'silu_shape', 'silu_interleaved')
TITLES = {'rms_shape': 'Residual RMSNorm: shape change',
          'rms_strided': 'Residual RMSNorm: strided input',
          'silu_shape': 'SiLU × multiply: shape change',
          'silu_interleaved': 'SiLU × multiply: interleaved input'}
STYLES = {'M0': ('#0072B2', 'o', '--'), 'M1': ('#E69F00', 's', '-.'),
          'M2': ('#009E73', '^', '-')}
LABELS = {'M0': 'M0: no reuse', 'M1': 'M1: code reuse', 'M2': 'M2: code + experience'}


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def positive(value):
    value = report.number(value)
    return value if value is not None and value > 0 else None


def collect_runs(paths, include_running=False):
    files = {p.resolve() for root in paths for p in
             (root.rglob('result.json') if root.is_dir() else [root])}
    runs, _ = report.load_runs(sorted(files), {'development'})
    runs = [r for r in runs if 'E1' in report.parse_experiments(r['experiment'])]
    if include_running:
        for root in paths:
            for path in root.rglob('result.partial.json') if root.is_dir() else []:
                if (path.parent / 'result.json').exists():
                    continue
                row = read_json(path)
                if row.get('phase') != 'development' or 'E1' not in row.get('experiment', []):
                    continue
                row['_source_file'] = str(path.resolve())
                runs.append(row)
    report.validate_cohorts(runs)
    identities = [(r['task_id'], r['variant'], r['repeat']) for r in runs]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate E1 task/variant/repeat; use disjoint result inputs')
    return runs


def extract_trace(run):
    """Reconstruct latest valid archive at each recorded candidate checkpoint.

    Pair remeasurements replace earlier latencies, as in the controller. The
    resulting incumbent can become slower after remeasurement; do not impose a
    monotone running maximum that would preserve an obsolete fast observation.
    """
    directory = Path(run['_source_file']).parent
    history_file = directory / 'history.json'
    history = read_json(history_file, [])
    transition_file = directory / 'transitions.json'
    transitions = {t['child_candidate_id']: t for t in read_json(transition_file, [])}
    reference_file = directory / 'runtime_reference/result.json'
    reference = read_json(reference_file, {})
    baseline = positive(run.get('search_baseline_latency_us')) or positive(reference.get('latency_us'))
    if baseline is None:
        raise ValueError(f'{run["run_id"]}: no recorded search reference latency')
    archive = {}
    source_files = {Path(run['_source_file']), history_file, transition_file, reference_file}
    seed_file = directory / 'retrieved_source/result.json'
    seed = read_json(seed_file, {})
    source_files.add(seed_file)
    if run['variant'] != 'M0' and seed.get('correct') and positive(seed.get('latency_us')):
        archive[seed.get('code_sha256', 'retrieved_source')] = (seed['latency_us'], 'retrieved_source')
    rows, skipped = [], []
    previous_time = previous_tokens = -1.0

    def point(event, kind):
        nonlocal previous_time, previous_tokens
        elapsed = report.number(event.get('elapsed_s'))
        tokens = report.number(event.get('tokens'))
        if elapsed is None or elapsed < 0:
            skipped.append(f'{run["run_id"]}/{event.get("candidate")}: missing recorded elapsed time')
            return
        if elapsed < previous_time or (tokens is not None and tokens < previous_tokens):
            raise ValueError(f'{run["run_id"]}: nonmonotonic checkpoint cost')
        previous_time = elapsed
        if tokens is not None:
            previous_tokens = tokens
        best = min(archive.values(), default=(None, None), key=lambda item: item[0])
        rows.append({'run_id': run['run_id'], 'task_id': run['task_id'], 'variant': run['variant'],
                     'repeat': run['repeat'], 'phase': run['phase'], 'run_status': run['status'],
                     'checkpoint': kind, 'candidate': event.get('candidate'),
                     'candidate_correct': event.get('correct'), 'tokens': tokens, 'elapsed_s': elapsed,
                     'search_reference_latency_us': baseline, 'best_search_latency_us': best[0],
                     'best_search_speedup': baseline / best[0] if best[0] else None,
                     'best_candidate_id': best[1], 'valid_archive_size': len(archive),
                     'source_result': run['_source_file'], 'source_history': str(history_file)})

    for event in history:
        candidate_id = f'candidate-{int(event["candidate"]):02d}'
        transition = transitions.get(candidate_id, {})
        parent_hash = transition.get('parent_code_hash')
        before = positive(transition.get('measured', {}).get('before_latency_us'))
        if transition.get('paired_valid') is True and parent_hash in archive and before:
            archive[parent_hash] = (before, archive[parent_hash][1])
        child_hash = transition.get('child_code_hash', candidate_id)
        latency = positive(event.get('latency_us'))
        if event.get('correct') and latency:
            archive[child_hash] = (latency, candidate_id)
        elif transition.get('paired_valid') is False:
            archive.pop(child_hash, None)
        point(event, 'candidate_measured')

    # A recorded terminal search observation includes any final review-call cost.
    # It adds no independent validation result and no extrapolated budget endpoint.
    if run.get('status') != 'running' and report.number(run.get('search_elapsed_s')) is not None:
        terminal_tokens = run.get('tokens') if run.get('tokens_complete', True) else None
        point({'candidate': run.get('candidate_attempts'), 'tokens': terminal_tokens,
               'elapsed_s': run['search_elapsed_s']}, 'search_end')
    return rows, skipped, [p for p in source_files if p.exists()]


def plot_curves(runs, rows, output, tasks, repeat):
    os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/kernelrelay-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                        'legend.fontsize': 8, 'legend.frameon': False,
                        'axes.spines.top': False, 'axes.spines.right': False,
                        'axes.grid': True, 'grid.alpha': .16, 'grid.linewidth': .6,
                        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
    expected = len(tasks) * len(STYLES)
    complete = sum(r['status'] != 'running' for r in runs)
    preview = complete < expected or any(r['status'] == 'running' for r in runs)
    for axis_key, xlabel, suffix, scale in (
            ('tokens', 'Cumulative model tokens (thousands)', 'tokens', 1000),
            ('elapsed_s', 'Elapsed search time (s)', 'time', 1)):
        fig, axes = plt.subplots(math.ceil(len(tasks) / 2), 2,
                                 figsize=(7.1, 5.5), squeeze=False)
        handles = [Line2D([0], [0], color=c, marker=m, linestyle=s, linewidth=1.6,
                          markersize=4, label=LABELS[v]) for v, (c, m, s) in STYLES.items()]
        for ax, task in zip(axes.flat, tasks):
            notes = []
            for variant, (color, marker, linestyle) in STYLES.items():
                run = next((r for r in runs if r['task_id'] == task and r['variant'] == variant), None)
                points = [p for p in rows if p['task_id'] == task and p['variant'] == variant]
                drawable = [p for p in points if p[axis_key] is not None and p['best_search_speedup'] is not None]
                if drawable:
                    ax.step([p[axis_key] / scale for p in drawable],
                            [p['best_search_speedup'] for p in drawable], where='post',
                            color=color, linestyle=linestyle, marker=marker,
                            linewidth=1.7 if variant == 'M2' else 1.4, markersize=3.6)
                else:
                    state = 'not completed' if run is None else ('no logged valid checkpoint' if run['status'] == 'running' or run.get('correct') else 'no valid kernel')
                    notes.append((f'{variant}: {state}', color))
                if run and run['status'] == 'running' and drawable:
                    notes.append((f'{variant}: in progress', color))
            for i, (note, color) in enumerate(notes):
                ax.text(.03, .98 - .105 * i, note, transform=ax.transAxes, va='top',
                        color=color, fontsize=7, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8, 'pad': 1})
            ax.axhline(1, color='#777777', linestyle=':', linewidth=.8, zorder=0)
            ax.set_title(TITLES.get(task, task), loc='left')
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Best search-valid speedup (×)')
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xlim(left=0)
            values = [p['best_search_speedup'] for p in rows if p['task_id'] == task and p['best_search_speedup'] is not None]
            if values:
                low, high = min(1, *values), max(1, *values)
                span = max(high - low, .2)
                lower, upper = max(0, low - .12 * span), high + .15 * span
                if all(.9 <= value <= 1.1 for value in values):
                    lower, upper = min(lower, .9), max(upper, 1.1)
                ax.set_ylim(lower, upper)
            else:
                ax.set_ylim(.8, 1.2)
        for ax in list(axes.flat)[len(tasks):]:
            ax.set_visible(False)
        title = 'E1 · local Qwen development pilot'
        if preview:
            title += f' · partial ({complete}/{expected} completed)'
        fig.suptitle(title, y=.995, fontsize=11)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .957), ncol=3)
        fig.text(.5, .015, 'Observed search checkpoints; one run per condition. Final held-out results are reported separately.',
                 ha='center', fontsize=7)
        fig.tight_layout(rect=(0, .035, 1, .905), h_pad=1.5, w_pad=1.3)
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'fig_pilot_e1_{suffix}.{extension}', dpi=300,
                        bbox_inches='tight', facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--include-running', action='store_true', help='Explicitly labelled preview from partial snapshots')
    args = parser.parse_args()
    runs = [r for r in collect_runs(args.inputs, args.include_running)
            if r['repeat'] == args.repeat and r['task_id'] in args.tasks]
    rows, warnings, files = [], [], set()
    for run in runs:
        trace, skipped, sources = extract_trace(run)
        rows.extend(trace); warnings.extend(skipped); files.update(sources)
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ['run_id', 'task_id', 'variant', 'repeat', 'phase', 'run_status', 'checkpoint',
              'candidate', 'candidate_correct', 'tokens', 'elapsed_s', 'search_reference_latency_us',
              'best_search_latency_us', 'best_search_speedup', 'best_candidate_id', 'valid_archive_size',
              'source_result', 'source_history']
    with (args.output / 'pilot_e1_trace.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    metadata = {'phase': 'development', 'experiment': 'E1', 'repeat': args.repeat,
                'run_ids': [r['run_id'] for r in runs], 'include_running': args.include_running,
                'skipped_checkpoints': warnings, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'source_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}
    (args.output / 'pilot_e1_trace_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    caveats = '''# E1 pilot search curves

These figures show the local Qwen development pilot, not formal paper results.
Each task/condition has one run; there are no confidence intervals or averages
across independent runs. Missing conditions and runs without a valid kernel are
labelled instead of being assigned zero speedup. Partial previews are explicit.

Each point is a recorded candidate checkpoint or the recorded end of search.
The current archive retains only search-valid kernels. A valid retrieved source
is available at the first recorded checkpoint; its exact acquisition time is not
recorded, so no zero-token/zero-time source point is invented. Unlogged model-format
failure times are skipped rather than interpolated. Step lines connect observed
checkpoints and stop at the last observation, not the nominal budget limit.

The denominator is each run's recorded search reference latency. Paired parent
remeasurements replace earlier archive timings, so a curve may decrease slightly
when a previous optimistic measurement is revised. These are search-time results,
not the independent held-out paired timings in the final tables. A search-valid
kernel can fail held-out validation. Final validation does not change the curves.

Tokens are actual cumulative model usage at the checkpoint. Time starts at the
controller's search start: it includes retrieval, adaptation, model calls and GPU
evaluation, but excludes common reference setup and final validation. Initial bank
construction is a separate cost in the report. Unknown tokens stay blank in the
CSV and are omitted on the token axis; the time-axis point can still be shown.
The recorded search-end point includes any final review call, with no extrapolation.

Source paths and SHA-256 values are in pilot_e1_trace_manifest.json. All plotted
coordinates and failed checkpoints are retained in pilot_e1_trace.csv.
'''
    if warnings:
        caveats += '\nSkipped checkpoints with missing recorded costs:\n\n' + '\n'.join('- ' + w for w in warnings) + '\n'
    (args.output / 'README.md').write_text(caveats)
    plot_curves(runs, rows, args.output, args.tasks, args.repeat)
    print(json.dumps({'runs': len(runs), 'checkpoints': len(rows), 'output': str(args.output.resolve())}))


if __name__ == '__main__':
    main()
