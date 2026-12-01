#!/usr/bin/env python3
"""Aggregate measured KernelRelay runs; never substitute smoke or invented data.

Example:
  python report.py results --output reports --expected-tasks 4 --expected-repeats 3

Input: *.json or *.jsonl, one run object, an array, or {"runs": [...]}.
The experiment field accepts E1/E2/E3 or a list when E2/E3 share observations.
Only phase=confirmatory/evaluation records enter the default report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

VARIANTS = {
    'E1': ['M0', 'M1', 'M2'],
    'E2': ['M1', 'M2-random', 'M2'],
    'E3': ['M1', 'S1', 'M2', 'S2'],
}
PHASES = {'confirmatory', 'evaluation'}
CONFIG_KEYS = ('model', 'provider', 'model_revision', 'quantization', 'protocol_hash', 'bank_hash', 'budget_config', 'evaluator_hash', 'controller_hash', 'task_manifest_hash', 'decoding')


def number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_experiments(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    if not values or any(x not in VARIANTS for x in values) or len(set(values)) != len(values):
        raise ValueError(f'Invalid experiment field: {value!r}')
    return values


def _objects(path: Path) -> list[dict]:
    if path.suffix == '.jsonl':
        values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        value = json.loads(path.read_text())
        values = value.get('runs', [value]) if isinstance(value, dict) else value
    if not isinstance(values, list):
        return []
    return [v for v in values if isinstance(v, dict)]


def load_runs(paths: list[Path], phases: set[str] | None = None) -> tuple[list[dict], dict]:
    phases = PHASES if phases is None else phases
    files: set[Path] = set()
    for path in paths:
        if path.is_dir():
            files.update(path.rglob('*.json'))
            files.update(path.rglob('*.jsonl'))
        else:
            files.add(path)
    runs: list[dict] = []
    excluded: dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    identities: set[tuple] = set()
    for file in sorted(files):
        if file.name.endswith('.partial.json'):
            continue  # in-progress snapshots are not additional observations
        for record in _objects(file):
            if 'run_id' not in record:
                continue  # task manifests, raw evaluator reports, metadata, etc.
            phase = record.get('phase', 'missing_phase')
            if phase not in phases:
                excluded[phase] += 1
                continue
            for key in ('run_id', 'experiment', 'variant', 'task_id', 'repeat', 'status', 'correct'):
                if key not in record:
                    raise ValueError(f'{file}: missing {key}')
            if not isinstance(record['correct'], bool):
                raise ValueError(f'{file}: correct must be an explicit boolean')
            if not isinstance(record.get('target_reached'), bool):
                raise ValueError(f'{file}: target_reached must be an explicit boolean')
            if record['run_id'] in seen:
                raise ValueError(f'Duplicate run_id {record["run_id"]}; pass disjoint result inputs')
            seen.add(record['run_id'])
            exps = parse_experiments(record['experiment'])
            for exp in exps:
                if record['variant'] not in VARIANTS[exp]:
                    raise ValueError(f'Variant {record["variant"]} is not valid for {exp}')
                identity = (exp, record['variant'], record['task_id'], record['repeat'])
                if identity in identities:
                    raise ValueError(f'Duplicate experiment/task/variant/repeat: {identity}')
                identities.add(identity)
            baseline, latency = number(record.get('baseline_latency_us')), number(record.get('best_latency_us'))
            if record['correct']:
                if baseline is None or latency is None or baseline <= 0 or latency <= 0:
                    raise ValueError(f'{record["run_id"]}: correct run needs positive measured baseline and latency')
                computed = baseline / latency
                supplied = number(record.get('speedup'))
                if supplied is not None and not math.isclose(supplied, computed, rel_tol=0.02):
                    raise ValueError(f'{record["run_id"]}: speedup inconsistent with measured latency')
                record = dict(record, speedup=computed)
            else:
                record = dict(record, speedup=None, best_latency_us=None)
            target = number(record.get('target_speedup'))
            if record['target_reached']:
                if not record['correct'] or target is None or record['speedup'] < target:
                    raise ValueError(f'{record["run_id"]}: target attainment inconsistent with correctness/speedup')
            for key in ('tokens','elapsed_s','candidate_attempts','compile_attempts','valid_faster_edits','repeated_ineffective_edits'):
                n = number(record.get(key))
                if n is not None and n < 0:
                    raise ValueError(f'{record["run_id"]}: negative {key}')
            edits, attempts = number(record.get('valid_faster_edits')), number(record.get('candidate_attempts'))
            if edits is not None and attempts is not None and edits > attempts:
                raise ValueError(f'{record["run_id"]}: more valid faster edits than candidate attempts')
            record['_source_file'] = str(file.resolve())
            runs.append(record)
    validate_cohorts(runs)
    return runs, dict(excluded)


def validate_cohorts(runs: list[dict]) -> None:
    for exp in VARIANTS:
        cohort = [r for r in runs if exp in parse_experiments(r['experiment'])]
        for r in cohort:
            expected_start = 'full' if exp == 'E1' else 'shared'
            if r.get('start_mode', expected_start) != expected_start:
                raise ValueError(f'{exp}/{r["run_id"]}: expected {expected_start} starting mode')
        for key in (k for k in CONFIG_KEYS if k != 'bank_hash'):
            # Bank access legitimately differs between no-history and reuse arms.
            # Only compare explicitly provided metadata; absence is reported as a warning.
            def comparable(value):
                if key == 'decoding' and isinstance(value, dict):
                    return {k:v for k,v in value.items() if k not in ('seed', 'seed_base')}
                return value
            values = {json.dumps(comparable(r[key]), sort_keys=True) for r in cohort if key in r}
            if len(values) > 1:
                raise ValueError(f'{exp}: mixed {key}; report separately instead of pooling')
        for repeat in {r['repeat'] for r in cohort}:
            settings = {json.dumps(r['decoding'],sort_keys=True) for r in cohort if r['repeat'] == repeat and 'decoding' in r}
            if len(settings) > 1:
                raise ValueError(f'{exp}/repeat={repeat}: mismatched decoding settings or seed base')
        by_task: dict[str, list[dict]] = defaultdict(list)
        for r in cohort:
            by_task[r['task_id']].append(r)
        for task, items in by_task.items():
            for key in ('target_speedup',):
                vals = {number(r.get(key)) for r in items if number(r.get(key)) is not None}
                if len(vals) > 1:
                    raise ValueError(f'{exp}/{task}: inconsistent {key}')
            if exp in ('E2', 'E3'):
                vals = {r['seed_hash'] for r in items if r.get('seed_hash')}
                if len(vals) > 1:
                    raise ValueError(f'{exp}/{task}: different validated seed hashes')


def summarize_bank(paths: list[Path], bank_file: Path | None = None) -> dict:
    """Sum actual source-run costs once, never treat them as target observations."""
    files: set[Path] = set()
    manifests: set[Path] = set()
    for path in paths:
        if path.is_dir():
            files.update(path.rglob('result.json'))
            if (path/'manifest.json').exists():
                manifests.add(path/'manifest.json')
        else:
            files.add(path)
    rows = []
    seen: set[str] = set()
    for file in sorted(files):
        for r in _objects(file):
            if r.get('phase') != 'source' or r.get('variant') != 'source':
                continue
            if r.get('status') == 'running':
                continue
            if r.get('run_id') in seen:
                raise ValueError(f'Duplicate bank source run {r.get("run_id")}')
            if not r.get('run_id'):
                raise ValueError(f'{file}: bank source run lacks run_id')
            seen.add(r['run_id'])
            rows.append(dict(r, _source_file=str(file.resolve())))
    planned_ids: set[str] = set()
    for manifest in manifests:
        data = json.loads(manifest.read_text())
        if data.get('stage') == 'bank':
            planned_ids.update(job['run_id'] for job in data.get('jobs', []))
    def total(key):
        values = [number(r.get(key)) for r in rows]
        if key == 'tokens' and any(r.get('tokens_complete') is False for r in rows):
            return None
        return sum(values) if values and all(x is not None for x in values) else None
    known_values = [number(r.get('known_tokens', r.get('tokens'))) for r in rows]
    known_tokens = sum(v for v in known_values if v is not None) if rows else None
    result = {
        'observed_source_runs': len(rows),
        'planned_source_runs': len(planned_ids) if planned_ids else None,
        'source_coverage_complete': bool(planned_ids) and planned_ids == seen,
        'missing_source_run_ids': sorted(planned_ids - seen),
        'tokens': total('tokens'), 'known_token_subtotal': known_tokens,
        'aggregate_elapsed_s': total('elapsed_s'),
        'aggregate_search_elapsed_s': total('search_elapsed_s'),
        'candidate_attempts': total('candidate_attempts'),
        'compile_attempts': total('compile_attempts'),
        'legacy_compile_counter': any('compile_invocations' not in r for r in rows),
        'source_models': sorted({str(r.get('model', 'unspecified')) for r in rows}),
        'source_protocol_hashes': sorted({str(r.get('protocol_hash', 'unspecified')) for r in rows}),
        'source_status_counts': {status: sum(r.get('status') == status for r in rows) for status in sorted({str(r.get('status', 'unknown')) for r in rows})},
        'source_run_ids': sorted(seen),
        'source_files': sorted({r['_source_file'] for r in rows}),
        'manifest_files': sorted(str(p.resolve()) for p in manifests),
        'bank_file': None, 'bank_hash': None, 'bank_records': None,
    }
    if bank_file is not None:
        records = json.loads(bank_file.read_text())
        if not isinstance(records, list):
            raise ValueError('Frozen bank file must contain a JSON array')
        result.update(bank_file=str(bank_file.resolve()), bank_records=len(records),
                      bank_hash=hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
        origins = {r.get('source_task_id') for r in records}
        declared = {r.get('task_id') for r in rows}
        result['bank_origins_without_source_run'] = sorted(str(x) for x in origins-declared)
    return result


def complete_mean(runs: list[dict], key: str) -> float | None:
    vals = [None if key == 'tokens' and r.get('tokens_complete') is False else number(r.get(key)) for r in runs]
    return statistics.mean(vals) if vals and all(x is not None for x in vals) else None


def complete_median(runs: list[dict], key: str) -> float | None:
    vals = [None if key == 'tokens_to_target' and r.get('tokens_complete') is False else number(r.get(key)) for r in runs]
    return statistics.median(vals) if vals and all(x is not None for x in vals) else None


def summarize(runs: list[dict], exp: str, variant: str, expected: int) -> dict:
    valid = [r for r in runs if r['correct']]
    attained = [r for r in runs if r['target_reached']]
    speedups = [r['speedup'] for r in valid]
    edits = [number(r.get('valid_faster_edits')) for r in runs]
    attempts = [number(r.get('candidate_attempts')) for r in runs]
    edit_rate = None
    if edits and all(x is not None for x in edits + attempts) and sum(attempts) > 0:
        edit_rate = sum(edits) / sum(attempts)
    return {
        'experiment': exp, 'variant': variant, 'runs': len(runs), 'expected_runs': expected,
        'tasks': len({r['task_id'] for r in runs}), 'valid_runs': len(valid),
        'correctness_rate': len(valid) / len(runs) if runs else None,
        'geomean_speedup_valid_only': math.exp(statistics.mean(math.log(x) for x in speedups)) if speedups else None,
        'target_attained_runs': len(attained),
        'target_attainment_rate': len(attained) / len(runs) if runs else None,
        'mean_tokens_all_runs': complete_mean(runs, 'tokens'),
        'mean_elapsed_s_all_runs': complete_mean(runs, 'elapsed_s'),
        'mean_candidate_attempts_all_runs': complete_mean(runs, 'candidate_attempts'),
        'mean_compile_attempts_all_runs': complete_mean(runs, 'compile_attempts'),
        'mean_compile_invocations_all_runs': complete_mean(runs, 'compile_invocations'),
        'mean_compile_cache_hits_all_runs': complete_mean(runs, 'compile_cache_hits'),
        'mean_compile_seconds_all_runs': complete_mean(runs, 'compile_seconds'),
        'correct_and_faster_edit_rate': edit_rate,
        'mean_repeated_ineffective_edits': complete_mean(runs, 'repeated_ineffective_edits'),
        'median_tokens_to_target_attained_only': complete_median(attained, 'tokens_to_target'),
        'median_time_to_target_s_attained_only': complete_median(attained, 'time_to_target_s'),
        'median_attempts_to_target_attained_only': complete_median(attained, 'attempts_to_target'),
    }


def fmt(value: Any, places: int = 2) -> str:
    n = number(value)
    return 'NA' if n is None else f'{n:.{places}f}'


def load_interruptions(paths: list[Path]) -> dict:
    """Keep pre-search setup attempts separate from completed agent observations."""
    files, mapping_files = set(), set()
    for root in paths:
        if root.is_dir():
            files.update(root.rglob('interruption.json'))
            mapping_files.update(root.rglob('execution_replacements.json'))
    replacements = {}
    for path in sorted(mapping_files):
        mapping = json.loads(path.read_text())
        if not isinstance(mapping, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
            raise ValueError(f'{path}: invalid execution replacement mapping')
        for original, replacement in mapping.items():
            if original in replacements and replacements[original] != replacement:
                raise ValueError(f'{original}: conflicting replacement IDs')
            replacements[original] = replacement
    records, seen = [], set()
    for path in sorted(files):
        record = json.loads(path.read_text())
        attempt = record.get('setup_attempt_id')
        if not attempt or attempt in seen:
            raise ValueError(f'{path}: missing or duplicate setup attempt ID')
        if record.get('status') != 'pre_search_setup_interruption' or record.get('model_calls') != 0 or record.get('model_tokens') != 0:
            raise ValueError(f'{path}: interrupted search/model usage requires a run record, not setup-only exclusion')
        original, replacement = record.get('original_intended_run_id'), record.get('replacement_run_id')
        if original in replacements and replacement != replacements[original]:
            raise ValueError(f'{path}: replacement disagrees with execution mapping')
        seen.add(attempt)
        records.append({**record, '_source_file': str(path.resolve())})
    return {'records': records, 'replacements': replacements,
            'source_files': [str(p.resolve()) for p in sorted(files | mapping_files)]}


def load_offline_extension(path: Path | None, runs: list[dict]) -> dict | None:
    if path is None:
        return None
    data = json.loads(path.read_text())
    if data.get('status') != 'isolated_next_version_offline_only' or data.get('connected_to_live_controller') is not False:
        raise ValueError(f'{path}: extension is not explicitly recorded as offline-only')
    if any(r.get('bank_hash') == data.get('bank_canonical_sha256') for r in runs):
        raise ValueError('Extension bank appears in this cohort; cannot label it unused')
    return {**data, '_source_file': str(path.resolve())}


def metric_context(runs):
    targets = {number(r.get('target_speedup')) for r in runs}
    thresholds, sources = [], []
    for run in runs:
        path = Path(run['_source_file']).parent/'config.json'
        if path.exists():
            config = json.loads(path.read_text())
            thresholds.append(number(config.get('improvement_threshold')))
            sources.append(str(path.resolve()))
        else:
            thresholds.append(None)
    common_target = next(iter(targets)) if len(targets) == 1 and None not in targets else None
    values = set(thresholds)
    common_threshold = next(iter(values)) if len(values) == 1 and None not in values else None
    return {'target': common_target, 'edit_threshold': common_threshold, 'source_files': sources}


def write_chinese_summary(runs, summaries, output, expected_tasks, expected_repeats, bank_cost, interruptions, offline_extension, metrics):
    expected = expected_tasks * expected_repeats
    planned_unique = expected * 8  # E1's three arms plus five shared-seed arms
    lines = ['# KernelRelay：本地 Qwen 预实验', '',
             f'已记录 **{len(runs)}/{planned_unique} 个独立运行**；每种条件 {expected_tasks} 个任务 × {expected_repeats} 次。'
             '这是开发预实验，不能作为正式论文的统计结论。未完成项记为 NA，已完成的失败保留在分母中。', '',
             'M0：无历史起点；M1：复用旧代码；M2：旧代码 + 匹配检索经验；M2-random：随机检索经验；S1/S2：分别对应 M1/M2 的单 agent 版本。', '',
             'E1 从检索/生成与适配开始；E2/E3 从相同的正确 kernel 开始。E2/E3 共享的 M1/M2 记录只算一次独立运行。', '']
    budgets = {json.dumps(r.get('budget_config', {}), sort_keys=True) for r in runs}
    if len(budgets) == 1:
        budget = json.loads(next(iter(budgets)))
        if budget:
            overshot = sum((number(r.get('token_budget_overshoot')) or 0) > 0 or (number(r.get('time_budget_overshoot_s')) or 0) > 0 for r in runs)
            lines += [f'预算：最多 {budget.get("candidates", "NA")} 个生成候选；{budget.get("tokens", "NA")} tokens、{budget.get("elapsed_s", "NA")} 搜索秒的软阈值。当前 {overshot}/{len(runs)} 个运行超过至少一项软阈值；表中报告实际消耗。', '']
    if metrics['target'] is not None:
        lines += [f'共同达标目标为 **{fmt(metrics["target"])}× 加速**。', '']
    titles = {'E1': '实验 1：复用是否降低获得好 kernel 的成本？',
              'E2': '实验 2：按当前瓶颈检索是否比随机经验有用？',
              'E3': '实验 3：相同信息下，多 agent 协作是否值得？'}
    for exp in VARIANTS:
        lines += [f'## {titles[exp]}', '',
                  '| 条件 | 完成/计划 | 正确 | 有效核加速比¹ | 达标 | 平均 tokens | 平均总时间 (s) | 平均编译请求 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in (s for s in summaries if s['experiment'] == exp):
            n = row['runs']
            lines.append(f'| {row["variant"]} | {n}/{expected} | {row["valid_runs"]}/{n} | {fmt(row["geomean_speedup_valid_only"],3)}× | {row["target_attained_runs"]}/{n} | {fmt(row["mean_tokens_all_runs"],0)} | {fmt(row["mean_elapsed_s_all_runs"],1)} | {fmt(row["mean_compile_attempts_all_runs"],1)} |')
        if exp == 'E1':
            lines += ['', '**¹加速比只对返回正确 kernel 的任务取几何均值；不同方法的有效任务集合可能不同，不能直接据此排名。以下逐任务结果保留失败：**', '',
                      '| E1 任务 | M0 | M1 | M2 |', '|---|---:|---:|---:|']
            observed = {r['task_id'] for r in runs}
            pilot_tasks = {'rms_shape', 'rms_strided', 'silu_shape', 'silu_interleaved'}
            tasks = sorted(pilot_tasks if observed and observed <= pilot_tasks else observed)
            for task in tasks:
                cells = []
                for variant in VARIANTS['E1']:
                    selected = [r for r in runs if 'E1' in parse_experiments(r['experiment']) and r['task_id'] == task and r['variant'] == variant]
                    if not selected:
                        cells.append('NA（未完成）')
                    elif len(selected) == 1:
                        cells.append(f'{fmt(selected[0]["speedup"],3)}×' if selected[0]['correct'] else '失败')
                    else:
                        valid = [r['speedup'] for r in selected if r['correct']]
                        value = math.exp(statistics.mean(math.log(v) for v in valid)) if valid else None
                        cells.append(f'{fmt(value,3)}×（{len(valid)}/{len(selected)} 正确）')
                lines.append('| ' + task + ' | ' + ' | '.join(cells) + ' |')
        if exp == 'E2':
            lines += ['', '| 条件 | 正确且更快的修改比例 | 平均完全相同的无效补丁重复次数 |', '|---|---:|---:|']
            for row in (s for s in summaries if s['experiment'] == exp):
                rate = row['correct_and_faster_edit_rate']
                lines.append(f'| {row["variant"]} | {fmt(100*rate,1)+"%" if rate is not None else "NA"} | {fmt(row["mean_repeated_ineffective_edits"],1)} |')
        lines.append('')
    lines += ['## 指标与成本范围', '',
              '- 正确：最终返回的 kernel 通过独立验证，包括回退到已有正确起点。加速比 = 同次最终配对测量的参考延迟 / 返回 kernel 延迟；不是端到端 serving 加速。',
              f'- 参考实现：满足目标任务 contract 的独立 CUDA baseline，由 Astra 示例作确定性 stride/layout 适配得到。它不是 PyTorch 或生产 SGLang baseline；本预实验不证明相对这些系统的优势。接口与来源见 [CONTRACT.md]({Path(__file__).resolve().parent / "tasks/CONTRACT.md"})。',
              '- 达标：最终正确且达到预设加速目标；达到目标所需 tokens/时间/尝试数只对达标运行计算，详见 `results.md`。未达标不是零成本。',
              '- tokens 和总时间对所有已完成运行计算，包含失败；总时间包含最终验证。搜索时间上限不含最终验证，token/时间预算是在调用之间检查的软阈值，实际超额保留。',
              '- 编译请求：逻辑上的源码/候选编译请求；实际编译器调用、缓存命中与编译秒数另存于 `summary.csv`。',
              '- 正确且更快的修改比例以生成尝试数为分母。重复无效补丁要求 action、父代码和子代码哈希完全相同；它不测量语义相似的无效策略重复。',
              '- 曲线使用记录的搜索检查点与搜索期测量；表格使用独立 held-out 验证后的配对测量，两者不应混用。', '']
    if metrics['edit_threshold'] is not None:
        lines += [f'“正确且更快”的修改要求相对父版本延迟降低超过 **{fmt(100*metrics["edit_threshold"],0)}%**。这是预实验的操作阈值，不是统计显著性标准；在已观察到计时漂移的情况下，接近阈值的差异不能当作稳定收益。', '']
    if bank_cost:
        lines += [f'本轮冻结经验库有 **{fmt(bank_cost["bank_records"],0)} 条测量记录**（包含失败记录）。初始构建单独消耗 **{fmt(bank_cost["tokens"],0)} tokens、{fmt(bank_cost["aggregate_elapsed_s"],1)} 秒**，后者是各 source 运行的时间之和，并非批次墙钟时间。此成本没有分摊进目标任务表。', '']
    if offline_extension:
        counts = offline_extension.get('counts', {})
        lines += [f'另有 **{counts.get("combined", "NA")} 条记录的离线扩展**：{counts.get("expert_priors", "NA")} 条未验证专家先验 + {counts.get("measured_records", "NA")} 条原始测量记录。它没有接入本轮运行，不能用本轮结果宣称扩展有效。', '']
    records = (interruptions or {}).get('records', [])
    if records:
        completed = {r['run_id'] for r in runs}
        lines += [f'另记录 **{len(records)} 次搜索开始前的 setup 中断**：模型调用与 tokens 均为 0，替代运行完成数为 {sum(r.get("replacement_run_id") in completed for r in records)}/{len(records)}。它们不算 agent 搜索失败；未记录的 setup 时间不填 0，详见 `setup_interruptions.json`。', '']
    lines += ['完整结果、成本口径与来源哈希：`results.md`、`summary.csv`、`report_manifest.json`；E1 曲线与原始检查点：`figures/`。', '']
    (output/'SUMMARY.md').write_text('\n'.join(lines))


def write_report(runs: list[dict], excluded: dict, output: Path, expected_tasks: int, expected_repeats: int, phases: set[str], bank_cost: dict | None = None, interruptions: dict | None = None, offline_extension: dict | None = None) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    expected = expected_tasks * expected_repeats
    summaries: list[dict] = []
    metrics = metric_context(runs)
    pilot = bool(phases & {'development', 'pilot', 'calibration'})
    title = 'KernelRelay development pilot results' if pilot else 'KernelRelay measured results'
    lines = [f'# {title}', '',
             f'Selected phases: {", ".join(sorted(phases))}. Unique included runs: {len(runs)}.',
             f'Planned coverage: {expected_tasks} tasks × {expected_repeats} independent runs per condition.', '',
             'NA denotes unavailable measurements, an unrun condition, or no attained target; it is never an imputed zero.',
             'Correctness and target attainment use all included runs, including failures. Speedup is the geometric mean over valid runs only. Cost-to-target medians are conditional on attainment.', '']
    if pilot:
        lines += ['**Development pilot only. These measurements support engineering and study design; they are not the formal paper experiments.**', '']
    if expected_repeats == 1:
        lines += ['One run per task and condition: these results do not estimate run-to-run variability or establish statistical significance.', '']
    lines += [f'The reference is a target-contract-compatible standalone CUDA baseline: a deterministic stride/layout adaptation of Astra-derived examples. It is not a PyTorch or production SGLang baseline. These results do not establish an advantage over those systems. See [CONTRACT.md]({Path(__file__).resolve().parent / "tasks/CONTRACT.md"}).', '']
    if metrics['target'] is not None:
        lines += [f'Common performance target: **{fmt(metrics["target"])}× speedup** over that reference.', '']
    if metrics['edit_threshold'] is not None:
        lines += [f'A correct-and-faster edit requires a latency reduction greater than **{fmt(100*metrics["edit_threshold"],0)}%** from its parent. This is an operational pilot threshold, not a statistical significance criterion. Given observed timing drift, near-threshold changes do not establish stable gains.', '']
    models = sorted({str(r.get('model', 'unspecified')) for r in runs})
    if models:
        lines += ['Model: ' + ', '.join(models) + '.', '']
    budgets = {json.dumps(r.get('budget_config', {}), sort_keys=True) for r in runs}
    if len(budgets) == 1 and runs:
        b = json.loads(next(iter(budgets)))
        if b:
            lines += [f'Configured limits: {b.get("candidates", "NA")} generated candidates; {b.get("tokens", "NA")} tokens ({b.get("token_limit_kind", "unspecified")}); {b.get("elapsed_s", "NA")} search seconds ({b.get("time_limit_kind", "unspecified")}). Actual usage is reported below; these are not claims of equal consumed resources.', '']
    if runs:
        overshot = sum((number(r.get('token_budget_overshoot')) or 0) > 0 or (number(r.get('time_budget_overshoot_s')) or 0) > 0 for r in runs)
        lines += [f'Runs exceeding a soft token/time threshold: {overshot}/{len(runs)}. Elapsed time includes final validation; the configured search-time threshold excludes it.', '']
    if not runs:
        lines += ['**No eligible agent experiment results are available. The tables below are unrun, not evidence of performance.**', '']
    incomplete_tokens = sum(r.get('tokens_complete') is False for r in runs)
    if incomplete_tokens:
        lines += [f'Token accounting is incomplete for {incomplete_tokens} runs; their known subtotals are retained in raw records, but affected aggregate token costs are NA.', '']
    if excluded:
        lines += ['Excluded run records by phase: ' + ', '.join(f'{k}={v}' for k,v in sorted(excluded.items())) + '.', '']
    missing = {key: sum(key not in r for r in runs) for key in CONFIG_KEYS}
    missing = {k:v for k,v in missing.items() if v}
    if missing:
        lines += ['Metadata incomplete: ' + ', '.join(f'{k} missing in {v} runs' for k,v in missing.items()) + '. Comparability of missing fields is not verified.', '']
    for exp, variants in VARIANTS.items():
        title = {'E1':'Reuse and complete adaptation cost', 'E2':'Experience retrieval quality', 'E3':'Specialized collaboration'}[exp]
        lines += [f'## {exp}: {title}', '',
                  '| Variant | Runs / planned | Correct | Speedup (valid) | Target reached | Mean tokens | Mean time (s) | Mean compile requests |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        selected = []
        for variant in variants:
            items = [r for r in runs if exp in parse_experiments(r['experiment']) and r['variant'] == variant]
            row = summarize(items, exp, variant, expected)
            summaries.append(row); selected.append(row)
            lines.append(f'| {variant} | {len(items)} / {expected} | {row["valid_runs"]}/{len(items)} | {fmt(row["geomean_speedup_valid_only"])} | {row["target_attained_runs"]}/{len(items)} | {fmt(row["mean_tokens_all_runs"],0)} | {fmt(row["mean_elapsed_s_all_runs"])} | {fmt(row["mean_compile_attempts_all_runs"])} |')
        lines += ['', '| Variant | Correct-and-faster edits | Mean exact repeated ineffective patches | Median tokens to target | Median seconds to target | Median attempts to target |',
                  '|---|---:|---:|---:|---:|---:|']
        for row in selected:
            pct = row['correct_and_faster_edit_rate']
            lines.append(f'| {row["variant"]} | {fmt(100*pct) + "%" if pct is not None else "NA"} | {fmt(row["mean_repeated_ineffective_edits"])} | {fmt(row["median_tokens_to_target_attained_only"],0)} | {fmt(row["median_time_to_target_s_attained_only"])} | {fmt(row["median_attempts_to_target_attained_only"])} |')
        lines += ['', 'Compile requests count logical candidate/source requests. Actual compiler invocations, cache hits and compiler time are separate fields in `summary.csv` when supplied. Exact repeated ineffective patches require the same action plus parent and child code hashes; this does not count semantically similar failed strategies. E1 and shared-seed E2/E3 have different cost scopes and are not pooled.', '']
        if any(row['runs'] != expected or row['tasks'] != expected_tasks for row in selected):
            lines += ['Coverage is incomplete for at least one condition. Missing runs are shown as unrun; failed completed runs remain in the observed denominators.', '']
    banks = {(r.get('bank_hash', 'unspecified'), number(r.get('bank_build_tokens')), number(r.get('bank_build_s'))) for r in runs if r.get('bank_build_tokens') is not None or r.get('bank_build_s') is not None}
    lines += ['## Historical bank construction', '']
    if bank_cost is not None:
        lines += ['These are separate measured source-task costs, counted once rather than once per target. Aggregate elapsed time sums source runs; it is not a wall-clock batch duration. The table is a cost ledger, not a pooled comparison of source-task speedups.', '',
                  '| Source runs observed / planned | Bank records | Tokens | Known token subtotal | Aggregate elapsed (s) | Generated candidates | Recorded compile counter |',
                  '|---:|---:|---:|---:|---:|---:|---:|',
                  f'| {bank_cost["observed_source_runs"]} / {fmt(bank_cost["planned_source_runs"],0)} | {fmt(bank_cost["bank_records"],0)} | {fmt(bank_cost["tokens"],0)} | {fmt(bank_cost["known_token_subtotal"],0)} | {fmt(bank_cost["aggregate_elapsed_s"])} | {fmt(bank_cost["candidate_attempts"],0)} | {fmt(bank_cost["compile_attempts"],0)} |', '',
                  'Source model(s): ' + ', '.join(bank_cost['source_models']) + '.',
                  'Source run statuses: ' + ', '.join(f'{k}={v}' for k,v in bank_cost['source_status_counts'].items()) + '.', '']
        if not bank_cost['source_coverage_complete']:
            lines += ['Bank construction coverage is incomplete or its planned run count is unavailable; listed costs are the observed subtotal.', '']
        if len(bank_cost['source_protocol_hashes']) > 1:
            lines += ['Source construction spans multiple recorded protocol revisions. These development costs are retained with their provenance; no uniform-protocol source performance claim is made.', '']
        if bank_cost.get('legacy_compile_counter'):
            lines += ['The source compile counter includes legacy accounting and is shown as recorded. It is not directly comparable to the target tables\' logical compile-request metric.', '']
        if bank_cost.get('bank_origins_without_source_run'):
            lines += ['Bank origins without supplied source-run cost records: ' + ', '.join(bank_cost['bank_origins_without_source_run']) + '.', '']
        if models and set(models) != set(bank_cost['source_models']):
            lines += ['Source-bank model and target model differ. This must be treated as external historical experience, not same-model bank construction.', '']
        (output/'bank_cost.json').write_text(json.dumps(bank_cost,indent=2,allow_nan=False)+'\n')
    elif banks:
        lines += ['Repeated bank metadata is deduplicated below, not summed per target run.', '', '| Bank identifier | Construction tokens | Construction time (s) |', '|---|---:|---:|']
        for bank,tok,sec in sorted(banks, key=str):
            lines.append(f'| {bank} | {fmt(tok,0)} | {fmt(sec)} |')
    else:
        lines += ['No bank-construction measurements supplied.']
    if offline_extension:
        counts = offline_extension.get('counts', {})
        lines += ['', f'The separate offline extension contains {counts.get("combined", "NA")} records ({counts.get("expert_priors", "NA")} unmeasured expert priors plus {counts.get("measured_records", "NA")} measured records). It was not used in this target cohort. These pilot results do not evaluate the extension.', '']
    if interruptions and interruptions.get('records'):
        completed = {r['run_id'] for r in runs}
        lines += ['## Setup interruptions outside agent search', '',
                  'These recorded attempts stopped before search, with zero model calls and zero model tokens. They are separate from agent failures and are not extra task observations. Unrecorded setup duration remains unknown; it is not imputed as zero.', '',
                  '| Setup attempt | Replacement run | Replacement observed | Reason |', '|---|---|---|---|']
        for record in interruptions['records']:
            reason = str(record.get('reason', 'unspecified')).replace('|', '\\|').replace('\n', ' ')
            lines.append(f'| {record["setup_attempt_id"]} | {record.get("replacement_run_id", "NA")} | {record.get("replacement_run_id") in completed} | {reason} |')
        lines.append('')
        (output/'setup_interruptions.json').write_text(json.dumps(interruptions,indent=2)+'\n')
    lines += ['', '## Individual runs', '', '| Run | Experiments | Task | Variant | Repeat | Status | Correct | Speedup | Tokens | Time (s) |', '|---|---|---|---|---:|---|---|---:|---:|---:|']
    for r in sorted(runs,key=lambda x: str(x['run_id'])):
        lines.append(f'| {r["run_id"]} | {", ".join(parse_experiments(r["experiment"]))} | {r["task_id"]} | {r["variant"]} | {r["repeat"]} | {r["status"]} | {r["correct"]} | {fmt(r["speedup"])} | {fmt(r.get("tokens"),0)} | {fmt(r.get("elapsed_s"))} |')
    lines += ['', 'Input provenance is recorded in `report_manifest.json`. Shared E2/E3 observations retain one run ID and are not independent evidence counted twice.', '']
    (output/'results.md').write_text('\n'.join(lines))
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (output/'runs.json').write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n')
    source_paths={r['_source_file'] for r in runs}
    source_paths.update(metrics['source_files'])
    if bank_cost:
        source_paths.update(bank_cost['source_files'])
        source_paths.update(bank_cost['manifest_files'])
        if bank_cost['bank_file']:
            source_paths.add(bank_cost['bank_file'])
    if interruptions:
        source_paths.update(interruptions['source_files'])
    if offline_extension:
        source_paths.add(offline_extension['_source_file'])
    source_paths=sorted(source_paths)
    manifest={'selected_phases': sorted(phases),'unique_runs':len(runs),'excluded_by_phase':excluded,
              'inputs':[{'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in source_paths]}
    (output/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if pilot:
        write_chinese_summary(runs,summaries,output,expected_tasks,expected_repeats,bank_cost,interruptions,offline_extension,metrics)
    return summaries


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--expected-tasks',type=int,default=4)
    parser.add_argument('--expected-repeats',type=int,default=3)
    parser.add_argument('--phase',action='append',help='Explicit phase(s); defaults to confirmatory and evaluation')
    parser.add_argument('--bank-runs',action='append',type=Path,default=[],help='Source bank run directory/file; costs only, excluded from target observations')
    parser.add_argument('--bank-file',type=Path,help='Frozen experience bank JSON array for identity and record count')
    parser.add_argument('--offline-extension-manifest',type=Path,help='Optional provenance for an explicitly unused offline bank extension')
    args=parser.parse_args()
    if args.expected_tasks <= 0 or args.expected_repeats <= 0:
        parser.error('Expected counts must be positive')
    phases=set(args.phase) if args.phase else PHASES
    if phases & {'source', 'baseline', 'smoke'}:
        parser.error('Source/baseline/smoke data are not target comparisons; use --bank-runs for source costs')
    runs,excluded=load_runs(args.inputs,phases)
    bank_cost=summarize_bank(args.bank_runs,args.bank_file) if args.bank_runs or args.bank_file else None
    if bank_cost and bank_cost['bank_hash']:
        for run in runs:
            if run['variant'] in {'M2','M2-random','S2'} and run.get('bank_hash') and run['bank_hash'] != bank_cost['bank_hash']:
                parser.error(f'{run["run_id"]}: bank hash differs from supplied frozen bank')
    interruptions=load_interruptions(args.inputs)
    offline_extension=load_offline_extension(args.offline_extension_manifest,runs)
    write_report(runs,excluded,args.output,args.expected_tasks,args.expected_repeats,phases,bank_cost,interruptions,offline_extension)
    print(f'Included {len(runs)} unique measured runs; report: {args.output/"results.md"}')


if __name__=='__main__':
    main()
