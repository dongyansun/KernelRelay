"""Official RLNCUAgent with local-model and Torch-extension execution adapters.

No Astra role loop is used. The upstream rollout, database planning and repair
loop remain intact. Hardware feedback is real NCU; final timing is unprofiled.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor/KernelBlaster'
sys.path.insert(0, str(VENDOR))
os.environ['MODEL'] = 'kernelrelay-qwen3-coder-q4km'
os.environ.pop('OPENAI_API_KEY', None)
os.environ.pop('PERFLAB_KEY', None)
from loguru import logger
from src.kernelblaster.agents.opt_ncu_rl import RLNCUAgent
from src.kernelblaster.agents.feedback import FeedbackConfig
from src.kernelblaster.agents.database import LLMInterface
from src.kernelblaster.agents.utils import query
from src.kernelblaster.config import GPUType

PYTHON = '/dev/shm/jack-kernelrelay-astra-env-20261105/run-python'
NCU = '/usr/local/NVIDIA-Nsight-Compute/ncu'
MANIFEST = json.loads((Path(__file__).parent / 'task_manifest.json').read_text())

class BudgetStop(BaseException):
    pass

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str) + '\n')

class TaskAgent(RLNCUAgent):
    def __init__(self, *args, task, output, **kwargs):
        self.task = task
        self.output = output
        self.cache = {}
        self.candidate_count = 0
        self.calls = 0
        self.valid_archive = []
        super().__init__(*args, **kwargs)

    def get_code_from_response(self, *args, **kwargs):
        self.candidate_count += 1
        # Count malformed generations too. Raw replies remain in model logs.
        code, path = super().get_code_from_response(*args, **kwargs)
        (self.output / f'candidate_{self.candidate_count}.cu').write_text(code)
        return code, path

    async def local_generate(self, messages, n_tasks=1, model=None):
        # Stop before any further generation after five candidate attempts.
        if self.candidate_count >= 5 or self.calls >= 60:
            raise BudgetStop('Five candidate attempts or sixty model calls reached')
        if n_tasks != 1:
            raise RuntimeError('Pilot requires serialized single generation')
        self.calls += 1
        adaptation = (
            'TASK INTERFACE ADAPTATION: This task is a PyTorch CUDA extension, '
            'not the standalone launch_gpu_implementation ABI. Preserve the supplied '
            'PyBind exports and tensor signatures, including all required mutations. '
            'Do not add main or a replacement standalone launcher. Do not call the '
            'reference implementation or delegate computation to torch operators. '
            'Return the complete extension in a cpp code block when code is requested. '
            'For analysis/JSON requests preserve the requested format. Target task: '
            + json.dumps(self.task) + '. GPU: RTX A6000, SM86. '
            'RMS updates both input and residual. Merge writes both preallocated outputs.'
        )
        actual = [{'role': 'system', 'content': adaptation}] + messages
        payload = dict(model=os.environ['MODEL'], messages=actual,
                       temperature=0.6, max_tokens=4096, stream=False, seed=1100)
        started = time.monotonic()
        def request():
            req = urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',
                data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=600) as response:
                return json.load(response)
        reply = await asyncio.to_thread(request)
        dump(self.output / f'model_{self.calls:03d}.json',
             {'request': payload, 'response': reply, 'elapsed_s': time.monotonic()-started})
        return query.LLMResponse(actual, [reply['choices'][0]['message']['content']],
                                 reply.get('usage', {}), os.environ['MODEL'], 1,
                                 time.monotonic()-started)

    def evaluate(self, source, directory, phase='search'):
        directory.mkdir(parents=True, exist_ok=True)
        command = [PYTHON, str(ROOT/'astra_trial/evaluation/evaluate.py'),
            '--family', self.task['family'], '--source', str(source), '--output', str(directory),
            '--phase', phase, '--contract', 'sgl_full', '--merge-outputs', 'preallocated',
            '--case', self.task['target_case_id']]
        result = subprocess.run(command, capture_output=True, text=True, timeout=480)
        (directory/'process.log').write_text(result.stdout + result.stderr)
        report = directory/'result.json'
        if not report.exists():
            raise RuntimeError(result.stderr[-6000:])
        return json.loads(report.read_text())

    async def gather_perf_metrics(self, filepath):
        source = Path(filepath)
        key = hashlib.sha256(source.read_bytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        directory = self.output/'evaluations'/key
        report = await asyncio.to_thread(self.evaluate, source, directory)
        if not report.get('correct'):
            details = report.get('error', '')
            for name in ['error.log', 'compile.log', 'process.log']:
                path = directory/name
                if path.exists():
                    details += '\n' + path.read_text()[-5000:]
            raise RuntimeError('Independent correctness/compilation failure: ' + details + '\n' + json.dumps(report)[-3000:])
        self.valid_archive.append({'source': str(source), 'latency_us': report['latency_us'], 'sha256': key})
        command = [NCU, '--target-processes', 'all', '--profile-from-start', 'off', '--section', 'SpeedOfLight',
                   '--section', 'LaunchStats', '--section', 'Occupancy',
                   PYTHON, str(Path(__file__).parent/'profile_one.py'),
                   '--family', self.task['family'], '--source', str(source),
                   '--case', self.task['target_case_id'], '--output', str(directory/'profile')]
        process = await asyncio.to_thread(subprocess.run, command, capture_output=True, text=True, timeout=480)
        raw = process.stdout + process.stderr
        (directory/'ncu.log').write_text(raw)
        cycles = re.findall(r'Elapsed Cycles\s+cycle\s+([\d,]+)', raw)
        if process.returncode or not cycles:
            raise RuntimeError('NCU profiling failed; no fabricated metrics allowed: ' + raw[-4000:])
        # Whole candidate invocation, potentially multiple kernel launches.
        total = sum(int(value.replace(',', '')) for value in cycles)
        result = (source.read_text(), raw, '', total)
        self.cache[key] = result
        return result

async def run(task, output):
    output.mkdir(parents=True, exist_ok=False)
    logger.add(output/'run.log')
    for p in (VENDOR/'data/kernelblaster').glob('optimization_database*'):
        shutil.copy2(p, output/p.name)
    source = ROOT/task['initial_source']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == task['sha256']
    cfg = FeedbackConfig(agent_name='official_rl', base_folder=output, logger=logger,
        init_user_prompt='Optimize the supplied CUDA extension while preserving its interface.',
        model=os.environ['MODEL'], gpu=GPUType.A6000,
        test_code_fp=ROOT/'astra_trial/evaluation/contracts.py', num_pgen=1, max_attempts=5)
    agent = TaskAgent(cfg, source, output/'optimization_database.md',
                      max_rollout_steps=5, task=task, output=output)
    agent.num_rl_iterations = 1  # Avoid concurrent generation/profiling on one GPU.
    # Upstream checks cloud credentials, which are intentionally absent here.
    LLMInterface.is_available = lambda self: True
    query.generate_code = agent.local_generate
    status = 'completed'
    try:
        await agent.run()
    except BudgetStop as error:
        status = str(error)
    except Exception as error:
        status = f'failed: {type(error).__name__}: {error}'
        logger.exception('Trial failed')
    # Fixed unprofiled timing selection, then independent heldout qualification.
    final = None
    for i, item in enumerate(sorted(agent.valid_archive, key=lambda x: x['latency_us'])):
        report = await asyncio.to_thread(agent.evaluate, Path(item['source']), output/f'heldout_{i}', 'heldout')
        if report.get('correct'):
            final = report
            shutil.copy2(item['source'], output/'selected.cu')
            break
    dump(output/'summary.json', dict(status=status, task=task, model_calls=agent.calls,
         generated_candidates=agent.candidate_count, final=final,
         archive=agent.valid_archive, method='Official KernelBlaster RLNCUAgent with extension/model adapters'))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    task = next(t for t in MANIFEST['tasks'] if t['family'] == a.family)
    asyncio.run(run(task, Path(a.output).resolve()))
