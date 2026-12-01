#!/usr/bin/env python3
"""Generate/execute immutable study manifests; never substitute development for formal data."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TARGETS=['rms_shape','rms_strided','silu_shape','silu_interleaved']
SOURCES=['source_rms','source_rms_wide','source_silu','source_silu_wide']

def manifest(stage,provider,model,bank,output,candidates,tokens,seconds,repeats):
    jobs=[]
    groups=[('source',SOURCES,['source'],'full')] if stage=='bank' else ([('E1',TARGETS,['M0','M1','M2'],'full'),('controlled',TARGETS,['M1','M2-random','M2','S1','S2'],'shared')])
    # Interleave variants for task/repeat; stable rotation reduces time-order bias.
    for group,tasks,variants,start in groups:
        for ri in range(repeats):
            for ti,task in enumerate(tasks):
                order=variants[(ri+ti)%len(variants):]+variants[:(ri+ti)%len(variants)]
                for variant in order:
                    exp=group if group!='controlled' else ('E2,E3' if variant in ('M1','M2') else ('E2' if variant=='M2-random' else 'E3'))
                    rid=f'{stage}-{group}-{task}-{variant}-r{ri}'
                    cmd=[sys.executable,str(ROOT/'run.py'),'--task',task,'--variant',variant,'--repeat',str(ri),'--start',start,'--experiment',exp,
                         '--phase','source' if stage=='bank' else ('confirmatory' if provider=='codex' else 'development'),
                         '--provider',provider,'--model',model,'--output',str(Path(output)/rid),'--candidates',str(candidates),'--tokens',str(tokens),'--seconds',str(seconds)]
                    if bank:cmd+=['--bank',str(Path(bank).resolve())]
                    jobs.append({'run_id':rid,'command':cmd})
    return {'stage':stage,'provider':provider,'model':model,'bank':bank,'jobs':jobs}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['bank','study'],required=True);p.add_argument('--provider',choices=['http','codex'],default='http');p.add_argument('--model',default='kernelrelay-qwen3-coder-q4km');p.add_argument('--bank');p.add_argument('--output',required=True);p.add_argument('--candidates',type=int,default=12);p.add_argument('--tokens',type=int,default=120000);p.add_argument('--seconds',type=float,default=1800);p.add_argument('--repeats',type=int,default=3);p.add_argument('--execute',action='store_true');p.add_argument('--max-runs',type=int);a=p.parse_args()
    if a.stage=='study' and not a.bank:raise SystemExit('Study requires a frozen source experience bank')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    m=manifest(a.stage,a.provider,a.model,a.bank,a.output,a.candidates,a.tokens,a.seconds,a.repeats)
    path=out/'manifest.json'
    text=json.dumps(m,indent=2)
    if path.exists() and path.read_text()!=text:raise SystemExit('Manifest already exists with different settings; use a new output directory')
    path.write_text(text);(out/'manifest.sha256').write_text(hashlib.sha256(text.encode()).hexdigest()+'\n')
    if not a.execute:print(f'{len(m["jobs"])} planned runs. Manifest only; no model calls.');return
    completed=0
    for job in m['jobs']:
        if a.max_runs is not None and completed>=a.max_runs:break
        result=out/job['run_id']/'result.json'
        if result.exists():
            r=json.loads(result.read_text())
            if r.get('status')=='infrastructure_error':raise SystemExit('Resolve infrastructure error before resuming: '+str(result))
            continue
        print('RUN',job['run_id'],flush=True)
        p=subprocess.run(job['command'],capture_output=True,text=True)
        (out/(job['run_id']+'.log')).write_text(p.stdout+p.stderr)
        if p.returncode or not result.exists():raise SystemExit('Runner failed; inspect '+job['run_id'])
        r=json.loads(result.read_text())
        if r.get('status')=='infrastructure_error':raise SystemExit('Stopped after infrastructure failure; no repeated quota-consuming retries')
        completed+=1
        print('DONE',job['run_id'],r.get('speedup'),r.get('tokens'),flush=True)
    if a.stage=='bank':
        records=[]
        for job in m['jobs']:
            f=out/job['run_id']/'transitions.json'
            if f.exists():records.extend(json.loads(f.read_text()))
        (out/'experience_bank.json').write_text(json.dumps(records,indent=2))
        print('Measured source records:',len(records))
if __name__=='__main__':main()
