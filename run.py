#!/usr/bin/env python3
"""KernelRelay measured agent workflow (Astra-derived prompts, explicit host tools).
All GPU reports come from the remote independent evaluator; no simulated metrics.
"""
from __future__ import annotations
import argparse, hashlib, json, re, shlex, subprocess, time
from pathlib import Path
from model_client import ModelClient
from roles import build_prompt,format_experiences
from memory import ExperienceBank,ImplementationBank,record_transition
ROOT=Path(__file__).resolve().parent

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2))

def parse_response(text):
    text=text.strip()
    if text.startswith('```'):text=re.sub(r'^```(?:json)?\s*|\s*```$','',text).strip()
    try:return json.loads(text)
    except json.JSONDecodeError:
        start=text.find('{');end=text.rfind('}')
        if start>=0 and end>start:return json.loads(text[start:end+1])
        raise

class Evaluator:
    def __init__(self,host,remote_root,local_run):
        self.host,self.remote_root,self.local_run=host,remote_root,Path(local_run)
    def evaluate(self,task,code,label,phase='search',profile=False):
        d=self.local_run/label;d.mkdir(parents=True,exist_ok=True)
        source=d/'candidate.cu';source.write_text(code)
        rd=self.remote_root+'/results/'+self.local_run.name+'/'+label
        def ssh(args):return subprocess.run(['ssh','-o','BatchMode=yes',self.host,shlex.join(args)],text=True,capture_output=True,timeout=240)
        p=ssh(['mkdir','-p',rd])
        if p.returncode:raise RuntimeError(p.stderr)
        p=subprocess.run(['scp','-q',str(source),self.host+':'+rd+'/candidate.cu'],capture_output=True,text=True,timeout=60)
        if p.returncode:raise RuntimeError(p.stderr)
        cmd=['env','KERNELRELAY_COMPILE_CACHE_NAMESPACE='+self.local_run.name,'python3',self.remote_root+'/evaluation/evaluate.py','--task',task,'--candidate',rd+'/candidate.cu','--output',rd,'--phase',phase]
        if profile:cmd+=['--profile']
        p=ssh(cmd);(d/'remote.log').write_text(p.stdout+p.stderr)
        if p.returncode:raise RuntimeError('Remote evaluator failed: '+p.stderr[-1500:])
        lines=[line for line in p.stdout.splitlines() if line.startswith('{')]
        report=json.loads(lines[-1]);dump(d/'result.json',report)
        # Compiler and GPU evidence remain persisted remotely; retrieve small logs.
        for name in ['compile.log','run.log','profile.csv','profile.log']:
            subprocess.run(['scp','-q',self.host+':'+rd+'/'+name,str(d/name)],capture_output=True,timeout=30)
        report['report_path']=str(d/'result.json')
        return report

    def evaluate_pair(self,task,parent_code,child_code,label,phase='search',repeats=3):
        d=self.local_run/label;d.mkdir(parents=True,exist_ok=True)
        rd=self.remote_root+'/results/'+self.local_run.name+'/'+label
        def ssh(args):return subprocess.run(['ssh','-o','BatchMode=yes',self.host,shlex.join(args)],text=True,capture_output=True,timeout=max(240,180*repeats))
        p=ssh(['mkdir','-p',rd])
        if p.returncode:raise RuntimeError(p.stderr)
        for name,code in [('parent.cu',parent_code),('child.cu',child_code)]:
            src=d/name;src.write_text(code)
            p=subprocess.run(['scp','-q',str(src),self.host+':'+rd+'/'+name],capture_output=True,text=True,timeout=60)
            if p.returncode:raise RuntimeError(p.stderr)
        script="import sys,json;sys.path.insert(0,sys.argv[1]);from evaluation.evaluate import evaluate_pair;print(json.dumps(evaluate_pair(sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],phase=sys.argv[6],repeats=int(sys.argv[7]))))"
        p=ssh(['env','KERNELRELAY_COMPILE_CACHE_NAMESPACE='+self.local_run.name,'python3','-c',script,self.remote_root,task,rd+'/parent.cu',rd+'/child.cu',rd,phase,str(repeats)])
        (d/'remote.log').write_text(p.stdout+p.stderr)
        if p.returncode:raise RuntimeError('Remote paired evaluation failed: '+p.stderr[-1500:])
        report=json.loads([line for line in p.stdout.splitlines() if line.startswith('{')][-1]);dump(d/'paired_result.json',report)
        report['report_path']=str(d/'paired_result.json');return report

def task_spec(task_id):
    catalog=json.loads((ROOT/'tasks/catalog.json').read_text())
    t=next(x for x in catalog['tasks'] if x['id']==task_id)
    out={k:v for k,v in t.items() if k not in ('source','baseline')}
    out.update(task_id=task_id,dtype='float32',language='cuda',gpu_arch='sm_86',compute_capability='8.6',shape=[t['B'],t['D']],width=t['D'],contiguous=t['x_col_stride']==1 and t['x_padding']==0,
               features=['reduction','residual_write'] if t['family']=='rms' else ['elementwise','activation'],contract=(ROOT/'tasks/CONTRACT.md').read_text())
    return t,out

def run(a):
    out=Path(a.output).resolve()
    if (out/'result.json').exists():
        saved=json.loads((out/'config.json').read_text()) if (out/'config.json').exists() else None
        if saved!=vars(a):raise ValueError('Existing result config differs; use a new output directory')
        return json.loads((out/'result.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    task,spec=task_spec(a.task)
    client=ModelClient(a.provider,a.model,a.base_url,out/'calls',a.temperature,a.max_output_tokens,a.call_timeout)
    evaluator=Evaluator(a.host,a.remote_root,out)
    records=json.loads(Path(a.bank).read_text()) if a.bank else []
    if a.variant in ('M2','M2-random','S2') and not a.bank:
        raise ValueError('Experience condition requires an explicit frozen bank file')
    bank=ExperienceBank(records)
    mode='none' if a.variant in ('M0','M1','S1','source') else ('random' if a.variant=='M2-random' else 'matched')
    multi=a.variant.startswith('M') or a.variant=='source'
    baseline=evaluator.evaluate(a.task,(ROOT/'tasks'/task['baseline']).read_text(),'runtime_reference',phase='heldout')
    if not baseline.get('correct'):raise RuntimeError('Trusted deterministic baseline failed')
    baseline_us=baseline['latency_us']
    def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    budget_config={'candidates':a.candidates,'tokens':a.tokens,'elapsed_s':a.seconds,
        'candidate_limit_kind':'hard_generated_candidate_limit',
        'token_limit_kind':'soft_between_call_threshold','time_limit_kind':'soft_between_operations_threshold',
        'max_output_tokens_requested':a.max_output_tokens,'provider_output_cap_supported':a.provider=='http',
        'paired_remeasurement_repeats':3,'final_validation_excluded_from_search_budget':True,
        'compile_cache_policy':'per_run_content_cache; shared seed/reference prewarmed uniformly'}
    model_provenance=json.loads((ROOT/'inference/provenance.json').read_text()) if a.provider=='http' else {}
    result={'run_id':out.name,'experiment':a.experiment.split(','),'variant':a.variant,'task_id':a.task,'repeat':a.repeat,'phase':a.phase,
            'model':a.model,'provider':a.provider,'bank_hash':bank.bank_hash,'baseline_latency_us':baseline_us,'target_speedup':a.target_speedup,
            'protocol_hash':file_hash(ROOT/'research/protocol.md'),
            'controller_hash':hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ('run.py','memory.py','roles.py','model_client.py'))).hexdigest(),
            'task_manifest_hash':file_hash(ROOT/'tasks/catalog.json'),
            'model_revision':model_provenance.get('model_revision'),
            'quantization':'Q4_K_M' if model_provenance else None,
            'model_provenance':model_provenance,
            'decoding':{'temperature':a.temperature,'max_output_tokens':a.max_output_tokens,'seed_base':a.repeat*1000},
            'evaluator_hash':hashlib.sha256(((ROOT/'evaluation/evaluate.py').read_bytes()+(ROOT/'evaluation/driver.cu').read_bytes())).hexdigest(),
            'seed_hash':None,'target_reached':False,'search_target_reached':False,'search_target_crossings':[],
            'tokens_to_target':None,'time_to_target_s':None,'attempts_to_target':None,'valid_faster_edits':0,'repeated_ineffective_edits':0,
            'candidate_attempts':0,'compile_attempts':0,'compile_invocations':0,'compile_cache_hits':0,
            'compile_seconds':0.0,'measurement_evaluations':0,'status':'running','correct':False,'start_mode':a.start,
            'budget':budget_config,'budget_config':budget_config}
    dump(out/'config.json',vars(a));dump(out/'result.partial.json',result)
    started=time.monotonic();history=[];transitions=[];best=None;current=None;last_failed=None;actions_failed=set();error=None;archive={}
    def elapsed():return time.monotonic()-started
    def tokens_known():return getattr(client,'usage_complete',True)
    def account_evaluation(report,logical_compile=False):
        result['compile_attempts']+=int(logical_compile)
        result['compile_invocations']+=report.get('compile_invocations',0)
        result['compile_cache_hits']+=int(report.get('cache_hit',False))
        result['compile_seconds']+=report.get('compile_seconds',0)
        result['measurement_evaluations']+=1
    def account_pair(report):
        for values in report.get('runs',{}).values():
            for measurement in values:account_evaluation(measurement)
    def remaining():return result['candidate_attempts']<a.candidates and client.total_tokens<a.tokens and elapsed()<a.seconds and tokens_known()
    def checkpoint():
        dump(out/'valid_archive.json',list(archive.values()))
        dump(out/'result.partial.json',{**result,'tokens':client.total_tokens if tokens_known() else None,'known_tokens':client.total_tokens,'elapsed_s':elapsed()})
    def archive_valid(candidate):
        nonlocal best
        if candidate.get('correct') and candidate.get('latency_us'):
            archive[hashlib.sha256(candidate['code'].encode()).hexdigest()]=candidate.copy()
            best=min(archive.values(),key=lambda c:c['latency_us'])
        checkpoint()
    def record_crossing(candidate):
        if not candidate or not candidate.get('correct') or baseline_us/candidate['latency_us']<a.target_speedup:return
        if any(x['candidate_id']==candidate['candidate_id'] for x in result['search_target_crossings']):return
        result['search_target_reached']=True
        result['search_target_crossings'].append({'candidate_id':candidate['candidate_id'],'code_hash':hashlib.sha256(candidate['code'].encode()).hexdigest(),
            'tokens':client.total_tokens if tokens_known() else None,'elapsed_s':elapsed(),'attempts':result['candidate_attempts']})
    def ask(role,code,report,experiences,plan=''):
        if client.total_tokens>=a.tokens or elapsed()>=a.seconds or not tokens_known():raise StopIteration('budget_or_unknown_usage')
        # Limits are checked between calls. CLI providers have no hard output-token cap;
        # actual usage/overshoot is retained and no further calls are scheduled afterwards.
        client.max_tokens=min(a.max_output_tokens,max(64,a.tokens-client.total_tokens))
        client.timeout=max(1,min(a.call_timeout,a.seconds-elapsed()))
        ret=client.call(build_prompt(role,spec,code,report,experiences,plan,history[-12:]),role=role,seed=a.repeat*1000+client.calls)
        try:return parse_response(ret['text'])
        except (ValueError,TypeError):return {'parse_error':True,'raw_response':ret['text'][-1000:]}
    try:
        if a.start=='shared':
            code=(ROOT/'tasks'/task['baseline']).read_text()
            report=evaluator.evaluate(a.task,code,'seed',profile=True)
            account_evaluation(report)
            current={'code':code,**report,'candidate_id':'seed'}
            result['seed_hash']=hashlib.sha256(code.encode()).hexdigest();archive_valid(current)
        elif a.variant!='M0':
            ib=ImplementationBank([{'implementation_id':family,'source_task_id':'upstream_'+family,'family':family,'dtype':'float32','language':'cuda','requirements':{'family':family},'code':(ROOT/'tasks/sources'/f'{family}.cu').read_text()} for family in ['rms','silu']])
            selection=ib.retrieve(spec,k=1);dump(out/'implementation_retrieval.json',selection)
            code=selection['records'][0]['code']
            report=evaluator.evaluate(a.task,code,'retrieved_source',profile=True);account_evaluation(report,True)
            current={'code':code,**report,'candidate_id':'retrieved_source'}
            result['seed_hash']=hashlib.sha256(code.encode()).hexdigest();archive_valid(current)
        else:current={'code':'','correct':False,'status':'not_generated'}
        record_crossing(best);checkpoint()
        while remaining():
            parent=last_failed if last_failed else (best or current)
            code=parent.get('code','');report={k:v for k,v in parent.items() if k not in ('code','compile_command','candidate_path','task')}
            diagnosis=profile_query(report,spec)
            if multi:
                analyst=ask('profiler',code,report,[]);report['analyst_interpretation']=analyst
            selection=bank.retrieve(spec,diagnosis,mode=mode,k=a.retrieval_k,seed=a.repeat*1000+result['candidate_attempts'])
            experiences=selection['records'];_,included=format_experiences(experiences);selection['included_ids']=included
            idx=result['candidate_attempts']+1;dump(out/f'step-{idx:02d}-retrieval.json',selection)
            plan=None
            if multi:
                plan=ask('planner',code,report,experiences);candidate=ask('coder',code,report,experiences,plan)
            else:candidate=ask('single',code,report,experiences)
            dump(out/f'step-{idx:02d}-plan.json',plan if plan is not None else candidate.get('plan',{}))
            result['candidate_attempts']+=1;action=str(candidate.get('action','unspecified'));source=candidate.get('code')
            if not isinstance(source,str) or not source.strip():
                history.append({'candidate':idx,'action':action,'status':'model_format_failed','feedback':candidate});dump(out/'history.json',history);checkpoint();continue
            label=f'candidate-{idx:02d}'
            evaluated=evaluator.evaluate(a.task,source,label,profile=True);account_evaluation(evaluated,True)
            child={'code':source,**evaluated,'candidate_id':label}
            apparent_promotion=child.get('correct') and (not best or child['latency_us']<best['latency_us'])
            # Persist every valid candidate BEFORE any optional model call or repeat measurement.
            archive_valid(child)
            pair=None;parent_for_record=parent
            if child.get('correct') and parent.get('correct') and (apparent_promotion or a.variant=='source'):
                pair=evaluator.evaluate_pair(a.task,code,source,label+'-paired',phase='search',repeats=3)
                account_pair(pair)
                if pair.get('correct') and pair.get('parent_latency_us') and pair.get('child_latency_us'):
                    parent_for_record={**parent,'latency_us':pair['parent_latency_us']}
                    if hashlib.sha256(code.encode()).hexdigest() in archive:
                        archive_valid(parent_for_record)
                    child.update(latency_us=pair['child_latency_us'],paired_report=pair.get('report_path'))
                    archive_valid(child)
                else:
                    child.update(correct=False,status='paired_validation_failed',paired_report=pair.get('report_path'))
                    archive.pop(hashlib.sha256(source.encode()).hexdigest(),None)
                    best=min(archive.values(),key=lambda c:c['latency_us']) if archive else None
                    checkpoint()
            parent_lat=parent_for_record.get('latency_us') if parent_for_record.get('correct') else None
            faster=bool(source!=code and child.get('correct') and parent_lat and child['latency_us']<parent_lat*(1-a.improvement_threshold))
            result['valid_faster_edits']+=int(faster)
            # Different concrete patches sharing an action label are not repeated edits.
            action_key=(action,hashlib.sha256(code.encode()).hexdigest(),hashlib.sha256(source.encode()).hexdigest())
            if not faster:result['repeated_ineffective_edits']+=int(action_key in actions_failed);actions_failed.add(action_key)
            transition=record_transition(spec,parent_for_record,child,action,diagnosis,description=candidate.get('change_summary',str(candidate.get('plan',''))),requirements={'language':'cuda','gpu_arch':'sm_86','dtype':'float32','family':task['family']},cost={'cumulative_tokens':client.total_tokens if tokens_known() else None,'elapsed_s':elapsed()})
            transition['applicability_scope']='basic hardware/dtype/family compatibility; action assumptions remain unverified'
            transition['plan_assumptions']=(plan or candidate).get('assumptions',[]) if isinstance(plan or candidate,dict) else []
            if pair:transition['paired_measurement']=pair.get('report_path');transition['paired_valid']=bool(pair.get('correct'))
            transitions.append(transition);dump(out/'transitions.json',transitions)
            event={'candidate':idx,'action':action,'correct':child.get('correct'),'latency_us':child.get('latency_us'),'tokens':client.total_tokens if tokens_known() else None,'elapsed_s':elapsed(),'experiences':included,'used':candidate.get('experience_ids_used',[]),'review':None,'error':str(child.get('error') or '')[-1500:]}
            history.append(event);dump(out/'history.json',history)
            if child.get('correct'):last_failed=None
            else:last_failed=child
            record_crossing(child);checkpoint()
            if multi and remaining():
                review=ask('tester',source,evaluated,experiences)
                dump(out/f'step-{idx:02d}-review.json',review);event['review']=review;dump(out/'history.json',history)
    except StopIteration:
        result['stop_reason']='budget_or_unknown_usage'
    except Exception as e:
        error=f'{type(e).__name__}: {e}';result['error']=error
    search_elapsed=elapsed();final_started=time.monotonic();selected=None;final_reports=[]
    # Independently reject failed candidates and fall back through the full archive,
    # including the original valid seed. Held-out diagnostics never enter the loop.
    for rank,candidate in enumerate(sorted(archive.values(),key=lambda c:c['latency_us'])):
        try:
            final=evaluator.evaluate(a.task,candidate['code'],f'final-{rank:02d}',phase='heldout')
            final_reports.append({'candidate_id':candidate['candidate_id'],'correct':bool(final.get('correct')),'report_path':final.get('report_path')})
            if final.get('correct'):
                paired_final=evaluator.evaluate_pair(a.task,(ROOT/'tasks'/task['baseline']).read_text(),candidate['code'],f'final-{rank:02d}-reference-pair',phase='heldout',repeats=3)
                if not paired_final.get('correct'):
                    final_reports[-1]['paired_correct']=False
                    continue
                selected=candidate
                result['search_baseline_latency_us']=baseline_us
                result.update(correct=True,status='complete',baseline_latency_us=paired_final['parent_latency_us'],best_latency_us=paired_final['child_latency_us'],speedup=paired_final['speedup'],best_candidate_id=candidate['candidate_id'],final_paired_report=paired_final.get('report_path'))
                break
        except Exception as e:
            final_reports.append({'candidate_id':candidate['candidate_id'],'correct':False,'error':f'{type(e).__name__}: {e}'})
    result['final_validation_s']=time.monotonic()-final_started;result['final_validation_attempts']=final_reports
    if selected is None:result.update(correct=False,status='final_validation_failed' if archive else 'no_valid_candidate',best_latency_us=None,speedup=None)
    result['target_reached']=bool(result['correct'] and result['speedup']>=a.target_speedup)
    if result['target_reached']:
        selected_hash=hashlib.sha256(selected['code'].encode()).hexdigest()
        crossing=next((x for x in result['search_target_crossings'] if x['code_hash']==selected_hash),None)
        if crossing:result.update(tokens_to_target=crossing['tokens'],time_to_target_s=crossing['elapsed_s'],attempts_to_target=crossing['attempts'])
    else:result.update(tokens_to_target=None,time_to_target_s=None,attempts_to_target=None)
    if error:result['status']='infrastructure_error';result['error']=error
    result['search_elapsed_s']=search_elapsed
    result['common_reference_setup_s']=baseline.get('total_seconds')
    result['common_reference_compile_invocations']=baseline.get('compile_invocations')
    result['final_validation_compile_invocations']=sum(
        json.loads(p.read_text()).get('compile_invocations',0)
        for p in list(out.glob('final-*/result.json'))+list(out.glob('final-*/paired_result.json')))
    result.update(tokens=client.total_tokens if tokens_known() else None,known_tokens=client.total_tokens,usage_complete=tokens_known(),tokens_complete=tokens_known(),model_calls=client.calls,elapsed_s=elapsed(),kernel_runtime_is_separate=True,
        token_budget_overshoot=max(0,client.total_tokens-a.tokens) if tokens_known() else None,time_budget_overshoot_s=max(0,search_elapsed-a.seconds))
    dump(out/'result.json',result);return result

def profile_query(report,spec):
    # All profiled kernels contribute; missing counters stay unknown. The label
    # is a transparent heuristic hypothesis, never a directly measured fact.
    profile=report.get('profile',{})
    evidence=[]
    if profile.get('available') is not True:
        return {'bottleneck':'unknown','features':spec['features'],'kind':'hypothesis','evidence_source':'profiling unavailable','kernels':[]}
    for kernel in profile.get('kernels',[]):
        metrics=kernel.get('metrics',{})
        def number(*names):
            for name in names:
                v=metrics.get(name);value=v.get('value') if isinstance(v,dict) else v
                if isinstance(value,(int,float)) and not isinstance(value,bool):return float(value)
            return None
        mem=number('dram__throughput.avg.pct_of_peak_sustained_elapsed','DRAM Throughput','Memory Throughput')
        sm=number('sm__throughput.avg.pct_of_peak_sustained_elapsed','Compute (SM) Throughput')
        duration=number('gpu__time_duration.sum','Duration')
        unit=metrics.get('Duration',{}).get('unit') if isinstance(metrics.get('Duration'),dict) else None
        if duration and unit in ('us','µs'):duration*=1000
        if duration and unit=='ms':duration*=1000000
        evidence.append({'kernel':kernel.get('kernel'),'memory_throughput_pct':mem,'compute_throughput_pct':sm,'duration_ns':duration})
    usable=[x for x in evidence if x['memory_throughput_pct'] is not None and x['compute_throughput_pct'] is not None]
    if not usable:return {'bottleneck':'unknown','features':spec['features'],'kind':'hypothesis','evidence_source':'insufficient profiling counters','kernels':evidence}
    duration_weighted=all(x['duration_ns'] and x['duration_ns']>0 for x in usable)
    weights=[x['duration_ns'] if duration_weighted else 1 for x in usable];total=sum(weights)
    mem=sum(x['memory_throughput_pct']*w for x,w in zip(usable,weights))/total
    sm=sum(x['compute_throughput_pct']*w for x,w in zip(usable,weights))/total
    label='memory_bound' if mem>sm and mem>40 else ('compute_bound' if sm>40 else 'low_utilization')
    return {'bottleneck':label,'features':spec['features'],'kind':'hypothesis','evidence_source':'NCU throughput comparison across profiled kernels',
        'aggregation':'duration_weighted' if duration_weighted else 'equal_kernel_weight','memory_throughput_pct':mem,'compute_throughput_pct':sm,
        'profiled_kernel_count':len(evidence),'usable_kernel_count':len(usable),'kernels':evidence}

def parser():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--variant',choices=['M0','M1','M2','M2-random','S1','S2','source'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment',default='E2');p.add_argument('--phase',default='development');p.add_argument('--start',choices=['full','shared'],default='shared')
    p.add_argument('--repeat',type=int,default=0);p.add_argument('--bank');p.add_argument('--provider',choices=['http','codex'],default='http');p.add_argument('--model',default='qwen3-coder-30b-q4');p.add_argument('--base-url',default='http://127.0.0.1:18080/v1')
    p.add_argument('--host',default='user@gpu-host');p.add_argument('--remote-root',default='/path/to/kernelrelay')
    p.add_argument('--candidates',type=int,default=12);p.add_argument('--tokens',type=int,default=120000);p.add_argument('--seconds',type=float,default=1800);p.add_argument('--target-speedup',type=float,default=1.1)
    p.add_argument('--retrieval-k',type=int,default=2);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--max-output-tokens',type=int,default=4096);p.add_argument('--call-timeout',type=int,default=600);p.add_argument('--improvement-threshold',type=float,default=.02)
    return p
if __name__=='__main__':print(json.dumps(run(parser().parse_args()),indent=2))
