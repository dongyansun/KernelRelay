#!/usr/bin/env python3
"""Trusted standalone evaluator with optional real Nsight Compute diagnostics."""
import argparse, csv, fcntl, hashlib, io, json, os, pathlib, random, re, shutil, statistics, subprocess, tempfile, time, uuid
ROOT=pathlib.Path(__file__).resolve().parents[1]
COMPILE_FLAGS=['-O3','-arch=sm_86','-lineinfo','--ptxas-options=-v']

def compile_candidate(candidate,driver,exe,nvcc,timeout,result):
    """Cache compiled artifacts only; every caller must still validate and time.

    One flock per content key serializes builds. A completed cache entry is
    published via directory rename only after nvcc succeeds and its executable
    checksum is recorded. Cache hits verify the metadata and binary checksum.
    """
    candidate=pathlib.Path(candidate);driver=pathlib.Path(driver);exe=pathlib.Path(exe)
    source_bytes=candidate.read_bytes();driver_bytes=driver.read_bytes()
    version=subprocess.run([nvcc,'--version'],capture_output=True,text=True,timeout=min(timeout,15))
    if version.returncode:raise RuntimeError('Cannot identify nvcc toolchain: '+version.stderr[-1000:])
    compiler={'path':str(pathlib.Path(nvcc).resolve()),'version':version.stdout+version.stderr}
    metadata={'schema_version':1,'candidate_sha256':hashlib.sha256(source_bytes).hexdigest(),
              'driver_sha256':hashlib.sha256(driver_bytes).hexdigest(),'compiler':compiler,'flags':COMPILE_FLAGS}
    key=hashlib.sha256(json.dumps(metadata,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result.update(compile_cache_key=key,cache_hit=False,compile_invocations=0,compiler_identity=compiler)
    namespace_value=os.environ.get('KERNELRELAY_COMPILE_CACHE_NAMESPACE','')
    # Hash arbitrary run identifiers instead of allowing path separators or
    # collisions introduced by character replacement into the cache location.
    namespace='run-'+hashlib.sha256(namespace_value.encode()).hexdigest() if namespace_value else 'default'
    result['compile_cache_namespace']=namespace
    cache_root=ROOT/'evaluation/build_cache'/namespace;cache_root.mkdir(parents=True,exist_ok=True)
    entry=cache_root/key
    result['compile_cache_path']=str(entry)
    # Source-relative includes and time/file-sensitive macros require an ordinary
    # build because a source hash cannot certify the external dependency state.
    cacheable=not re.search(rb'^\s*#\s*include\s*"|\b__(?:FILE|DATE|TIME|TIMESTAMP)__\b',source_bytes,re.M)
    if not cacheable:
        result['compile_cache_disabled_reason']='source-relative include or volatile source macro'
        cmd=[nvcc,*COMPILE_FLAGS,str(candidate),str(driver),'-o',str(exe)]
        result['compile_command']=cmd;result['compile_invocations']=1;started=time.monotonic()
        try:p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        finally:result['compile_seconds']=time.monotonic()-started
        return p.returncode,p.stdout+p.stderr
    def valid_entry():
        try:
            saved=json.loads((entry/'metadata.json').read_text());binary=entry/'kernel'
            return saved['inputs']==metadata and saved['binary_sha256']==hashlib.sha256(binary.read_bytes()).hexdigest() and binary.stat().st_size>0 and os.access(binary,os.X_OK)
        except (OSError,ValueError,KeyError,TypeError):return False
    started=time.monotonic()
    with open(cache_root/(key+'.lock'),'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);result['compile_cache_queue_seconds']=time.monotonic()-started
        if valid_entry():
            saved=json.loads((entry/'metadata.json').read_text())
            result.update(cache_hit=True,compile_seconds=0.0,compile_command=saved['compile_command'],cached_binary_sha256=saved['binary_sha256'])
            temp_exe=exe.with_name(exe.name+'.'+uuid.uuid4().hex+'.tmp');shutil.copy2(entry/'kernel',temp_exe);os.replace(temp_exe,exe)
            return 0,(entry/'compile.log').read_text()
        with tempfile.TemporaryDirectory(prefix=key+'.tmp-',dir=cache_root) as td:
            build=pathlib.Path(td);(build/'candidate.cu').write_bytes(source_bytes);(build/'driver.cu').write_bytes(driver_bytes)
            cmd=[nvcc,*COMPILE_FLAGS,str(build/'candidate.cu'),str(build/'driver.cu'),'-o',str(build/'kernel')]
            result['compile_command']=cmd;result['compile_invocations']=1;started=time.monotonic()
            try:p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
            finally:result['compile_seconds']=time.monotonic()-started
            log=p.stdout+p.stderr
            if p.returncode:return p.returncode,log
            binary_hash=hashlib.sha256((build/'kernel').read_bytes()).hexdigest()
            (build/'compile.log').write_text(log)
            saved={'inputs':metadata,'binary_sha256':binary_hash,'compile_command':cmd}
            (build/'metadata.json').write_text(json.dumps(saved,indent=2))
            if entry.exists():shutil.rmtree(entry)
            os.replace(build,entry)
            result['cached_binary_sha256']=binary_hash
            temp_exe=exe.with_name(exe.name+'.'+uuid.uuid4().hex+'.tmp');shutil.copy2(entry/'kernel',temp_exe);os.replace(temp_exe,exe)
            return 0,log

def parse_ncu_csv(text):
    lines=text.splitlines();start=next((i for i,s in enumerate(lines) if s.startswith('"ID",')),None)
    if start is None:return []
    kernels={}
    for row in csv.DictReader(io.StringIO('\n'.join(lines[start:]))):
        if not row.get('Metric Name'):continue
        key=row.get('ID','unknown');k=kernels.setdefault(key,{'kernel':row.get('Kernel Name'),'metrics':{}})
        value=row.get('Metric Value');unit=row.get('Metric Unit')
        try:value=float(value.replace(',',''))
        except (ValueError,AttributeError):pass
        k['metrics'][row['Metric Name']]={'value':value,'unit':unit}
    return list(kernels.values())
def evaluate(task_id,candidate,output,phase='search',nvcc='/usr/local/cuda-12.9/bin/nvcc',timeout=90,profile=False,ncu='/usr/local/cuda-12.9/bin/ncu'):
    started=time.monotonic();output=pathlib.Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    task=next(t for t in json.loads((ROOT/'kernels/catalog.json').read_text())['tasks'] if t['id']==task_id)
    candidate=pathlib.Path(candidate).resolve();exe=output/'kernel';driver=pathlib.Path(__file__).with_name('driver.cu').resolve()
    result={'task_id':task_id,'phase':phase,'candidate_path':str(candidate),'code_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'driver_sha256':hashlib.sha256(driver.read_bytes()).hexdigest(),'task':task,'correct':False,'profile':{'available':False,'requested':profile}}
    result.update(cache_hit=False,compile_invocations=0)
    try:
        returncode,compile_log=compile_candidate(candidate,driver,exe,nvcc,timeout,result)
        (output/'compile.log').write_text(compile_log)
        result['compiler_resources']={'register_counts':[int(x) for x in re.findall(r'Used (\d+) registers',compile_log)],'shared_memory_bytes':[int(x) for x in re.findall(r'(\d+) bytes smem',compile_log)]}
        if returncode:result.update(status='compile_failed',error=compile_log[-12000:]);return result
        args=[str(exe),str(0 if task['family']=='rms' else 1),str(task['B']),str(task['D']),str(task['x_col_stride']),str(task['x_padding']),str(task['residual_padding']),str(task['output_padding']),str(task['layout']),str(797 if phase=='search' else 987643),str(int(phase=='validate'))]
        with open('/tmp/kernelrelay-gpu-evaluation.lock','a') as lock:
            t=time.monotonic();fcntl.flock(lock,fcntl.LOCK_EX);result['gpu_queue_seconds']=time.monotonic()-t
            t=time.monotonic();p=subprocess.run(args,capture_output=True,text=True,timeout=timeout);result['evaluation_seconds']=time.monotonic()-t
            (output/'run.log').write_text(p.stdout+p.stderr)
            if p.returncode:result.update(status='runtime_failed',error=(p.stdout+p.stderr)[-6000:]);return result
            records=[json.loads(line) for line in p.stdout.splitlines() if line.startswith('{')]
            if not records:result.update(status='runtime_failed',error='No JSON measurement');return result
            result.update(records[-1]);result['status']='valid' if result['correct'] else 'incorrect'
            if profile and result['correct']:
                pargs=[ncu,'--target-processes','all','--launch-count','20','--set','basic','--csv']+args[:-1]+['2']
                result['profile_command']=pargs;t=time.monotonic()
                try:
                    prof=subprocess.run(pargs,capture_output=True,text=True,timeout=timeout)
                    (output/'profile.csv').write_text(prof.stdout);(output/'profile.log').write_text(prof.stderr)
                    kernels=parse_ncu_csv(prof.stdout)
                    result['profile']={'requested':True,'available':bool(kernels) and prof.returncode==0,'kernels':kernels,'raw_csv':str(output/'profile.csv'),'error':None if kernels and prof.returncode==0 else (prof.stdout+prof.stderr)[-6000:]}
                except (FileNotFoundError,subprocess.TimeoutExpired) as e:result['profile']={'requested':True,'available':False,'error':str(e)}
                result['profiling_seconds']=time.monotonic()-t
        return result
    except (subprocess.TimeoutExpired,FileNotFoundError) as e:
        result.update(status='timeout' if isinstance(e,subprocess.TimeoutExpired) else 'tool_missing',error=str(e));return result
    finally:
        result['total_seconds']=time.monotonic()-started
        (output/'result.json').write_text(json.dumps(result,indent=2))
def evaluate_pair(task_id,parent,child,output,phase='heldout',repeats=3,seed=123):
    """Independent alternating/randomized parent-child remeasurement, with all raw runs retained."""
    output=pathlib.Path(output);rng=random.Random(seed);runs={'parent':[],'child':[]};order=[]
    for trial in range(repeats):
        labels=['parent','child'];rng.shuffle(labels);order.append(labels)
        for label in labels:
            runs[label].append(evaluate(task_id,parent if label=='parent' else child,output/f'{trial}_{label}',phase))
    valid=all(r.get('correct') and r.get('latency_us') for values in runs.values() for r in values)
    summary={'task_id':task_id,'correct':bool(valid),'ordering':order,'runs':runs,
        'compile_invocations':sum(r.get('compile_invocations',0) for values in runs.values() for r in values),
        'compile_seconds':sum(r.get('compile_seconds',0) for values in runs.values() for r in values)}
    if valid:
        pt=statistics.median(r['latency_us'] for r in runs['parent']);ct=statistics.median(r['latency_us'] for r in runs['child'])
        summary.update(parent_latency_us=pt,child_latency_us=ct,speedup=pt/ct,relative_latency_reduction=(pt-ct)/pt)
    output.mkdir(parents=True,exist_ok=True);(output/'paired_result.json').write_text(json.dumps(summary,indent=2));return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--candidate',required=True);p.add_argument('--output',required=True);p.add_argument('--phase',choices=['search','heldout','validate'],default='search');p.add_argument('--nvcc',default='/usr/local/cuda-12.9/bin/nvcc');p.add_argument('--profile',action='store_true');p.add_argument('--ncu',default='/usr/local/cuda-12.9/bin/ncu');a=p.parse_args()
    print(json.dumps(evaluate(a.task,a.candidate,a.output,a.phase,a.nvcc,profile=a.profile,ncu=a.ncu)))
if __name__=='__main__':main()
