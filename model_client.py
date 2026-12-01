"""Provider-neutral calls with raw request/response and cost accounting.
No credentials are written to logs. GPU kernel execution is handled separately.
"""
from __future__ import annotations
import json, os, subprocess, time, urllib.request
from pathlib import Path

class ModelClient:
    def __init__(self, provider='http', model='', base_url='http://127.0.0.1:8080/v1', log_dir='results/calls', temperature=0.6, max_tokens=4096, timeout=600):
        self.provider,self.model,self.base_url=provider,model,base_url.rstrip('/')
        self.log_dir=Path(log_dir);self.log_dir.mkdir(parents=True,exist_ok=True)
        self.temperature,self.max_tokens,self.timeout=temperature,max_tokens,timeout
        self.total_tokens=0;self.calls=0;self.usage_complete=True
    def call(self,prompt,role='single',seed=None):
        cid=f'{time.time_ns()}-{role}';p=self.log_dir/cid;p.mkdir()
        (p/'prompt.txt').write_text(prompt)
        started=time.monotonic()
        usage={};answer='';error=None
        try:
            if self.provider=='http':
                body={'model':self.model,'messages':[{'role':'user','content':prompt}], 'temperature':self.temperature,'max_tokens':self.max_tokens,'stream':False,'response_format':{'type':'json_object'}}
                if seed is not None:body['seed']=seed
                (p/'request.json').write_text(json.dumps(body,indent=2))
                headers={'Content-Type':'application/json'}
                key=os.environ.get('KERNELRELAY_API_KEY') or os.environ.get('OPENAI_API_KEY')
                if key:headers['Authorization']='Bearer '+key
                req=urllib.request.Request(self.base_url+'/chat/completions',data=json.dumps(body).encode(),headers=headers)
                with urllib.request.urlopen(req,timeout=self.timeout) as r:raw=json.load(r)
                (p/'response.json').write_text(json.dumps(raw,indent=2))
                answer=raw['choices'][0]['message'].get('content') or ''
                usage=raw.get('usage',{})
                if 'total_tokens' not in usage:raise RuntimeError('Provider did not return token usage; cannot run cost comparison.')
            elif self.provider=='codex':
                # Public CLI login; never read or copy authentication tokens.
                cmd=['codex','exec','--ephemeral','--json','-c','model_reasoning_effort="high"','-s','read-only','-C','/tmp','--skip-git-repo-check','-o',str(p.resolve()/'answer.txt')]
                if self.model:cmd+=['-m',self.model]
                cmd+=['-']
                result=subprocess.run(cmd,input=prompt+'\nReturn only the requested response. Do not use tools or read files.',text=True,capture_output=True,timeout=self.timeout)
                (p/'events.jsonl').write_text(result.stdout);(p/'stderr.txt').write_text(result.stderr)
                for line in result.stdout.splitlines():
                    try:event=json.loads(line)
                    except ValueError:continue
                    if event.get('type')=='turn.completed':usage=event.get('usage',{})
                if result.returncode:raise RuntimeError('Codex call failed; inspect sanitized call directory.')
                answer=(p/'answer.txt').read_text()
                if 'input_tokens' not in usage:raise RuntimeError('No CLI token usage returned')
                usage['total_tokens']=usage['input_tokens']+usage.get('output_tokens',0)
            else:raise ValueError('Unknown provider '+self.provider)
        except subprocess.TimeoutExpired as e:
            error='Model call timed out; token usage may be incomplete'
            partial=e.stdout or ''
            if isinstance(partial,bytes):partial=partial.decode(errors='replace')
            (p/'partial_events.jsonl').write_text(partial)
            self.usage_complete=False
        except Exception as e:
            error=f'{type(e).__name__}: {e}'
            if not usage:self.usage_complete=False
        elapsed=time.monotonic()-started
        count=usage.get('total_tokens',0);self.total_tokens+=count;self.calls+=1
        record={'call_id':cid,'role':role,'model':self.model,'provider':self.provider,'usage':usage,'elapsed_s':elapsed,'error':error,'usage_complete':self.usage_complete}
        (p/'accounting.json').write_text(json.dumps(record,indent=2))
        if error:raise RuntimeError(error)
        return {'text':answer,'tokens':count,'elapsed_s':elapsed,'call_id':cid,'usage':usage}

def extract_code(text):
    import re
    fenced=re.findall(r'```(?:cuda|cpp|c\+\+|c)?\s*\n(.*?)```',text,re.S)
    candidates=[s for s in fenced if 'launch(' in s or 'launch (' in s]
    if candidates:return max(candidates,key=len)
    if not fenced and ('launch(' in text or 'launch (' in text):return text
    raise ValueError('Response contains no complete CUDA launch implementation')
