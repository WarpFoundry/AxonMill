"""Paired prompt-lookup measurements using official Transformers and resident MuxRT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import uuid
from target import model_from, generate


def stage(a):
    dest = a.output/'package'
    (dest/'target').mkdir(parents=True)
    files = []
    for f in sorted(a.target.iterdir()):
        if f.suffix in ('.safetensors','.json','.txt','.jinja'):
            os.link(f.resolve(),dest/'target'/f.name)
            files.append('target/'+f.name)
    shutil.copyfile(Path(__file__).with_name('target.py'),dest/'target.py')
    shutil.copyfile(a.muxrt_root/'src/plugins/decoding/prompt_lookup.py',dest/'prompt_lookup.py')
    core = dict(context=a.context, requires=['cuda'], resident_mib={'$device':a.grant-768,'cpu:0':2048},
                work_mib={'$device':512},session_mib={'$device':256})
    base=dict(core,profile='ar',files=['target.py',*files])
    method=dict(core,profile='lookup',speculative_decoding=dict(entrypoint='prompt_lookup:bind',
                options=dict(draft_tokens=a.width,max_ngram=a.ngram,rounds_per_step=a.rounds,graph_capacity=a.graph_capacity)),
                plugin_warmups=dict(speculative_decoding=dict(input_ids=[1,2,3,4,1,2])))
    manifest=dict(abi=1,model=a.target.name,tasks=['spec-generate'],entrypoint='target:load',
                  files=['target.py','prompt_lookup.py',*files],targets=dict(cuda=[base,method]))
    (dest/'muxrt_model.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dest


def record(a, client):
    rows=list(map(json.loads,a.panel.read_text().splitlines()))
    if any(len(r['input_ids'])!=1 or len(r['input_ids'][0])+a.tokens>a.context for r in rows):
        raise ValueError('input exceeds declared batch or context')
    for r in rows:
        client(r['input_ids'][0])
    with (a.output/'trials.jsonl').open('x') as out:
        for repeat in range(a.repeats):
            for row in rows:
                start=perf_counter()
                result=client(row['input_ids'][0])
                elapsed=perf_counter()-start
                if len(result['token_ids']) < a.tokens:
                    raise ValueError('generation stopped before the fixed budget')
                actual=len(result['token_ids'])
                # Some upstream versions return the complete accepted suffix past the cap.
                result['token_ids']=[result['token_ids'][:a.tokens]]
                print(json.dumps(dict(**row,repeat=repeat,elapsed_s=elapsed,returned_tokens=actual,**result)),
                      file=out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=('ar','official','muxrt','muxrt-ar'))
    for name in ('target','output','panel','muxrt-root','binary','worker-python','cache'):
        p.add_argument('--'+name,type=Path,required=name in ('target','output','panel'))
    for name,default in [('width',4),('ngram',2),('context',1024),('tokens',64),('repeats',8),
                         ('grant',12288),('rounds',4),('graph-capacity',0)]:
        p.add_argument('--'+name,type=int,default=default)
    a=p.parse_args()
    a.output.mkdir(parents=True)
    (a.output/'workload.json').write_text(json.dumps(dict(arm=a.arm,panel_sha256=hashlib.sha256(a.panel.read_bytes()).hexdigest(),
        width=a.width,max_ngram=a.ngram,output_tokens=a.tokens,repeats=a.repeats,target=a.target.name),indent=2)+'\n')
    if a.arm in ('ar','official'):
        model=model_from(a.target)
        opts=dict(prompt_lookup_num_tokens=a.width,max_matching_ngram_size=a.ngram) if a.arm=='official' else {}
        record(a,lambda ids:dict(token_ids=generate(model,ids,a.tokens,opts)))
        return
    from axonmill.measure import endpoints,exchange
    pkg=stage(a)
    with endpoints(a.binary,[pkg],a.worker_python,a.cache,a.output,1024,native=True,
                   profile='lookup' if a.arm=='muxrt' else 'ar') as sock:
        def client(ids):
            req=dict(id=uuid.uuid4().hex,task='spec-generate',model=a.target.name,
                     input=dict(input_ids=ids,max_new_tokens=a.tokens,stop_ids=[]))
            return exchange(sock,req)['ok']
        record(a,client)


if __name__=='__main__':
    main()
