"""Full-dataset routing and speculative decoding; resumable by completed batch.

This uses Transformers BF16 models and the same explicit KV-cache backend for
every controller, not vLLM serving. GPUs: the 72B target is sharded over the
devices listed in ALLOC_TARGET_GPUS (default "0,1,2,3", indices within
CUDA_VISIBLE_DEVICES) and the 0.5B draft runs on ALLOC_DRAFT_GPU (default: the
last target GPU). Model weights must already be in the local Hugging Face cache.
"""
import argparse
from dataclasses import asdict
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import re
import subprocess
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
REVISIONS = {'qwen72b':'495f39366efef23836d0cfae4fbe635880d2be31',
             'qwen0.5b':'7ae557604adf67be50417f59c2c2f167def9a775'}
MODELS = {'qwen72b':'Qwen/Qwen2.5-72B-Instruct','qwen0.5b':'Qwen/Qwen2.5-0.5B-Instruct'}
CAPS = {'gsm8k':512,'math500':1024}
POLICIES = ['target','small','route_0.5','route_0.8','route_0.95','route_0.99',
            'route_map','spec_fixed_16','spec_dynamic_0.4','spec_map']


def atomic(path,obj):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n'); temp.replace(path)


def read_jsonl(path):
    if not Path(path).exists():return []
    # splitlines() also splits legal Unicode paragraph separators inside JSON
    # strings. JSONL records are delimited by actual newline bytes only.
    with Path(path).open() as f:return [json.loads(line) for line in f]


ITEM_COUNTS = {'gsm8k':1319,'math500':500}


@lru_cache(maxsize=1)
def source_items():
    """Read the core GSM8K/MATH-500 items from data/items.jsonl, in file order,
    without materializing the unrelated tasks in that file."""
    result={};pattern=re.compile(r'"item_id"\s*:\s*"((?:gsm8k|math500):[^"]+)"')
    with (ROOT/'data/items.jsonl').open() as f:
        for line in f:
            if pattern.search(line[:256]) is None:continue
            r=json.loads(line)
            if r['dataset'] in CAPS:result[r['item_id']]=r
    for ds,n in ITEM_COUNTS.items():
        found=sum(r['dataset']==ds for r in result.values())
        if found!=n:raise ValueError(f'Expected {n} {ds} items in data/items.jsonl, found {found}')
    return result


def dataset_items(ds):
    return [r for r in source_items().values() if r['dataset']==ds]


def gpu_status():
    """Free/used memory of the visible CUDA devices (recorded for provenance)."""
    import torch
    status={}
    for i in range(torch.cuda.device_count()):
        free,total=torch.cuda.mem_get_info(i)
        status[i]=dict(free_mb=free//2**20,used_mb=(total-free)//2**20)
    return status


def wait_devices(out):
    big=[int(x) for x in os.environ.get('ALLOC_TARGET_GPUS','0,1,2,3').split(',')]
    small=int(os.environ.get('ALLOC_DRAFT_GPU',big[-1]))
    return big,small,gpu_status()


def load_models(out,batch):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from src.architecture_flops import architecture
    from src.allocation_engine import CachedModel
    torch.set_num_threads(4)
    # Stable attention accumulation and unrounded vocabulary logits avoid
    # BF16 near-tie changes between incremental and block verification.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    big,small,g=wait_devices(out)
    print('Loading target on',big,'and draft on',small,flush=True)
    # A 42-GiB weight-placement ceiling leaves cache/temporary headroom on each
    # target GPU even when other jobs remain. Never permit CPU/disk offload.
    limits={i:min(42*1024**3,(g[i]['free_mb']-12000)*1024**2) for i in big}
    target=AutoModelForCausalLM.from_pretrained(MODELS['qwen72b'],revision=REVISIONS['qwen72b'],
        local_files_only=True,torch_dtype=torch.bfloat16,device_map='auto',max_memory=limits,
        attn_implementation='sdpa',low_cpu_mem_usage=True)
    placements=getattr(target,'hf_device_map',{})
    if any(str(v) in ['cpu','disk'] for v in placements.values()):
        raise RuntimeError('CPU/disk offload would invalidate timing; reduce batch size or wait for memory.')
    print('Target weights ready.',flush=True)
    draft=AutoModelForCausalLM.from_pretrained(MODELS['qwen0.5b'],revision=REVISIONS['qwen0.5b'],
        local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':small},
        attn_implementation='sdpa',low_cpu_mem_usage=True)
    print('Draft weights ready.',flush=True)
    tok=AutoTokenizer.from_pretrained(MODELS['qwen72b'],revision=REVISIONS['qwen72b'],local_files_only=True)
    print('Tokenizer ready.',flush=True)
    eos=target.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    atomic(out/'runtime.json',dict(gpu_initial=g,target_placement=placements,draft_gpu=small,
        torch_version=torch.__version__,eos_ids=sorted(eos),target_attention=target.config._attn_implementation,
        precision=dict(weights='bfloat16',attention='math SDPA',reduced_bf16_reduction=False,
                       vocabulary_projection='float32',max_new_positions_per_forward=128),
        clock_definition='Wall time since beginning of this same-policy batch; includes packing, dispatch, and co-batched work. Shared GPUs.',
        flops_definition='Logical architecture matmul FLOPs for real forwarded positions and requested logits. Padded tensor-shape FLOPs are also saved.',
        map_cost='Acquisition logged separately and excluded from controller ledgers.'))
    # Full-cohort preflight: maximum prompt+output is 1,859 tokens, so a
    # 2,048-token pool covers every item without the old 4,096-token allocation.
    q=CachedModel(draft,architecture('qwen0.5b'),batch,2048)
    p=CachedModel(target,architecture('qwen72b'),batch,2048)
    q.fp32_head=p.fp32_head=True
    warm=tok.apply_chat_template([{'role':'user','content':'Compute one plus one.'}],
        tokenize=True,add_generation_prompt=True)
    histories=[list(warm) for _ in range(batch)]
    t0=time.perf_counter()
    for _ in range(4):
        q.predict([(i,h,1) for i,h in enumerate(histories)],confidence=True)
        pred=p.predict([(i,h,1) for i,h in enumerate(histories)])
        for i,h in enumerate(histories):h.append(pred[i][0][0])
    print(f'Warm-up complete in {time.perf_counter()-t0:.1f}s.',flush=True)
    reset(q,p)
    return q,p,tok,eos


def prepare_items(tok,ds):
    pool=dataset_items(ds)
    assert len(pool)==ITEM_COUNTS[ds]
    result=[]
    for it in pool:
        prompt=tok.apply_chat_template([{'role':'user','content':it['prompt']}],
            tokenize=True,add_generation_prompt=True)
        assert len(prompt)+CAPS[ds]<=2048
        result.append(dict(item_id=it['item_id'],dataset=ds,prompt_ids=prompt))
    # Deterministic shuffle avoids sorting by difficulty/length or selecting outcomes.
    random.Random(20260924).shuffle(result)
    return result


def reset(q,p):
    q.reset();p.reset()


def combine_ledger(q,p,i):
    ql,pl=asdict(q.ledgers[i]),asdict(p.ledgers[i])
    return dict(small_ledger=ql,target_ledger=pl,
        logical_flops=ql['flops']+pl['flops'],
        padded_flops=ql['padded_flops']+pl['padded_flops'])


def end_record(item,policy,tokens,elapsed,finish,q,p,i,stats,tok):
    return dict(item_id=item['item_id'],dataset=item['dataset'],policy=policy,
        output_ids=tokens,text=tok.decode(tokens,skip_special_tokens=True),
        output_tokens=len(tokens),prompt_tokens=len(item['prompt_ids']),
        elapsed_s=elapsed,finish_reason=finish,**combine_ledger(q,p,i),**stats)


def generate_route(items,policy,q,p,tok,eos,references=None,maps=None):
    reset(q,p)
    histories=[list(it['prompt_ids']) for it in items]
    outputs=[[] for it in items]
    active=list(range(len(items))); result={}
    stats=[dict(delegated_tokens=0,map_unavailable_steps=0,map_bit_disagreements=0) for _ in items]
    t0=time.perf_counter();rounds=0
    is_target=policy=='target'; is_small=policy=='small'; is_map=policy=='route_map'
    def emit(i,token,small):
        stats[i]['delegated_tokens']+=int(small)
        outputs[i].append(token);histories[i].append(token)
        if token in eos or len(outputs[i])>=CAPS[items[i]['dataset']]:
            result[i]=end_record(items[i],policy,outputs[i],time.perf_counter()-t0,
                'eos' if token in eos else 'length',q,p,i,stats[i],tok)
    while active:
        # Queue target requests instead of forcing a target invocation on every
        # global token step. This schedule is identical for all routing gates.
        pending=set(active) if is_target else set()
        advancing=[] if is_target else list(active)
        for _ in range(16):
            if not advancing:break
            eligible={}
            if is_map:
                for i in advancing:
                    n=len(outputs[i]);ref=references[i]['output_ids']
                    eligible[i]=(n<len(ref) and outputs[i]==ref[:n])
                query_small=[i for i in advancing if eligible[i] and maps[i]['match'][len(outputs[i])]]
            else:query_small=advancing
            qr=q.predict([(i,histories[i],1) for i in query_small],confidence=not is_map)
            continuing=[]
            for i in advancing:
                defer=False
                if is_map:
                    n=len(outputs[i]);ref=references[i]['output_ids']
                    if not eligible[i]:
                        stats[i]['map_unavailable_steps']+=1;defer=True
                    elif not maps[i]['match'][n]:defer=True
                    elif qr[i][0][0]!=ref[n]:
                        stats[i]['map_bit_disagreements']+=1;defer=True
                elif not is_small:
                    defer=qr[i][1][0]<float(policy.split('_')[1])
                if defer:pending.add(i)
                else:
                    emit(i,qr[i][0][0],True)
                    if i not in result:continuing.append(i)
            advancing=continuing
        deferred=sorted(pending)
        pr=p.predict([(i,histories[i],1) for i in deferred])
        for i in deferred:emit(i,pr[i][0][0],False)
        active=[i for i in active if i not in result]
        rounds+=1
        if rounds%64==0:
            print(f'  {policy}: round {rounds}, {len(active)} active, {time.perf_counter()-t0:.1f}s',flush=True)
    return [result[i] for i in range(len(items))]


def acquire_map(items,references,q,p):
    reset(q,p)
    t0=time.perf_counter()
    requests=[]
    for i,(it,ref) in enumerate(zip(items,references)):
        assert ref['output_ids']
        requests.append((i,it['prompt_ids']+ref['output_ids'][:-1],len(ref['output_ids'])))
    got=q.predict(requests)
    result=[]
    for i,(it,ref) in enumerate(zip(items,references)):
        bits=[int(a==b) for a,b in zip(got[i][0],ref['output_ids'])]
        assert len(bits)==len(ref['output_ids'])
        result.append(dict(item_id=it['item_id'],dataset=it['dataset'],match=bits,
            includes_eos=True,source='original_generated_ids',acquisition_ledger=asdict(q.ledgers[i]),
            acquisition_batch_seconds=time.perf_counter()-t0))
    return result


def generate_spec(items,policy,q,p,tok,eos,references,maps):
    reset(q,p)
    histories=[list(it['prompt_ids']) for it in items]; outputs=[[] for _ in items]
    active=list(range(len(items)));result={}
    stats=[dict(drafted_tokens=0,accepted_tokens=0,discarded_tokens=0,verification_calls=0,
                map_unavailable_steps=0,map_bit_disagreements=0) for _ in items]
    t0=time.perf_counter(); rounds=0
    while active:
        drafts={i:[] for i in active}; ceilings={}
        dynamic={}
        for i in active:
            remain=CAPS[items[i]['dataset']]-len(outputs[i]); ceiling=min(16,remain)
            dynamic[i]=policy.startswith('spec_dynamic')
            if policy=='spec_map':
                ref=references[i]['output_ids']; n=len(outputs[i])
                if n<len(ref) and outputs[i]==ref[:n]:
                    bits=maps[i]['match'];run=0
                    while run<ceiling and n+run<len(bits) and bits[n+run]:run+=1
                    ceiling=run
                else:
                    stats[i]['map_unavailable_steps']+=1;dynamic[i]=True
            elif policy.startswith('spec_fixed'):
                ceiling=min(int(policy.split('_')[-1]),remain)
            ceilings[i]=ceiling
        drafting=[i for i in active if ceilings[i]>0]
        while drafting:
            pred=q.predict([(i,histories[i]+drafts[i],1) for i in drafting],confidence=True)
            ongoing=[]
            for i in drafting:
                token=pred[i][0][0];conf=pred[i][1][0];drafts[i].append(token)
                if token not in eos and len(drafts[i])<ceilings[i] and (not dynamic[i] or conf>=.4):
                    ongoing.append(i)
            drafting=ongoing
        pred=p.predict([(i,histories[i]+drafts[i],len(drafts[i])+1) for i in active])
        for i in active:
            proposed=drafts[i];targets=pred[i][0];j=0
            while j<len(proposed) and proposed[j]==targets[j]:j+=1
            additions=proposed[:j]+[targets[j]]
            accepted=0
            for k,token in enumerate(additions):
                outputs[i].append(token);histories[i].append(token)
                if k<j:accepted+=1
                if token in eos or len(outputs[i])>=CAPS[items[i]['dataset']]:break
            stats[i]['drafted_tokens']+=len(proposed)
            stats[i]['accepted_tokens']+=accepted
            stats[i]['discarded_tokens']+=len(proposed)-accepted
            stats[i]['verification_calls']+=1
            q.truncate(i,len(histories[i])-1);p.truncate(i,len(histories[i])-1)
            if policy=='spec_map' and j<len(proposed):stats[i]['map_bit_disagreements']+=1
            if outputs[i][-1] in eos or len(outputs[i])>=CAPS[items[i]['dataset']]:
                result[i]=end_record(items[i],policy,outputs[i],time.perf_counter()-t0,
                    'eos' if outputs[i][-1] in eos else 'length',q,p,i,stats[i],tok)
                result[i]['target_ids_identical']=outputs[i]==references[i]['output_ids']
        active=[i for i in active if i not in result]
        rounds+=1
        if rounds%32==0:
            print(f'  {policy}: round {rounds}, {len(active)} active, {time.perf_counter()-t0:.1f}s',flush=True)
    return [result[i] for i in range(len(items))]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='experiments/live-allocation/full')
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--datasets',nargs='+',default=['math500','gsm8k'],choices=list(CAPS))
    ap.add_argument('--policies',nargs='+',default=POLICIES,choices=POLICIES+['spec_fixed_4','spec_fixed_8'])
    ap.add_argument('--pilot',type=int,default=0)
    args=ap.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    # Validate data before allocating/loading model weights.
    source_items()
    for ds in args.datasets:
        assert len(dataset_items(ds))==ITEM_COUNTS[ds]
    manifest=dict(schema=1,pilot_only=bool(args.pilot),pilot_items=args.pilot,batch_size=args.batch_size,
        datasets=args.datasets,policies=args.policies,revisions=REVISIONS,output_caps=CAPS,
        routing_batch_schedule='Flush deferred target requests after at most 16 small-model steps; same scheduler for all gates.',
        reference='Fresh greedy Qwen-72B output, regardless of answer correctness.',
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'src/live_allocation.py',ROOT/'src/allocation_engine.py',ROOT/'src/architecture_flops.py']})
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=manifest:
        raise ValueError('Configuration/source differs from the existing run; use another output directory.')
    atomic(out/'manifest.json',manifest)
    (out/'source').mkdir(exist_ok=True)
    for path in manifest['sources']:
        shutil.copy2(ROOT/path,out/'source'/Path(path).name)
    atomic(out/'status.json',dict(stage='loading_models',time=time.time()))
    q,p,tok,eos=load_models(out,args.batch_size)
    start=time.perf_counter(); count=0
    for ds in args.datasets:
        items=prepare_items(tok,ds)
        if args.pilot:items=items[:args.pilot]
        for offset in range(0,len(items),args.batch_size):
            batch=items[offset:offset+args.batch_size]
            batchdir=out/ds/f'batch-{offset:05d}';batchdir.mkdir(parents=True,exist_ok=True)
            def status(policy):
                atomic(out/'status.json',dict(stage='running',dataset=ds,batch_offset=offset,
                    batch_size=len(batch),policy=policy,elapsed_seconds=time.perf_counter()-start,
                    pilot_only=bool(args.pilot),time=time.time(),gpu_status=gpu_status()))
            target_path=batchdir/'target.json'
            if target_path.exists():refs=json.loads(target_path.read_text())
            else:
                status('target'); print(ds,offset,'target',flush=True)
                refs=generate_route(batch,'target',q,p,tok,eos);atomic(target_path,refs)
            assert [r['item_id'] for r in refs]==[r['item_id'] for r in batch]
            map_path=batchdir/'map.json'
            if map_path.exists():maps=json.loads(map_path.read_text())
            else:
                status('map_acquisition');print(ds,offset,'map acquisition',flush=True)
                maps=acquire_map(batch,refs,q,p);atomic(map_path,maps)
            # Stable alternating order reduces systematic time-of-run advantages.
            policies=[x for x in args.policies if x!='target']
            random.Random(20260924+offset).shuffle(policies)
            for policy in policies:
                dest=batchdir/f'{policy}.json'
                if dest.exists():continue
                status(policy);print(ds,offset,policy,flush=True)
                if policy.startswith('spec_'):
                    records=generate_spec(batch,policy,q,p,tok,eos,refs,maps)
                else:
                    records=generate_route(batch,policy,q,p,tok,eos,refs,maps)
                for r,ref in zip(records,refs):r['target_ids_identical']=r['output_ids']==ref['output_ids']
                atomic(dest,records);count+=len(records)
            print(f'Completed {ds} batch {offset}, elapsed {time.perf_counter()-start:.1f}s',flush=True)
    atomic(out/'status.json',dict(stage='complete',pilot_only=bool(args.pilot),time=time.time(),
        elapsed_seconds=time.perf_counter()-start,new_policy_responses=count))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    main()
