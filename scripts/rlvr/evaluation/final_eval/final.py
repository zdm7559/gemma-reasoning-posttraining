"""One-shot sealed continuation evaluation and protocol locking.

``lock_protocol`` freezes model/adapter hashes, the evaluation configuration
and code hashes before the test split is unsealed.  ``unseal`` verifies the
three-way zero-overlap checks and writes a local frozen copy.  This tool needs
the local frozen pool and the original v2 pool metadata; they are not tracked.
"""

import json, os, subprocess, sys, time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("GEMMA_RL_FINAL_EVAL_OUT", SCRIPTS.parents[1] / "outputs/final_evaluation"))
if not __package__:
    sys.path.insert(0, str(SCRIPTS.parents[1]))
from scripts.rlvr.runtime import c, HERE, BANK, RUNS, V2, read, sha, monitored, TRAIN_IDS
from scripts.rlvr import options
from scripts.rlvr.sampling import queueing as q, scheduler

MODELS = dict(S0=(RUNS/'baseline_s0',0),
              Exp4_020=(RUNS/'exp4_soft05_g4_40r',20))
TEST = OUT/'continuation/test.json'
SOURCE = V2/'bank/pool.json'
VAL = c.VAL/'validation_inputs.jsonl'
ARGS = options.parse('--run final_eval_unsealed --balance_eval --max_num_seqs 48 --gpu_memory_utilization 0.95 --compact_graph --vllm_kv_cache_dtype auto'.split())


def freeze(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        c.write(path, data)


def lock_protocol():
    m = read(BANK/'manifest.json')
    assert sha(SOURCE) == m['source_sha'] == read(V2/'bank/manifest.json')['pool_sha']
    assert sha(c.VAL/'generation_config.json') == m['config']
    models = {}
    for name, (root, step) in MODELS.items():
        folder = q.policy(root,step)
        models[name] = dict(path=str(folder), weights=q.identity(root,step), config=sha(folder/'adapter_config.json'))
    cfg = scheduler.config(ARGS)
    meta = read(next(MODELS['Exp4_020'][0].glob('evaluations/policy-020/dev/queue.json')))['meta']
    assert meta['engine'] == cfg and meta['balance_eval'] and meta['temperature']==0 and meta['group']==1
    assert meta['policy']==models['Exp4_020']['weights'] and meta['config']==m['config']
    version = subprocess.check_output([c.VP,'-B','-c','import importlib.metadata as m;print(m.version("vllm"))'],text=True).strip()
    assert version.split('+')[0]=='0.32.0'
    freeze(OUT/'protocol.json',dict(models=models, revision=m['revision'], config=m['config'],
        source=str(SOURCE), source_sha=m['source_sha'], validation=str(VAL), validation_sha=sha(VAL),
        vllm=version, dtype='bfloat16',quantization='bitsandbytes',kv_cache_dtype='auto',temperature=0,
        max_model_len=8704,n=1, devices=list(TRAIN_IDS), test_engine=cfg,validation_engine=dict(
        max_num_seqs=48,enforce_eager=True,gpu_memory_utilization=0.90),score_continuation='compat.reward',
        score_mixed='notebook_correct',test='exact two-sided McNemar, unadjusted',
        code={str(p):sha(p) for p in [HERE/'sampling/engine.py',HERE/'sampling/queueing.py',HERE/'sampling/scheduler.py',HERE/'compat.py',c.SFT_SCRIPTS/'resume_validation_vllm.py']}))
    return meta


def unseal():
    pool = read(SOURCE)
    rows = pool['test']
    assert len(rows)==256 and len({r['order'] for r in rows})==256
    pool['dev_256'], pool['train'] = pool['train'][-256:], pool['train'][:-256]
    overlap = {}
    for name in ['train','dev_256','probe']:
        other = q.pool(name)
        assert pool[name]==other
        overlap[name] = {}
        for key in ['sample_id','input_sha256','structure']:
            values = {r[key] for r in rows}
            hits = len(values & {r[key] for r in other})
            assert len(values)==256 and hits==0
            overlap[name][key]=hits
    for group in pool.values():
        for r in group:
            assert q.signature(r['input_ids'])==r['input_sha256']
            assert len(r['input_ids'])+r['max_new_tokens']<=8704
    freeze(TEST,rows)
    freeze(OUT/'continuation/audit.json',dict(path=str(TEST),sha256=sha(TEST),overlap=overlap,
        counts={k:len(v) for k,v in pool.items()},manifest=read(BANK/'manifest.json')))
    c.log('audit',sha(TEST),overlap)
    return rows


def evaluate():
    meta = lock_protocol()
    rows = unseal()
    for name,(root,step) in MODELS.items():
        spec = dict(meta,phase='test',step=step,policy=q.identity(root,step),pool_sha=sha(TEST))
        queue = q.Coordinator((OUT/'continuation'/name,rows,spec))
        if not queue.stop:
            eng = scheduler.Engines(OUT,ARGS)
            start = time.time()
            c.log('continuation', name, 'start')
            with monitored(queue.folder):
                guard = scheduler.Guard(OUT,'continuation-'+name,ARGS.gpu_limit_mib,ARGS.min_free_mib,devices=eng.devices)
                try:
                    eng.work(queue,root,step,eng.cfg,guard)
                finally:
                    guard.finish(eng.cfg)
                    eng.close(force=True)
                    c.write(queue.folder/f'wall-{start}.json',dict(start=start,end=time.time()))
        assert queue.stop and len(queue.done)==256
        c.log('continuation',name,'complete',queue.summary()['hits'])


if __name__=='__main__':
    c.setup()
    with c.lock(OUT/'.job'):
        evaluate()

__all__ = [
    "ARGS",
    "MODELS",
    "OUT",
    "SOURCE",
    "TEST",
    "VAL",
    "evaluate",
    "freeze",
    "lock_protocol",
    "unseal",
]
