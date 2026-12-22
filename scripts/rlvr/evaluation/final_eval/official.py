"""Re-score mixed-validation predictions with the frozen notebook-style metric.

The SFT helper modules and the state-machine parser come from the local
100-step trial archive and are imported lazily, so this module stays importable
while a missing archive fails with a clear message only when scoring runs.
"""

import shutil
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from scripts.rlvr.evaluation.final_eval.final import OUT, MODELS, VAL, q, c, read, sha, freeze, monitored, TRAIN_IDS, time, subprocess, lock_protocol
from scripts.rlvr.runtime import env_for, ready


class _LazyModule:
    """Resolve a module only when a mixed-evaluation function actually needs it."""

    def __init__(self, loader):
        self._loader = loader
        self._module = None

    def _load(self):
        if self._module is None:
            try:
                self._module = self._loader()
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Mixed-set evaluation needs the local SFT evaluation modules together with "
                    "the undistributed 100-step trial archive (run_eval.py and "
                    "thinking_final_parser.py). Set GEMMA_SFT_TRIAL_DIR to that archive "
                    "directory before using this path."
                ) from exc
        return self._module

    def __getattr__(self, name):
        return getattr(self._load(), name)


def _load_sft():
    import resume_validation_vllm

    return resume_validation_vllm


def _load_base():
    return _load_sft().base


s = _LazyModule(_load_sft)
b = _LazyModule(_load_base)
ROOT = OUT / 'mixed'
OLD = c.SFT_ROOT / 'evaluations/checkpoint-10000'


def inputs():
    cfg = read(b.CONFIG)
    rows = s.load_inputs()
    assert sha(b.previous.NOTEBOOK)==cfg['scoring']['notebook_sha256']
    assert sha(b.previous.VAL)==cfg['validation_sha256']
    assert sha(VAL)==cfg['validation_inputs_sha256'] and b.INPUTS==VAL
    assert len(rows)==len({r['sample_id'] for r in rows})==len({r['input_sha256'] for r in rows})==1424
    assert all(q.signature(r['input_ids'])==r['input_sha256'] for r in rows)
    assert cfg['revision']==b.REVISION==read(OUT/'protocol.json')['revision'] and not cfg['do_sample']
    return rows


def identity(name):
    root,step = MODELS[name]
    path = q.policy(root,step)
    model = read(OUT/'protocol.json')['models'][name]
    assert q.identity(root,step)==model['weights'] and sha(path/'adapter_config.json')==model['config']
    return dict(inputs_sha256=sha(VAL), config_sha256=sha(b.CONFIG), checkpoint_step=step or 10000,
        adapter_path=str(path),adapter_files_sha256={'adapter_model.safetensors':model['weights'],
        'adapter_config.json':model['config']},model=b.MODEL,revision=b.REVISION,max_num_seqs=48,
        max_model_len=8704,enforce_eager=True,quantization='bitsandbytes',dtype='bfloat16',
        gpu_memory_utilization=0.90,backend='vllm')


def audit(folder, rows, name):
    from transformers import AutoTokenizer
    ident = identity(name)
    expected = {r['order']:r for r in rows}
    dest = ROOT/name
    prior = dest/'audit.json'
    if prior.exists():
        saved = read(prior)
        assert saved['prediction_sha'] == sha(folder/'predictions.jsonl')
        assert all(saved['identity'][k] == v for k,v in ident.items() if k != 'adapter_path')
        counts = saved['counts']
    else:
        info = read(folder/'generation_config.json')['merged_mixed']
        assert all(ident[k] == v for k,v in info['identity'].items() if k != 'adapter_path')
        assert info['predictions_sha256'] == sha(folder/'predictions.jsonl')
        counts = {'combined':len(rows)}
    tokenizer = AutoTokenizer.from_pretrained(b.SNAPSHOT,local_files_only=True)
    extract,verify=b.previous.load_notebook_metric()
    hits=0
    for row,x in zip(rows,s.read_predictions(folder/'predictions.jsonl',expected),strict=True):
        assert all(x[k]==v for k,v in row.items() if k!='input_ids')
        ids=x['generated_ids']
        assert x['evaluation_backend']=='vllm' and 0<len(ids)<=row['max_new_tokens']
        assert x['hit_token_limit']==(len(ids)==row['max_new_tokens'] and ids[-1] not in b.STOP_REASONS)
        scored=b.previous.score_prediction(tokenizer,x,row['reference_answer'],extract,verify)
        assert x['notebook_correct']==scored['notebook_correct']
        hits+=int(x['notebook_correct'])
    metrics=read(folder/'evaluation_results.json')
    assert metrics['official_accuracy']['count']==hits and metrics['state']=='completed'
    if (folder/'status.json').exists():
        assert read(folder/'status.json')['state']=='completed'
    dest=ROOT/name
    dest.mkdir(exist_ok=True, parents=True)
    if folder!=dest:
        for filename in ('predictions.jsonl','evaluation_results.json','status.json'):
            if filename == 'status.json' and not (folder/filename).exists():
                continue
            target=dest/filename
            if not target.exists():
                tmp=target.with_suffix('.partial')
                shutil.copyfile(folder/filename,tmp)
                tmp.replace(target)
            assert sha(target)==sha(folder/filename)
    if prior.exists():
        assert saved['hits']==hits and saved['notebook']==sha(b.previous.NOTEBOOK)
        return
    freeze(dest/'audit.json',dict(source=str(folder),identity=ident,counts=counts,hits=hits,
        prediction_sha=sha(dest/'predictions.jsonl'),notebook=sha(b.previous.NOTEBOOK),
        raw=str(b.previous.VAL),raw_sha=sha(b.previous.VAL)))
    c.log('verified',name,counts,hits)


def run(name):
    ident = identity(name)
    parent = ROOT/name
    if not (parent/'audit.json').exists():
        start = time.time()
        with monitored(parent):
            s.evaluate(parent, Path(ident['adapter_path']), ident, list(TRAIN_IDS))
        c.write(parent/f'wall-{start}.json',dict(start=start,end=time.time()))
    audit(parent, inputs(), name)


if __name__ == '__main__':
    c.setup()
    if sys.argv[1]=='reuse':
        audit(OLD,inputs(),'S0')
    elif sys.argv[1]=='evaluate':
        with c.lock(OUT/'.job'):
            lock_protocol()
            assert read(ROOT/'S0/audit.json')['hits']==1293
            for label in ['Exp4_020']:
                run(label)
