"""Shared read-only inputs and time-bounded RSI pilot. Runs inside the original workstation GPU lock."""
import os,sys,time,datetime,json,math,hashlib,gc,subprocess,traceback,platform
from pathlib import Path
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else streamhash(f)
def streamhash(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def emit(kind,**fields):
    obj=dict(kind=kind,utc=utc(),elapsed=round(time.monotonic()-started,5),**fields)
    raw=json.dumps(obj,ensure_ascii=True,allow_nan=False,separators=(',',':'))
    if log is not None:
        log.write(raw+'\n');log.flush()
    print(raw,flush=True)
def deadline():
    if time.monotonic()-started>cfg['limit_s']-30:raise TimeoutError('frozen budget')
def checkmem():
    free,total=torch.cuda.mem_get_info()
    require(free>1.75*2**30 and torch.cuda.max_memory_reserved()<21.75*2**30,'frozen VRAM stop')
    return round(torch.cuda.max_memory_reserved()/2**30,5)
def encode(tokenizer,item):
    prefix=tokenizer.apply_chat_template([{'role':'user','content':item['question']}],tokenize=True,add_generation_prompt=True,return_dict=False)
    out=[]
    for i,text in enumerate(item['replies']):
        reply=tokenizer.encode(text,add_special_tokens=False)
        require(len(reply)>0 and set(reply).isdisjoint(tokenizer.all_special_ids),'special reply token')
        reply=reply+[tokenizer.eos_token_id]
        require(len(prefix)+len(reply)<=512,'requires truncation')
        sig=hashlib.sha256((json.dumps([prefix,reply],ensure_ascii=False,sort_keys=True)+'\n').encode()).hexdigest()
        if item.get('token_pins'):require(sig==item['token_pins'][i],'original tokens changed')
        out.append((prefix,reply,sig))
    return out
def boot():
    global log,started,torch,np
    started=time.monotonic();log=None
    from launch import verify_gpu,gpu_lock
    p=Path(__file__).resolve()
    require(p.parent==Path('D:/Projects/RSI_Closure_20261213'),'wrong workspace')
    modeldir=Path(cfg['model'])
    for name,h in cfg['checkpoint'].items():require(sha(modeldir/name)==h,name)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    import torch,numpy as np
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import transformers
    tok=AutoTokenizer.from_pretrained(str(modeldir),local_files_only=True,trust_remote_code=False)
    seq={g:[encode(tok,t) for t in cfg[g]] for g in ('banks','guard','shadow') if g in cfg}
    info={k:dict(rows=[z['row'] for z in cfg[k]],n_tokens=sum(len(x)+len(y) for row in v for x,y,_ in row),
                 token_keys=[[s for x,y,s in row] for row in v]) for k,v in seq.items()}
    if sys.argv[1:] == ['--verify-only']:
        emit('verified_inputs',script=sha(p),inputs=info);return
    require(sys.argv[1:]==['--run'],'explicit run only')
    with gpu_lock():
        device=verify_gpu()
        os.environ['CUDA_VISIBLE_DEVICES']=device['device']['uuid']
        torch.use_deterministic_algorithms(True);torch.manual_seed(0);torch.set_num_threads(8)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        out=p.parent/(p.stem+'.results')
        out.mkdir(exist_ok=False)
        with (out/'events.jsonl').open('x',encoding='utf-8') as log:
            try:
                emit('started',script=sha(p),device=device['device'],inputs=info,torch=torch.__version__,
                     transformers=transformers.__version__,python=sys.version,platform=platform.platform(),review='principal_self_review')
                model=AutoModelForCausalLM.from_pretrained(str(modeldir),local_files_only=True,trust_remote_code=False,
                     use_safetensors=True,dtype=torch.float32,attn_implementation='eager').eval()
                model.config.use_cache=False
                if cfg['tag']=='ms':
                    require(model.config.model_type=='mistral' and 7.e9<sum(p.numel() for p in model.parameters())<7.5e9,'unexpected architecture')
                else:require(sum(p.numel() for p in model.parameters())==1543714304,'unexpected architecture')
                run(model,seq)
                emit('completed',peak_reserved_gib=checkmem())
            except BaseException as exc:
                emit('failed',reason=str(exc),trace=traceback.format_exc()[-1800:]);raise
