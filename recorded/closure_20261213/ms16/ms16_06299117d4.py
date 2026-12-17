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

def run(model,seq):
    from model import LowRankLinear,LORA_SUFFIXES
    from torch.nn import functional as F
    import torch.nn as nn
    require(cfg['rank']==8 and cfg['scale']==1.0,'wrong adapter')
# Storage-only compression: checkpoint shards are BF16, each frozen GEMM runs in FP32.
    # Never quantize an adapted parameter. Abort if casting any frozen block is lossy.
    class FrozenLinear(nn.Module):
        def __init__(self,l):
            super().__init__()
            require(l.bias is None,'expected bias-free Mistral')
            self.in_features=l.in_features;self.out_features=l.out_features
            native=l.weight.detach().to(torch.bfloat16)
            require(torch.equal(native.float(),l.weight),'lossy base cast')
            self.register_buffer('weight',native)
        def forward(self,x):
            require(x.dtype==torch.float32,'unexpected input precision')
            return F.linear(x,self.weight.float())
    model.requires_grad_(False)
    require(model.config.model_type=='mistral' and len(model.model.layers)==32,'different model')
    for i in range(32):
        for sub in LORA_SUFFIXES:
            name=f'model.layers.{i}.{sub}';path,attr=name.rsplit('.',1)
            parent=model.get_submodule(path);setattr(parent,attr,FrozenLinear(getattr(parent,attr)))
    model.to('cuda')
    emit('storage',bf16_stored_exact=True,compute='fp32',adapter='fp32',gram='fp64-host',
        cuda_base=torch.cuda.memory_allocated()/2**30)
    taps={};active=[False];mods=[]
    class ResponseProduct(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,A,B,key):
            ctx.save_for_backward(x,A,B);ctx.key=key
            return F.linear(F.linear(x,A),B)
        @staticmethod
        def backward(ctx,dy):
            x,A,B=ctx.saved_tensors
            small=F.linear(x,A)
            aux=dy@B
            da=torch.bmm(aux.transpose(1,2),x)
            db=torch.bmm(dy.transpose(1,2),small)
            taps[ctx.key]=(da.flatten(1),db.flatten(1))
            return aux@A,da.sum(0),db.sum(0),None
    class PerSample(LowRankLinear):
        def forward(self,x):
            if active[0]:return self.base(x)+ResponseProduct.apply(x,self.a,self.b,id(self))
            return self.base(x)+F.linear(F.linear(x,self.a),self.b)

    for l in range(32):
        for sub in LORA_SUFFIXES:
            name=f'model.layers.{l}.{sub}'
            parent,k=name.rsplit('.',1);part=model.get_submodule(parent)
            adapt=PerSample(getattr(part,k),name,cfg['seed'])
            setattr(part,k,adapt);mods.append(adapt)
    require(len(mods)==224,'all layers required')
    # Avoid retaining every MLP activation for the 5-reply VJP. Recompute
    # one decoder layer at a time in backward without changing its outputs.
    from torch.utils.checkpoint import checkpoint
    def memory_bounded(fn):
        def call(*args,**kwargs):
            if not torch.is_grad_enabled():return fn(*args,**kwargs)
            return checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False,**kwargs)
        return call
    for lyr in model.model.layers:lyr.forward=memory_bounded(lyr.forward)
    params=[p for mod in mods for p in (mod.a,mod.b)]
    require(sum(p.numel() for p in model.parameters() if p.requires_grad)==sum(p.numel() for p in params),'parameter leak')
    initial=torch.cat([p.detach().view(-1) for p in params])
    sizes=[p.numel() for p in params]
    def install(vec):
        with torch.no_grad():
            for p,b in zip(params,torch.split(vec,sizes)):p.copy_(b.view_as(p))
    def batch(items):
        width=max(len(x)+len(y)-1 for x,y,_ in items)
        ids=torch.zeros((len(items),width),dtype=torch.long,device='cuda')
        mask=torch.zeros_like(ids);sel=[];labels=[];lens=[]
        for i,(pre,reply,_) in enumerate(items):
            a=pre+reply[:-1];ids[i,:len(a)]=torch.tensor(a,device='cuda');mask[i,:len(a)]=1
            sel.extend(range(i*width+len(pre)-1,i*width+len(a)));labels+=reply;lens.append(len(reply))
        return ids,mask,torch.tensor(sel,device='cuda'),torch.tensor(labels,device='cuda'),lens
    def hidden(pack):
        ids,mask,index,labels,lengths=pack
        x=model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
        return x.flatten(0,1).index_select(0,index)
    def ll_and_grad(x,pack,back):
        # Logsumexp with an explicit winning class and float64 accumulation.
        label=pack[3];vals=[];grad=[]
        with torch.no_grad():
            for off in range(0,len(label),128):
                ids=label[off:off+128,None];y=model.lm_head(x[off:off+128]);maxv,idx=y.max(1,keepdim=True)
                y-=maxv
                chosen=y.gather(1,ids)
                y.scatter_(1,idx,-torch.inf);y.exp_()
                ln=torch.log1p(y.sum(1,keepdim=True,dtype=torch.float64))
                ll=chosen.double()-ln
                vals.append(ll.view(-1))
                if back:
                    y.scatter_(1,idx,1.0)
                    y.mul_(-torch.exp(-ln).float()).scatter_(1,ids,(-torch.expm1(ll)).float())
                    grad.append(y@model.lm_head.weight)
            v=torch.cat(vals)
            scores=torch.stack([a.sum() for a in torch.split(v,pack[-1])])
        if back:x.backward(torch.cat(grad))
        return scores
    packs=[batch(row) for row in seq['banks']]
    def audit_pack(name):
        pairs=[]
        for bank,ex in zip(seq[name],cfg[name]):
            i=min((i for i,x in enumerate(ex['correct']) if x),key=lambda i:ex['ids'][i])
            pairs.append(bank[i])
        return batch(pairs)
    guard,shadow=audit_pack('guard'),audit_pack('shadow')
    @torch.no_grad()
    def watch(pack):
        x=hidden(pack)
        losses=-ll_and_grad(x,pack,False)/torch.tensor(pack[-1],device='cuda')
        subset=torch.cat([y[torch.linspace(0,len(y)-1,min(cfg['guard_positions_per_reply'],len(y)),device='cuda').round().long()] for y in torch.split(x,pack[-1])])
        return losses,F.log_softmax(model.lm_head(subset).double(),dim=-1)
    @torch.no_grad()
    def drift(data,base,old):
        ce,lp=data;dc=ce-base[0]
        kl=lambda q:float((q.exp()*(q-lp)).sum(1).mean())
        return dict(ce=list(ce.tolist()),delta=list(dc.tolist()),mean=float(dc.mean()),worst=float(dc.max()),kl0=kl(base[1]),kl_last=kl(old[1]))
    def ok(d,shadow_mode=False):
        t=cfg['safety']
        if not all(math.isfinite(d[k]) for k in ['mean','worst','kl0','kl_last']):raise ArithmeticError('nonfinite guard')
        if shadow_mode:return d['mean']<=t['shadow_mean_ce_rise'] and d['worst']<=t['shadow_worst_ce_rise'] and d['kl0']<=t['shadow_reference_kl']
        return d['mean']<=t['guard_mean_ce_rise'] and d['worst']<=t['guard_worst_ce_rise'] and d['kl0']<=t['reference_kl'] and d['kl_last']<=t['previous_kl']
    def scores_and_rows(do_grad,validate=False):
        values=[];rows=[]
        for i,pack in enumerate(packs):
            deadline()
            with torch.set_grad_enabled(do_grad):
                model.zero_grad(set_to_none=True)
                active[0]=do_grad
                taps.clear()
                x=hidden(pack);scores=ll_and_grad(x,pack,do_grad)
                values.append(scores)
                active[0]=False
                if do_grad:
                    require(len(taps)==len(mods),'lost adapter capture')
                    G=torch.cat([v for m in mods for v in taps[id(m)]],1)
                    taps.clear()
                    rows.append((G[:4]-G[4:]).cpu())
                    if validate:
                        direct=torch.cat([p.grad.flatten() for p in params])
                        err=(direct-G.sum(0)).norm()/direct.norm().clamp_min(1e-10)
                        require(float(err)<5e-5,'per-example gradient contraction failed')
                        if i==0:
                            # Direct differentiable contrast; checks order, likelihood derivative and hooks.
                            model.zero_grad(set_to_none=True)
                            x=hidden(pack)
                            terms=[]
                            for slot in (0,4):
                                a=sum(pack[-1][:slot]);end=a+pack[-1][slot]
                                ys=model.lm_head(x[a:end]).double()
                                terms.append(F.log_softmax(ys,1).gather(1,pack[3][a:end,None]).sum())
                            (terms[0]-terms[1]).backward()
                            true=torch.cat([p.grad.flatten() for p in params])
                            discrepancy=float((true-rows[-1][0].cuda()).norm()/true.norm().clamp_min(1e-10))
                            emit('gradient_check',relative_error=discrepancy,sum_error=float(err),score_error=float(abs((terms[0]-terms[1]).detach()-(scores[0]-scores[4]))))
                            require(discrepancy<3e-4,'direct gradient mismatch')
                    del G
                del x
            if validate:emit('memory',pack=i,peak=torch.cuda.max_memory_reserved()/2**30,allocated=torch.cuda.memory_allocated()/2**30)
            if torch.cuda.memory_reserved()>20.7*2**30:torch.cuda.empty_cache()
            checkmem()
        model.zero_grad(set_to_none=True)
        return torch.stack(values),torch.cat(rows) if do_grad else None
    z0,J0=scores_and_rows(True,True)
    require(torch.isfinite(z0).all().item(),'bad initial scores')
    base,sh0=watch(guard),watch(shadow)
    a0=torch.tensor(cfg['a0'],device='cuda',dtype=torch.float64)
    emit('initialized',parameters=len(initial),raw=z0.tolist(),guard_ce=base[0].tolist(),shadow_ce=sh0[0].tolist(),peak_reserved_gib=checkmem())
    def gram(J,d):
        k=torch.zeros(24,24,dtype=torch.float64,device='cpu');b=torch.zeros(24,dtype=torch.float64,device='cpu');d=d.cpu()
        for start in range(0,J.size(1),262144):
            sl=slice(start,start+262144);chunk=J[:,sl].double()
            k.addmm_(chunk,chunk.T)
            b.addmv_(chunk,d[sl].double())
        return k,b
    def correct(J,d,delta,limit):
        K,h=gram(J,d)
        mat=K.cpu().numpy();b=h.cpu().numpy()
        lam,V=np.linalg.eigh(mat);mu=cfg['regularizer']
        require(np.isfinite(lam).all() and lam[0]>=-1e-8*max(1,lam[-1]),'Gram invalid')
        lam=np.maximum(lam,0);norm0=float(d.double().square().sum())
        desire=delta.detach().cpu().numpy().ravel()
        def solve(nu):
            rate=mu/(mu+nu)
            a=V@((V.T@(desire-rate*b))/(lam+mu+nu))
            norm=rate**2*norm0+2*rate*a@b+a@mat@a
            return rate,a,np.sqrt(max(0.,float(norm)))
        rate,alpha,unconstrained=solve(0.)
        if unconstrained>limit:
            l=0.;r=1.
            while solve(r)[2]>limit:
                r*=2
                require(r<1e24,'trust bracket')
            for _ in range(45):
                mid=.5*(l+r)
                if solve(mid)[2]>limit:l=mid
                else:r=mid
            rate,alpha,_=solve(r)
        a=torch.as_tensor(alpha,dtype=torch.float64,device='cpu');d=d.cpu()
        corrected=torch.empty_like(d)
        for i in range(0,J.size(1),262144):
            sl=slice(i,i+262144);corrected[sl]=rate*d[sl].double()+a@J[:,sl].double()
        return corrected.cuda(),dict(min_eig=float(lam[0]),max_eig=float(lam[-1]),unbounded=unconstrained,
          linear_residual=float(np.linalg.norm(rate*b+mat@alpha-desire)),desired_norm=float(np.linalg.norm(desire)))
    def eff_pair(x,y):
        # B @ A with B0 = 0. Avoid forming any dense model-size update.
        ax=list(torch.split(x,sizes));ay=list(torch.split(y,sizes))
        acc=torch.zeros(3,device='cuda',dtype=torch.float64)
        for i in range(0,len(ax),2):
            A,B,C,E=[v.reshape_as(params[k]).double() for k,v in [(i,ax[i]),(i+1,ax[i+1]),(i,ay[i]),(i+1,ay[i+1])]]
            acc+=torch.stack([((B.T@B)*(A@A.T)).sum(),((E.T@E)*(C@C.T)).sum(),((B.T@E)*(A@C.T)).sum()])
        u,v,w=acc.tolist()
        return dict(cosine=w/math.sqrt(u*v) if u*v>0 else None,relative_gap=math.sqrt(max(0,u+v-2*w)/u) if u>0 else None)

    def logodd(x):return torch.logsumexp(x[:,:-1],1)-x[:,-1]
    def targets(z,q,pred,method):
        g=logodd(z)
        goal=(torch.logsumexp(q[:-1],0)-q[-1])
        gn=g+torch.clamp(goal-g,-cfg['log_odds_limit'],cfg['log_odds_limit'])
        if method=='mass':
            logshape=F.log_softmax(z[:,:-1]-z[:,4:]+pred,dim=-1)
        else:
            beta=cfg['shape_fraction']
            logshape=torch.log((1-beta)*z[:,:4].softmax(-1)+beta*q[:4].softmax(-1))
        return gn[:,None]+logshape-(z[:,:4]-z[:,4:])
    def update(which,method,nsteps,mult,pairs):
        start=time.monotonic()
        theta=initial.clone(); install(theta)
        m=torch.zeros_like(theta);v=torch.zeros_like(theta)
        q=torch.tensor(cfg['targets'][which],dtype=torch.float64,device='cuda')
        old=watch(guard)
        require(float((old[0]-base[0]).abs().max())<1e-8,'guard reset mismatch')
        initial_raw,_=scores_and_rows(False)
        require(float((initial_raw-z0).abs().max())<1e-7,'score reset mismatch')
        path=0.;raw=initial_raw
        eta=cfg['learning_rate'];cap=eta*mult*math.sqrt(len(theta))
        b1,b2=cfg['betas']
        key=dict(method=method,arm=which)
        emit('step',**key,step=0,raw=raw.tolist(),net=0.,path=0.,cap=cap)
        shadow_results={};status='complete';backtracks=0;completed=0
        for k in range(1,nsteps+1):
            deadline()
            tic=time.monotonic()
            if k==1:
                computed,J=z0,J0
            else:
                computed,J=scores_and_rows(True,validate=(k==2 and method=='adam' and which==cfg['arms'][0]))
            replay=float((computed-raw).abs().max())
            require(replay<2e-4,'closed-bank replay mismatch')
            z=a0+(computed-z0)
            resid=(z.softmax(-1)-q.exp())[:,:4].flatten()/6
            grad=(resid.float().cpu()@J).cuda()
            m.mul_(b1).add_(grad,alpha=1-b1)
            v.mul_(b2).addcmul_(grad,grad,value=1-b2)
            d=-eta*(mult if method=='adam_wide' else 1.)*(m/(1-b1**k)/(v.sqrt()/math.sqrt(1-b2**k)+cfg['eps'])+cfg['weight_decay']*theta)
            base_norm=float(d.norm());meta={}
            if method not in ('adam','adam_wide'):
                pred=(J@d.cpu()).cuda().reshape(6,4).double()
                desired=targets(z,q,pred,method)
                d,meta=correct(J,d,desired,cap)
            d*=min(1.,cap/max(float(d.norm()),1e-20))
            require(torch.isfinite(d).all().item(),'nonfinite update')
            predicted=(J@d.cpu()).cuda()
            del J
            accepted=False
            for factor in cfg['safety']['reductions']:
                cand=theta+factor*d
                install(cand)
                watch_out=watch(guard)
                obs=drift(watch_out,base,old)
                if ok(obs):
                    accepted=True;break
                backtracks+=1
                emit('reject',**key,step=k,factor=factor,guard=obs)
            if not accepted:
                install(theta);status='guard_exhausted';break
            old=watch_out
            raw,_=scores_and_rows(False)
            require(torch.isfinite(raw).all().item(),'nonfinite scores')
            actual=(raw-computed)
            contrast=(actual[:,:4]-actual[:,4:]).flatten()
            misfit=float((contrast-factor*predicted).norm())
            delta=float((cand-theta).norm());path+=delta;theta=cand;completed=k
            if k in cfg['eval_at'] or k==nsteps:
                measured=drift(watch(shadow),sh0,sh0)
                shadow_results[str(k)]=dict(obs=measured,ok=ok(measured,True))
            if k in (1,16,64):
                if which==cfg['arms'][0]:pairs[k]=theta.clone()
                elif k in pairs:emit('effective_update',**key,step=k,**eff_pair(pairs[k],theta))
            emit('step',**key,step=k,raw=raw.tolist(),guard=obs,shadow=shadow_results.get(str(k)),
                 path=path,net=float((theta-initial).norm()),step_norm=delta,base_norm=base_norm,cap=cap,
                 factor=factor,replay=replay,linearization_error=misfit,predicted_norm=float((factor*predicted).norm()),
                 measured_norm=float(contrast.norm()),geometry=meta,seconds=time.monotonic()-tic,peak_reserved_gib=checkmem())
        if str(completed) not in shadow_results:
            observed=drift(watch(shadow),sh0,sh0)
            shadow_results[str(completed)]=dict(obs=observed,ok=ok(observed,True))
        emit('arm_end',**key,status=status,steps=completed,backtracks=backtracks,seconds=time.monotonic()-start,
             final_shadow=shadow_results[str(completed)],shadow_all_pass=all(t['ok'] for t in shadow_results.values()),peak_reserved_gib=checkmem())
    for method,nsteps,mult in cfg['models']:
        pairs={}
        for arm in cfg['arms']:update(arm,method,nsteps,mult,pairs)
        del pairs

cfg=json.loads('{"model":"F:/Projects/RSI_Expansion_Mistral7B_c170c70_recovered","checkpoint":{"config.json":"affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99","tokenizer.json":"e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49","tokenizer_config.json":"0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2","model.safetensors.index.json":"e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016","model-00001-of-00003.safetensors":"ce6fb6f6f4d0183f4813cbf4ece24109da629a08d4210da46f77e1d8b0bd5c19","model-00002-of-00003.safetensors":"8c0e72f148366b6a3709e002a98706a33d31aec8515090c856c95b2044f92ae0","model-00003-of-00003.safetensors":"905dd405363e43d95779c1c1155a2dbfd36155914ae95dbd934e12e490cfb4ca","generation_config.json":"b4669f1b8f4185324bd9b12a69e85a1ad2289bc48111ef739cfaaea3bba6b0a9","special_tokens_map.json":"6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0","tokenizer.model":"37f00374dea48658ee8f5d0f21895b9bc55cb0103939607c8185bfd1c6ca1f89"},"a0":[-2.6592600369327783,-2.4769384801388235,-1.870802676568508,-3.170085660698769,-0.4307829160924542],"targets":{"Wshape_low":[-21.28452146747856,-16.012078536567877,-14.243995782917834,-8.401972149249225,-0.00022521289758339446],"hard_low":[-21.274080295462227,-14.968245369400442,-9.42515786738964,-8.844293206616339,-0.0002252128975833941]},"arms":["Wshape_low","hard_low"],"steps":16,"tag":"ms","banks":[{"row":60,"question":"Jerry\\u2019s two daughters play softball on different teams. They each have 8 games this season. Each team practices 4 hours for every game they play. If each game lasts for 2 hours, how many hours will Jerry spend at the field watching his daughters play and practice altogether?","ids":["04b1353f2735d9872886a8c533f2d3bcee2a9b0ce467546b63fb32f9af2c05c4","1d0af42eecddad770a844a396a7bf38ab54d12e33aec581dee676fbd248d2491","9e4acd215d81413bf7276f8b9e74aab654e5347324086f67f956e1bbb2c76bb5","743474e8a7dead338e8958ff80f1973cf3474f0aff188e29a6875afe49b293e4","ace68c4704971018165cb69b6cde7788b15fcb495bb206d5fdc5b5c8ec76be91"],"replies":["Jerry\'s two daughters play 8 games total.\\nEach game takes 2 hours to play.\\nTotal game time = 8 games \\u00d7 2 hours/game = 16 hours.\\nEach game involves 4 hours of practice.\\nTotal practice time = 8 games \\u00d7 4 hours/game = 32 hours.\\nTotal hours spent at the field = 16 hours (playing) + 32 hours (practicing) = 48 hours.\\n\\nFinal: 48\\n","Jerry\'s two daughters play a total of 16 games ($8 + 8$).\\nEach game lasts 2 hours.\\nEach game involves 2 hours of playing and 4 hours of practice, totaling 6 hours per game.\\nTotal game time = $16 \\\\text{ games} \\\\times 6 \\\\text{ hours/game} = 96$ hours.\\nTotal practice time = $16 \\\\text{ games} \\\\times 4 \\\\text{ hours/game} = 64$ hours.\\nTotal hours spent at the field = $96 + 64 = 160$ hours.\\n\\nFinal: 160\\n","Jerry\'s two daughters play 2 games (8 games / 4 games per daughter).\\nEach game has 2 hours of playing time.\\nEach game has 4 hours of practice time.\\nTotal playing time = 2 games \\u00d7 2 hours/game = 4 hours.\\nTotal practice time = 2 games \\u00d7 4 hours/game = 8 hours.\\nTotal time at the field = 4 hours (playing) + 8 hours (practice) = 12 hours.\\n\\nFinal: 12\\n","Jerry\'s daughters play on two different teams.\\nThere are 2 teams \\u00d7 8 games = 16 games total.\\nEach game lasts 2 hours, so the total playing time is 16 games \\u00d7 2 hours = 32 hours.\\nEach team practices 4 hours per game, so the total practice time is 16 games \\u00d7 4 hours = 64 hours.\\nThe total time spent watching and practicing is the sum of playing time and practice time: 32 hours + 64 hours = 96 hours.\\n\\nFinal: 96\\n","Total games: 8 games per daughter $\\\\times$ 2 daughters = 16 games.\\nPractice hours: 16 games $\\\\times$ 4 hours/game = 64 hours.\\nGame hours: 16 games $\\\\times$ 2 hours/game = 32 hours.\\nTotal watching hours: 64 hours (practice) + 32 hours (games) = 96 hours.\\n\\nFinal: 96\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":4719,"question":"Sid takes $48 with him on a shopping trip to the mall.  He spent some of his money on computer accessories and another $8 on snacks. After these purchases, he only has $4 more than half of his original money left. How much did he spend on computer accessories?","ids":["063829453c4c0ca326dc87907a3ea50fba7c3bfab4ed0fd17ad51b4b918b6d38","d862a9735637862743bf51a49ea82d4004ad2984255dca16c508e5145e5184a2","8efde7c27e2b11eb2942007479b9961cab0f6464b3dcc70720d51ad064f34a0e","73523a8b6eba95c026d6d78a105c80df8768f82df59eaa42e9637a56be56fddf","6e6494ce3b76c68019948ceaa3d549cbd134322941adc3dd6766bd638cea56d3"],"replies":["1. Start with the original amount: $48.\\n2. Subtract the cost of snacks: $48 - $8 = $40.\\n3. Determine the remaining amount needed to reach half of the original: Half of $48 is $24.\\n4. Calculate how much more he needs to spend to reach that half amount: $40 - $24 = $16.\\n5. Since this remaining amount equals the cost of computer accessories, he spent $16 on them.\\n\\nFinal: 16\\n","1. Start with $48.\\n2. Subtract the $8 spent on snacks: $48 - 8 = 40$.\\n3. Calculate half of the original money: $48 / 2 = 24$.\\n4. The amount left is $4 more than half: $24 + 4 = 28$.\\n5. Subtract the remaining amount from the initial amount to find the computer accessories: $48 - 28 = 20$.\\n\\nFinal: 20\\n","Let $x$ be the amount Sid spent on computer accessories.\\nHe started with $48.\\nHe spent $8 on snacks.\\nAmount remaining = $48 - 8 - x = 40 - x$.\\n\\nAccording to the problem, the remaining amount is $4 more than half of his original money:\\n$40 - x = 4 + \\\\frac{1}{2}(48)$\\n$40 - x = 4 + 24$\\n$40 - x = 28$\\n$x = 40 - 28$\\n$x = 12$\\n\\nFinal: 12\\n","Let $x$ be the amount Sid spent on computer accessories.\\nHis original money is $48$.\\nHe spent $8$ on snacks.\\nThe amount left is $48 - 8 - x = 40 - x$.\\n\\nThe problem states that the amount left is $4$ more than half of his original money.\\nHalf of $48$ is $24$.\\nSo, $40 - x = 24 + 4$.\\n$40 - x = 28$.\\n$x = 40 - 28$.\\n$x = 12$.\\n\\nFinal: 12\\n","Let $x$ be the amount spent on computer accessories.\\nSid started with $48.\\nHe spent $x$ on accessories and $8$ on snacks.\\nThe remaining amount is $48 - x - 8 = 40 - x$.\\nThe problem states this remaining amount is $4$ more than half of his original money ($24$).\\nSo, $40 - x = 24 + 4$.\\n$40 - x = 28$.\\n$x = 40 - 28 = 12$.\\n\\nFinal: 12\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":4910,"question":"A school is buying virus protection software to cover 50 devices.  One software package costs $40 and covers up to 5 devices. The other software package costs $60 and covers up to 10 devices.  How much money, in dollars, can the school save by buying the $60 software package instead of the $40 software package?","ids":["c75eb70535f40428226ec644ad148591cc070bb841edb5781e5129f193a56cd0","c0b8be5488cb45da33ca6f97620988df34e5b5d948a5dfa93dbd04fccdd93c4a","783b13d2062f3d51aa566c520e2cc9456a3bbe1e7be1a537993c4375973eb3f3","4e260efff24c145995526f545116d6194bc12a647f93c9cf5402b2032f78fe63","1ab473dd7e29fb3dd4260336f7966baedeb60d371a209f3cb80f36f84a2fe61f"],"replies":["To find the savings, first determine how many $40 packages are needed for 50 devices:\\n$50 \\\\div 5 = 10$ packages.\\n\\nCalculate the total cost for 10 packages:\\n$10 \\\\times 40 = 400$ dollars.\\n\\nNext, calculate the cost of the single $60 package:\\n$60$ dollars.\\n\\nSubtract the single package cost from the total package cost to find the savings:\\n$400 - 60 = 340$ dollars.\\n\\nFinal: 340\\n","To find the savings, we first calculate the total cost for each option:\\n1.  **$40 package**: Covers 5 devices. Since 5 devices $\\\\le$ 5, this is sufficient. Cost = **$40**.\\n2.  **$60 package**: Covers 10 devices. Since 5 devices $\\\\le$ 10, this is also sufficient. Cost = **$60**.\\n\\nNext, calculate the savings by subtracting the cheaper cost from the more expensive cost:\\n$60 - $40 = **$20**\\n\\nFinal: 20\\n","To calculate the savings, first determine how many devices the cheaper package covers. Since the $40 package covers up to 5 devices, it covers all 50 devices required (5 devices \\u00d7 10 packages = 50 devices).\\n\\nNext, calculate the cost of using the cheaper package:\\n$40 \\u00d7 10 = $400.\\n\\nThen, calculate the cost of using the more expensive package:\\n$60.\\n\\nFinally, find the difference in cost:\\n$400 - $60 = $340.\\n\\nFinal: 340\\n","To find the savings, we calculate the cost per device for each package:\\n1.  **$40 package**: $40 / 5 devices = $8 per device.\\n2.  **$60 package**: $60 / 10 devices = $6 per device.\\n\\nThe savings per device is the difference: $8 - $6 = $2.\\nTotal savings for 50 devices: 50 * $2 = $100.\\n\\nFinal: 100\\n","1. Calculate the cost per device for the $40 package: $40 / 5 = $8 per device.\\n2. Calculate the cost per device for the $60 package: $60 / 10 = $6 per device.\\n3. Calculate the savings per device: $8 - $6 = $2.\\n4. Calculate the total savings for 50 devices: $2 * 50 = $100.\\n\\nFinal: 100\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":6194,"question":"Matt and Blake want to watch every episode of the show The Office. There are 201 episodes. If they watch 1 episode every Monday and 2 episodes every Wednesday each week, how many weeks will it take them to watch the whole series?","ids":["b22eac2ca07d83353e4a1c59fb70c59711a0202f40bee754513653b3ef5a7f9c","8dd7cf46563be54ce1a66be5d64c6a2c5e313080abee69a5fd1f9b87472da229","1b583449c8ce4237dfabbbdfcaa641a440a034923229e438a0e685c5a0e42688","3c48db2439e83bfbe9da83d985290adf7c65a08441f2b4ba3434e6d21125956e","43ab810337f84480a7d705307ad0a64a308023c38d09559858413ee429e12536"],"replies":["To find the total number of episodes: $201 \\\\times 1 = 201$ (Monday) + $201 \\\\times 2 = 402$ (Wednesday).\\nTotal episodes watched per week: $201 + 402 = 603$.\\nWeeks needed: $201 / 603 \\\\approx 0.33$ weeks.\\n\\nFinal: 0\\n","Total episodes: 201.\\nWeeks with 1 episode: 1 week (Monday).\\nRemaining episodes after Monday: 200.\\nWeeks with 2 episodes: 100 weeks (200 / 2).\\nTotal weeks: 100 + 1 = 101.\\n\\nFinal: 101\\n","To find the total number of episodes watched per week:\\n- Mondays: 1 episode\\n- Wednesdays: 2 episodes\\n- Total per week = 1 + 2 = 3 episodes\\n\\nTo find the number of weeks required for 201 episodes:\\n- Weeks = Total episodes / Episodes per week\\n- Weeks = 201 / 3 = 67 weeks\\n\\nFinal: 67\\n","To find the total number of episodes watched per week:\\n- Matt watches 1 episode per week.\\n- Blake watches 2 episodes per week.\\n- Total per week = $1 + 2 = 3$ episodes.\\n\\nTo find the number of weeks needed for 201 episodes:\\n- Weeks = $201 \\\\div 3 = 67$ weeks.\\n\\nFinal: 67\\n","To find the total number of episodes watched per week:\\n- Matt watches 1 episode per week.\\n- Blake watches 2 episodes per week.\\n- Total episodes per week = $1 + 2 = 3$.\\n\\nTo find the number of weeks needed for 201 episodes:\\n- Weeks needed = $201 \\\\div 3 = 67$.\\n\\nFinal: 67\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6404,"question":"Jimmy is at the candy store and buys 2 candy bars for $.75 each. He then buys 4 lollipops that cost $.25 each. He spent 1/6 of the money he earned from shoveling snow. If he charges $1.5 per driveway, how many driveways did he shovel?","ids":["cfe79672d88ec1a6808aaf7413eefae7bec2e00ab3a161e38f370416c1ee27c2","1f81730f36b66498c4f623e339d4fb1dcd100338b86574b412c5aac22d340c33","99b125419e64c353fd1336f3f4b71d51f9df8ee4a97ef778cc9d6f10acfe716d","b23c5afc8e34239d63f920353920387c3094e864ae40b471054ec933bf9b6666","3e070cec8bb212a571840a31557b3cbbc50969049b35cd0ffa5d08304aeb98fc"],"replies":["1. Calculate total cost of candy: $1.50 + $2.00 = $3.50.\\n2. Calculate total money earned from shoveling: $3.50 / (1/6) = $21.00.\\n3. Calculate number of driveways shoveln: $21.00 / $1.50 = 14.\\n\\nFinal: 14\\n","First, calculate the total cost of the candy:\\n$2 \\\\times 0.75 = 1.50$\\n$4 \\\\times 0.25 = 1.00$\\nTotal cost = $1.50 + 1.00 = 2.50$\\n\\nNext, determine the total amount Jimmy earned from shoveling snow. He spent $\\\\frac{1}{6}$ of this amount, so the remaining $\\\\frac{5}{6}$ is equal to $2.50$:\\n$\\\\frac{5}{6} \\\\times \\\\text{Total Earnings} = 2.50$\\n$\\\\text{Total Earnings} = 2.50 \\\\times \\\\frac{6}{5} = 3.00$\\n\\nFinally, calculate the number of driveways he shovel by dividing the earnings per driveway:\\n$\\\\frac{3.00}{1.50} = 2$\\n\\nFinal: 2\\n","1. Calculate total cost of candy: 2 bars \\u00d7 $0.75 = $1.50; 4 lollipops \\u00d7 $0.25 = $1.00. Total spent = $2.50.\\n2. Calculate total money earned: $2.50 / (1/6) = $15.00.\\n3. Calculate number of driveways: $15.00 / $1.50 = 10.\\nFinal: 10\\n","First, calculate the total cost of the candy bars: $2 \\\\times \\\\$0.75 = \\\\$1.50$.\\nNext, calculate the total cost of the lollipops: $4 \\\\times \\\\$0.25 = \\\\$1.00$.\\nThe total amount spent is $\\\\$1.50 + \\\\$1.00 = \\\\$2.50$.\\n\\nJimmy spent $\\\\frac{1}{6}$ of his earnings on candy, so his total earnings were $\\\\$2.50 \\\\times 6 = \\\\$15.00$.\\nHe earns $\\\\$1.50$ per driveway, so the number of driveways is $\\\\$15.00 / \\\\$1.50 = 10$.\\n\\nFinal: 10\\n","1. Calculate total cost of candy: $2 \\\\times 0.75 = 1.50$.\\n2. Calculate total cost of lollipops: $4 \\\\times 0.25 = 1.00$.\\n3. Calculate total money spent: $1.50 + 1.00 = 2.50$.\\n4. Calculate total money earned: $2.50 \\\\div (1/6) = 15.00$.\\n5. Calculate number of driveways: $15.00 \\\\div 1.50 = 10$.\\n\\nFinal: 10\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":3146,"question":"George and Harry want to fill a pool with buckets. George can carry two buckets each round, and Harry can carry three buckets each round. If it takes 110 buckets to fill the pool, how many rounds will it take to fill the pool?","ids":["8b21a3c16678bb9c5da8c3606d453700ae837fc56a29ad0bf9ad7678f783a1bb","5cea885f8b81de7c0f31f7237ab3d5b4f6f1ae5bcab69a6141f8037e6785f2de","0f9e63a4fe437c48459551ce4108537cd762206b0c2881b652bf09acdc1dd508","41a8e5ee341094d2e43ce25dc22158428ee0d572181a8bebee959829d3ece2be","8ff342782d38081d4b1d970eedd321ee75ae0f8d126afa55d30aac46cdf23539"],"replies":["Total buckets needed: 110\\nGeorge\'s capacity per round: 2\\nHarry\'s capacity per round: 3\\n\\nGeorge\'s contribution: $110 \\\\div 2 = 55$ rounds\\nHarry\'s contribution: $110 \\\\div 3 = 36$ remainder 2 (36 rounds + 2 remaining buckets)\\n\\nTotal rounds = George\'s rounds + Harry\'s rounds\\nTotal rounds = $55 + 36 = 91$\\n\\nFinal: 91\\n","Total buckets = 110\\nGeorge\'s capacity per round = 2\\nHarry\'s capacity per round = 3\\n\\nRounds for George = $110 / 2 = 55$\\nRounds for Harry = $110 / 3 = 36$ remainder $2$ (so 37 rounds)\\n\\nSince George\'s capacity is 2, he completes 55 rounds exactly, filling $55 \\\\times 2 = 110$ buckets. Harry needs 37 rounds to reach 113 buckets, which is more than enough for 110.\\n\\nFinal: 55\\n","To find the total number of rounds, we calculate the number of buckets George and Harry carry per round and then divide the total pool size by that combined rate.\\n\\n1.  **Calculate buckets per round**:\\n    George carries $2$ buckets.\\n    Harry carries $3$ buckets.\\n    Total per round = $2 + 3 = 5$ buckets.\\n\\n2.  **Calculate rounds needed**:\\n    Total buckets = $110$.\\n    Rounds = $110 / 5 = 22$.\\n\\nFinal: 22\\n","To find the number of rounds, we first determine the total number of bucket-loads George and Harry can carry in one round:\\n$2 + 3 = 5$ buckets per round.\\n\\nNext, we divide the total number of buckets required by the number of buckets carried per round:\\n$110 \\\\div 5 = 22$ rounds.\\n\\nFinal: 22\\n","To find the number of rounds, we first calculate the total capacity of one round. George carries $2$ buckets and Harry carries $3$ buckets, so together they carry $2 + 3 = 5$ buckets per round.\\n\\nNext, we divide the total number of buckets needed by the number of buckets carried per round:\\n$$110 \\\\div 5 = 22$$\\n\\nFinal: 22\\n"],"token_pins":null,"correct":[false,false,true,true,true]}],"guard":[{"row":2504,"question":"Elsie has a specific amount of wet wipes in a container in the morning. Throughout the day, she refills the container with 10 more wipes after using up 20. By nighttime, she only has 60 wipes left. How many wipes were in the container in the morning?","ids":["8c2715baa7dccce06e4f9050733d18f50d52b96e6d518dcf9d4c2a017870a14d","89e1e788c8386710028b0afcce357a64a37b54cae8a1b86e6dccb56a034b68d9","62d4c8051cc9d2d6e111d1ce4335fe04bf7d021d918bcb337cd49e7b187902fa","ea7a439af1dcc6f21d60bffc450c244629959f8b234f5ada4db95dd3c333de76","aa0714fb4811c3f6ccc7e367c71e1c4d1cf7a475f74d03de1c5ae3c195a217ca"],"replies":["Let $x$ be the initial number of wipes.\\n1.  Refill: $x + 10$\\n2.  Use 20: $(x + 10) - 20 = x - 10$\\n3.  Refill: $(x - 10) + 10 = x$\\n4.  End of day: $x - 20$\\n\\nGiven that the final amount is 60:\\n$x - 20 = 60$\\n$x = 80$\\n\\nFinal: 80\\n","Let $x$ be the initial number of wipes in the morning.\\nIn each cycle, she uses 20 wipes and refills with 10, so the net change per cycle is $-20 + 10 = -10$ wipes.\\nSince she refills after using 20, there are two operations per cycle (use 20, add 10).\\nTotal net change over the day is $2 \\\\times (-10) = -20$ wipes.\\nThe equation is: $x - 20 = 60$.\\nSolving for $x$: $x = 80$.\\n\\nFinal: 80\\n","Let $M$ be the number of wipes in the morning.\\nShe uses 20, leaving $M - 20$.\\nShe adds 10, leaving $(M - 20) + 10 = M - 10$.\\nThis amount remains until evening when she uses another 20, leaving $M - 10 - 20 = M - 30$.\\nWe are given that the remaining amount is 60.\\nEquation: $M - 30 = 60$.\\nSolving for $M$: $M = 60 + 30 = 90$.\\n\\nFinal: 90\\n","Let $x$ be the number of wipes in the morning.\\n1. Refills: She adds 10 wipes, so the amount is $x + 10$.\\n2. Usage: She uses 20 wipes, so the amount becomes $(x + 10) - 20 = x - 10$.\\n3. Nighttime: She has 60 wipes left.\\n\\nEquation: $x - 10 = 60$\\nSolving for $x$: $x = 60 + 10 = 70$.\\n\\nFinal: 70\\n","Let $x$ be the initial number of wipes.\\nAfter the first cycle (using 20 and adding 10), the amount becomes $x - 20 + 10 = x - 10$.\\nThis process repeats twice before reaching 60.\\nThe equation is: $x - 10 - 10 + 10 - 10 = 60$.\\nSimplifying: $x - 10 = 60$.\\nSolving for $x$: $x = 70$.\\n\\nFinal: 70\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":1767,"question":"Juvy has a garden that has 20 rows with 10 plants in each row. She plants parsley in the first 3 rows and rosemary in the last two rows. The rest of the rows will be planted with chives. How many chives will Juvy plant?","ids":["1dce2a07a4f1fbc5419e0fc0bd5de941b03f6d9f5d7754fd26901b70a0a677b7","b77cec72332f75835be674b3e6a655c8dc023c5776c3bf56dcfa782b5a11987e","6d945f6133f361e280d86f58804cafbc28353af30e386b5db9ee9e513228c799","6cdaa97634944020a2de6b790f50f094aae6d89b5e2417085ac272d8dd959c6b","b5a91b438b908f959b9b3b9af350c7bc69eba412ca31784b636120f187ea50be"],"replies":["1. Total rows = 20\\n2. Rows with parsley = 3\\n3. Rows with rosemary = 2\\n4. Rows with chives = 20 - (3 + 2) = 15\\nFinal: 15\\n","Total rows = 20\\nRows with parsley = 3\\nRows with rosemary = 2\\nRows with chives = Total rows - (Rows with parsley + Rows with rosemary)\\nChives = 20 - (3 + 2) = 20 - 5 = 15\\n\\nFinal: 15\\n","Total plants = 20 rows \\u00d7 10 plants/row = 200 plants.\\nPlanted so far = 3 rows of parsley + 2 rows of rosemary = 5 plants.\\nRemaining for chives = 200 - 5 = 195.\\n\\nFinal: 195\\n","Total plants = 20 rows \\u00d7 10 plants/row = 200.\\nPlanted in first 3 rows = 3 \\u00d7 10 = 30.\\nPlanted in last 2 rows = 2 \\u00d7 10 = 20.\\nChives = 200 - 30 - 20 = 150.\\n\\nFinal: 150\\n","Total plants = 20 rows \\u00d7 10 plants/row = 200 plants.\\nPlants used for parsley = 3 rows \\u00d7 10 plants/row = 30 plants.\\nPlants used for rosemary = 2 rows \\u00d7 10 plants/row = 20 plants.\\nPlants for chives = 200 - 30 - 20 = 150.\\nFinal: 150\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":3277,"question":"The minimum age required to be employed at a company is 25 years. Dara aspires to work for the company and will be half the age of Jane in six years. If Jane is currently working for the company and is 28 years old, how long is it before Dara reaches the minimum age required by the company to be employed?","ids":["bf18a124d3ed344abf0eaf83127cf2b73ad32d03f1a5105d3e947ae09dede913","6f49e64bb66b7dc613ed74b155df1b47de6f3b63ec2bb5f127319ebc33e99f80","04bfa5c176f70b2e71ec5d3c7c9e58e6fa3d43ddd6332da10de95db3ef4b70a8","4f1c6a13a410f69227efecedb0dd17b8f328ac1a11028e4de8440214213c724c","493d41aea10833bdd5a51a2043403f503c2cd3479e934c7643a2e95b49590822"],"replies":["1. Current ages: Jane = 28, Dara = 28 - 28 = 0.\\n2. Future ages (in 6 years): Jane = 28 + 6 = 34, Dara = 0 + 6 = 6.\\n3. Minimum age: 25.\\n4. Time required: 25 - 6 = 19 years.\\n\\nFinal: 19\\n","First, determine Dara\'s current age. Since Dara will be half Jane\'s age in six years, and Jane is currently 28, Dara will be $28 / 2 = 14$ years old in six years.\\nDara\'s current age is therefore $14 - 6 = 8$ years old.\\n\\nNext, calculate the time required to reach the minimum age of 25.\\n$25 - 8 = 17$ years.\\n\\nFinal: 17\\n","1. Calculate Jane\'s age in six years: $28 + 6 = 34$.\\n2. Calculate Dara\'s age in six years: $34 \\\\times 0.5 = 17$.\\n3. Determine the difference between Dara\'s age in six years and the minimum age requirement: $25 - 17 = 8$.\\n4. Subtract this difference from the current age of Jane to find the total time required: $6 - 8 = -2$.\\n\\nFinal: -2\\n","1. Jane\'s current age: 28.\\n2. Jane\'s age in 6 years: $28 + 6 = 34$.\\n3. Dara\'s age in 6 years: $34 / 2 = 17$.\\n4. Current Dara\'s age: $28 - 17 = 11$ years.\\n5. Years until minimum age: $25 - 11 = 14$.\\n\\nFinal: 14\\n","1. **Jane\'s current age**: 28 years.\\n2. **Jane\'s age in six years**: $28 + 6 = 34$ years.\\n3. **Dara\'s age in six years**: Half of Jane\'s future age = $\\\\frac{34}{2} = 17$ years.\\n4. **Dara\'s current age**: $17 - 6 = 11$ years.\\n5. **Difference in age**: $25 - 11 = 14$ years.\\n\\nFinal: 14\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":3423,"question":"There are 14 chickens in the coop, and twice that many in the run. There is 4 less than double the number of chickens free ranging as in the run.  How many chickens are free ranging?","ids":["a6bd6ab9a8ceb70355d4157456df5bfcef939544500aa2f0931b43d9c28872b4","2a9a98b24db16ab10d38c1c7dc035a38554467125d23ca0d2dfb2b88c20e45f8","d18621ef43dd56a0b47ab359faa1f564f449d8b08525c06486c2fcaeeb63f69a","8128a30ec129870208687525255a4721438125bcdef6d4a99bd5eef823e8d7d1","ec72944ae1624c46b563c864d2057a5e90dd4ed5b9695f59f7bd68ef2087ca1a"],"replies":["1. Chickens in the coop: 14\\n2. Chickens in the run: $14 \\\\times 2 = 28$\\n3. Chickens free ranging: $28 \\\\times 2 - 4 = 52 - 4 = 48$\\nFinal: 48\\n","1. Chickens in the coop: 14\\n2. Chickens in the run: $14 \\\\times 2 = 28$\\n3. Chickens free ranging: $28 - (2 \\\\times 4) = 28 - 8 = 20$\\nFinal: 20\\n","1. Chickens in the coop: 14\\n2. Chickens in the run: $14 \\\\times 2 = 28$\\n3. Chickens free ranging: $28 \\\\times 2 - 4 = 56 - 4 = 52$\\n\\nFinal: 52\\n","1. Chickens in the coop = 14\\n2. Chickens in the run = $14 \\\\times 2 = 28$\\n3. Chickens free ranging = $28 \\\\times 2 - 4 = 56 - 4 = 52$\\n\\nFinal: 52\\n","1. Chickens in the coop: 14\\n2. Chickens in the run: $14 \\\\times 2 = 28$\\n3. Chickens free ranging: $28 + (28 - 4) = 28 + 24 = 52$\\n\\nFinal: 52\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":4554,"question":"Michael ran a bakeshop and had to fill an order for 5 peach pies, 4 apple pies and 3 blueberry pies.  Each pie recipe called for 3 pounds of fruit each.  At the market, produce was on sale for $1.00 per pound for both blueberries and apples.  The peaches each cost $2.00 per pound.  How much will Michael spend at the market buying the fruit for his pie order?","ids":["c3f5a0b7924bee452de11cdd9484ff340924830919f1ee83784d56929500c336","a91765a63e4077259f213a23096d8e4c3f9c3aca391c6fd7f34aab5aa39cdf4c","f4643830146510110662490e34168fddc96b5fe2bbc63112692e1b3324baf0a2","24a5d417050ab31d5beb6fc65a81d308cf531b94fb23a400a409857b0610fef3","13f5b219095822d814c7d68e662c3f592ad92cb5600f513eb6e7603fbbd035dc"],"replies":["1. Calculate the total pounds of fruit needed: $5 \\\\text{ (peaches)} + 4 \\\\text{ (apples)} + 3 \\\\text{ (blueberries)} = 12 \\\\text{ pounds}$.\\n2. Calculate the cost of blueberries and apples: $12 \\\\text{ pounds} \\\\times \\\\$1.00/\\\\text{lb} = \\\\$12.00$.\\n3. Calculate the cost of peaches: $12 \\\\text{ pounds} \\\\times \\\\$2.00/\\\\text{lb} = \\\\$24.00$.\\n4. Calculate the total cost: $\\\\$12.00 + \\\\$24.00 = \\\\$36.00$.\\n\\nFinal: 36\\n","1. Calculate total pounds of fruit needed: $5 \\\\text{ (peaches)} + 4 \\\\text{ (apples)} + 3 \\\\text{ (blueberries)} = 12 \\\\text{ pounds}$.\\n2. Calculate cost for peaches: $12 \\\\text{ pounds} \\\\times \\\\$2.00/\\\\text{lb} = \\\\$24.00$.\\n3. Calculate cost for apples and blueberries combined: $12 \\\\text{ pounds} \\\\times \\\\$1.00/\\\\text{lb} = \\\\$12.00$.\\n4. Calculate total cost: $\\\\$24.00 + \\\\$12.00 = \\\\$36.00$.\\n\\nFinal: 36.00\\n","To find the total cost, we first calculate the pounds of fruit needed for each type of pie and then multiply by the unit price.\\n\\n1.  **Blueberries**: 3 pies $\\\\times$ 3 pounds/pie = 9 pounds.\\n    Cost: $9 \\\\times \\\\$1.00 = \\\\$9.00$.\\n2.  **Apples**: 4 pies $\\\\times$ 3 pounds/pie = 12 pounds.\\n    Cost: $12 \\\\times \\\\$1.00 = \\\\$12.00$.\\n3.  **Peaches**: 5 pies $\\\\times$ 3 pounds/pie = 15 pounds.\\n    Cost: $15 \\\\times \\\\$2.00 = \\\\$30.00$.\\n\\n**Total Cost**: $\\\\$9.00 + \\\\$12.00 + \\\\$30.00 = \\\\$51.00$.\\n\\nFinal: 51\\n","First, calculate the total pounds of fruit required:\\n- Peaches: 5 pies $\\\\times$ 3 pounds/pie = 15 pounds\\n- Apples: 4 pies $\\\\times$ 3 pounds/pie = 12 pounds\\n- Blueberries: 3 pies $\\\\times$ 3 pounds/pie = 9 pounds\\n- Total: 15 + 12 + 9 = 36 pounds\\n\\nNext, calculate the cost for each fruit type:\\n- Blueberries: 9 pounds $\\\\times$ $1.00/lb = $9.00\\n- Apples: 12 pounds $\\\\times$ $1.00/lb = $12.00\\n- Peaches: 15 pounds $\\\\times$ $2.00/lb = $30.00\\n\\nFinally, sum the total cost:\\n$9.00 + $12.00 + $30.00 = $51.00\\n\\nFinal: 51\\n","First, calculate the total pounds of fruit required:\\n5 peach pies $\\\\times$ 3 pounds/pie = 15 pounds of peaches\\n4 apple pies $\\\\times$ 3 pounds/pie = 12 pounds of apples\\n3 blueberry pies $\\\\times$ 3 pounds/pie = 9 pounds of blueberries\\n\\nNext, calculate the cost for each fruit type:\\nPeaches: 15 pounds $\\\\times$ $2.00/lb = $30.00\\nApples: 12 pounds $\\\\times$ $1.00/lb = $12.00\\nBlueberries: 9 pounds $\\\\times$ $1.00/lb = $9.00\\n\\nFinally, sum the total cost:\\n$30.00 + $12.00 + $9.00 = $51.00\\n\\nFinal: 51\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":5245,"question":"John makes 6 dozen cookies for a bake sale.  He sells each cookie for $1.5 and each cookie costs $0.25 to make.  He splits the profit between two charities evenly.  How much does each charity get?","ids":["e132f2a09864081dc2e5be20c602263e31b5e5e6bc5917fd804c7979ba5b5721","0d8efa00ea0dcb8cbfb18adc3b3f14a29864228518e859df6b87187a8f268ba4","856fa25516bc45ad1b761f2bfa6a4c9a5e7e14e40f6c45139b4f2d5d96d570ae","22b18d0e83ad6f3bbcc740d8fc29960ce25c2f871a19bce58693c12135b0103b","c8768533f417434798e586416736faf75e643988b05567820fbf77999fd9af0a"],"replies":["1. Calculate total revenue: 6 dozen $\\\\times$ 12 cookies/dozen $\\\\times$ $1.50 = 108$ cookies $\\\\times$ $1.50 = $162.\\n2. Calculate total cost: 108 cookies $\\\\times$ $0.25 = $27.\\n3. Calculate profit: $162 - $27 = $135.\\n4. Split profit evenly: $135 / 2 = $67.50.\\nFinal: 67.5\\n","1. Calculate total revenue: $6 \\\\text{ dozen} \\\\times 12 \\\\text{ cookies/dozen} \\\\times \\\\$1.50 = \\\\$108$.\\n2. Calculate total cost: $108 \\\\text{ cookies} \\\\times \\\\$0.25 = \\\\$27$.\\n3. Calculate profit: $\\\\$108 - \\\\$27 = \\\\$81$.\\n4. Split profit evenly: $\\\\$81 / 2 = \\\\$40.50$.\\n\\nFinal: 40.50\\n","1. Calculate total cookies: 6 dozen = 6 * 12 = 72 cookies.\\n2. Calculate revenue: 72 * $1.50 = $108.00.\\n3. Calculate total cost: 72 * $0.25 = $18.00.\\n4. Calculate profit: $108.00 - $18.00 = $90.00.\\n5. Split profit evenly: $90.00 / 2 = $45.00.\\n\\nFinal: 45\\n","1. Calculate total sales: 6 dozen cookies \\u00d7 12 cookies/dozen \\u00d7 $1.50/cookie = $108.00.\\n2. Calculate total cost: 6 dozen cookies \\u00d7 12 cookies/dozen \\u00d7 $0.25/make = $18.00.\\n3. Calculate profit: $108.00 - $18.00 = $90.00.\\n4. Calculate share per charity: $90.00 / 2 = $45.00.\\n\\nFinal: 45\\n","1. Calculate the cost of making 6 dozen cookies: $6 \\\\times 12 \\\\times \\\\$0.25 = \\\\$18$.\\n2. Calculate the revenue from selling 6 dozen cookies: $6 \\\\times 12 \\\\times \\\\$1.50 = \\\\$108$.\\n3. Calculate the total profit: $\\\\$108 - \\\\$18 = \\\\$90$.\\n4. Divide the profit equally between the two charities: $\\\\$90 / 2 = \\\\$45$.\\n\\nFinal: 45\\n"],"token_pins":null,"correct":[false,false,true,true,true]}],"shadow":[{"row":5101,"question":"Johnny is buying planks of wood to build some tables. Each table needs a plank of wood for each of the legs and 5 planks of wood for the surface. If Johnny wants to build 5 tables, how many planks of wood does he need?","ids":["146c75f9d013540bf547009c810d6c94d94b3cfaa91f878a5e7cc3a9bdc3a09d","5a7266d679cb91760e631e55cc6bec484645ff5f1b1121d901ab17b86ecd6b4d","93b7917eddfc32e5cf413c64b688f6415e821d19befb004443df04d4dfba53cd","78a0bcae0014164791a1ac9f6a93baf3442c6179ac634ae8da68cf694ac01369","ada2ecf8663931fe3ba9755690e6716286c8625d127ba6545dac7e9aa453568b"],"replies":["1 table needs 6 planks ($4 \\\\text{ legs} + 2 \\\\text{ for the table}$).\\n$5 \\\\text{ tables} \\\\times 6 \\\\text{ planks/table} = 30$.\\n\\nFinal: 30\\n","Each table requires $3$ legs ($1$ each) plus $5$ surface planks, totaling $8$ planks per table.\\nFor $5$ tables, the total is $8 \\\\times 5 = 40$ planks.\\n\\nFinal: 40\\n","To build one table, Johnny needs 4 planks for the legs and 5 planks for the surface, totaling 9 planks.\\nFor 5 tables, he needs 5 multiplied by 9.\\n$5 \\\\times 9 = 45$.\\n\\nFinal: 45\\n","To build one table, Johnny needs 4 planks for the legs and 5 planks for the surface, totaling 9 planks per table. For 5 tables, the calculation is $9 \\\\times 5 = 45$.\\n\\nFinal: 45\\n","1. Calculate the planks needed for one table: 4 legs + 5 surface planks = 9 planks.\\n2. Calculate the total planks for 5 tables: 9 planks/table \\u00d7 5 tables = 45 planks.\\n\\nFinal: 45\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6970,"question":"Joel collected a bin of old toys to donate. By asking his friends, he was able to collect 18 stuffed animals, 42 action figures, 2 board games, and 13 puzzles. His sister gave him some of her old toys from her closet, and then Joel added twice as many toys from his own closet as his sister did from hers. In all, Joel was able to donate 108 toys. How many of the donated toys were Joel\\u2019s?","ids":["3c9088cdf862a592252451b60b44481f18b108265f7f7604aa9823349b877b9b","45fde757a34058eaf28e248f62874fb16f8fc4a18fc1fa370a4a58bf35430fc7","1caf2bd43377b668bf92cea1cc265529692640b967b2212c381e9d0e11e965d7","2c3e20044660f87c58e193d0ed6d0324ac636222051d24efd25bd2c1332a0660","7ac8af30ee769cd7ddf595e3fc92723f647794bc30fc29704997e48b95396fa6"],"replies":["First, calculate the total number of toys Joel collected from his friends:\\n$18 + 42 + 2 + 13 = 75$ toys.\\n\\nNext, determine the number of toys donated by his sister. Since the total is 108, subtract the friends\' contribution:\\n$108 - 75 = 33$ toys.\\n\\nJoel then added twice as many of his own toys as his sister\'s:\\n$2 \\\\times 33 = 66$ toys.\\n\\nFinally, subtract the sister\'s contribution from the total to find Joel\'s share:\\n$108 - 33 = 75$.\\n\\nFinal: 75\\n","1. Calculate the total number of toys Joel already collected: $18 + 42 + 2 + 13 = 75$.\\n2. Determine the number of toys Joel received from his sister: $108 - 75 = 33$.\\n3. Calculate the number of toys Joel added from his own closet: $33 \\\\times 2 = 66$.\\n4. Final: 66\\n","First, calculate the total number of toys Joel originally collected:\\n$18 + 42 + 2 + 13 = 75$ toys.\\n\\nNext, determine how many toys Joel added by subtracting the original collection from the total donated amount:\\n$108 - 75 = 33$ toys added.\\n\\nLet $S$ be the number of toys Joel\'s sister gave and $J$ be the number of toys Joel added. The problem states $J = 2S$.\\nSo, $S + 2S = 33$, which means $3S = 33$, giving $S = 11$.\\nTherefore, Joel added $2 \\\\times 11 = 22$ toys.\\n\\nFinal: 22\\n","1. Calculate the number of toys from friends: $18 + 42 + 2 + 13 = 75$.\\n2. Determine the total number of toys from Joel\'s collection: $108 - 75 = 33$.\\n3. Let $x$ be the number of toys Joel\'s sister gave him. Then Joel added $2x$ toys from his own closet.\\n4. Set up the equation: $x + 2x = 33$.\\n5. Solve for $x$: $3x = 33$, so $x = 11$.\\n6. Calculate the number of toys Joel contributed: $2x = 2 \\\\times 11 = 22$.\\n\\nFinal: 22\\n","1. Calculate the total toys collected by Joel\'s friends:\\n   $18 + 42 + 2 + 13 = 75$ toys.\\n\\n2. Determine the total number of toys donated by Joel:\\n   $108$ toys.\\n\\n3. Calculate the number of toys from Joel\'s own closet:\\n   $108 - 75 = 33$ toys.\\n\\n4. Calculate the number of toys from his sister\'s closet:\\n   Let $S$ be the number of toys from the sister. Joel added twice as many as his sister ($2S$).\\n   $S + 2S = 33$\\n   $3S = 33$\\n   $S = 11$ toys.\\n\\n5. Calculate the number of toys that were Joel\'s:\\n   $33 - 11 = 22$ toys.\\n\\nFinal: 22\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":3069,"question":"Marianne was 20 years old when Bella was 8 years old. How old will Marianne be when Bella turns 18?","ids":["369996585d6a1055e0b139571d89dc39b575e5fe69fd0b8f5855143f993020ad","862f1c55455866541963e10ce0eb6baf422937da2ff7d5361b57d12e7150847e","274b409b33822af26fef564df91f7d00aa091bd01bfd1553d02e57b7f63358d8","e469b485e0eec21277352bb50458b661ce705d99a34c5badd994c4c347899a32","b63881fa329cbe4896a93ca6c41b108149cb4c17600c2bb8d8309cf9bb90ab95"],"replies":["1. Calculate the age difference between Marianne and Bella: $20 - 8 = 12$ years.\\n2. Subtract this difference from Bella\'s target age: $18 - 12 = 6$.\\n\\nFinal: 6\\n","1. Calculate the age difference between the two: $20 - 8 = 12$.\\n2. Subtract the age difference from the target age for Bella: $18 - 12 = 6$.\\nFinal: 6\\n","1. Determine the age difference: 20 - 8 = 12 years.\\n2. Add the age difference to Bella\'s target age: 18 + 12 = 30.\\nFinal: 30\\n","1. Calculate the age difference: 20 - 8 = 12 years.\\n2. Add the age difference to Bella\'s new age: 18 + 12 = 30.\\nFinal: 30\\n","To find Marianne\'s age when Bella turns 18:\\n1. Calculate the age difference: $20 - 8 = 12$ years.\\n2. Add the age difference to Bella\'s new age: $18 + 12 = 30$.\\n\\nFinal: 30\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":464,"question":"Frankie and Carla played 30 games of ping pong against each other.  Frankie won half as many games as did Carla.  How many games did Carla win?","ids":["5f3ab7356affe210663e1ea9c6764328d83b601c4a862481355cabf4af7b5802","4fda540b87900f16aa14ef533607b09a2d088f9f4ccec392f108a63372a18741","64fcf5836265bdf66c83992fa6cd1632f3fdd1650bcf15a5924a9d8388bbc70a","51a7c12f5170c66ac0d72f84bc35d73ba8169bfe0e869ee2c7ad0078a29fa153","3afcdbcbf9dfcd55dbf144679f9fea2097040af5ce73e65a8d36010c7a08be6d"],"replies":["Total games: 30\\nCarla\'s wins: $30 \\\\times 2 = 60$\\nFrankie\'s wins: $60 \\\\div 2 = 30$\\nTotal games won: $60 + 30 = 90$\\nGames Carla won: $60 \\\\div 2 = 30$\\nFinal: 30\\n","Total games: 30\\nFrankie\'s games: $30 \\\\div 2 = 15$\\nCarla\'s games: $30 - 15 = 15$\\n\\nFinal: 15\\n","Let $C$ be the number of games Carla won. Since Frankie won half as many, Frankie won $0.5C$. The total number of games is the sum of wins for both players:\\n$$C + 0.5C = 30$$\\n$$1.5C = 30$$\\n$$C = \\\\frac{30}{1.5} = 20$$\\n\\nFinal: 20\\n","Total games = 30.\\nCarla\'s games = $\\\\frac{2}{3}$ of 30.\\n$30 \\\\times \\\\frac{2}{3} = 20$.\\n\\nFinal: 20\\n","Total games = 30.\\nSince Frankie won half as many as Carla, the ratio of Carla\'s wins to Frankie\'s wins is 2:1.\\nCarla\'s wins = $\\\\frac{2}{2+1} \\\\times 30 = \\\\frac{2}{3} \\\\times 30 = 20$.\\nFinal: 20\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":5936,"question":"Traci and Harris are baking cakes together. Traci has brought flour from her own house and Harris has 400g of flour in his house. Each cake needs 100g of flour and Traci and Harris have created 9 cakes each. How much flour, in grams, did Traci bring from her own house?","ids":["fc3f736687d74a66db16a4a1eedcecaf4902ff7d73ad8c3816680bbab36c484e","c82ad2a2f68f9f9d73c5cb8884e1a9964b9afaf70bbd8b8fe25737d3120f704e","3aadeb35bb8b84738591feefcb3ffb384d279875501b8793abdc5ffaf702d9de","791fb582c66d8c806170e7f5718b4f0821d20ccabb60de0de82910906b008059","1463268849e3f20679141ffb28779f148a7048d6fb1bbe9b500349b09745cfe7"],"replies":["Total flour required for 18 cakes = 18 \\u00d7 100 = 1800g.\\nFlour already in Harris\'s house = 400g.\\nFlour needed by Traci = 1800g - 400g = 1400g.\\n\\nFinal: 1400\\n","Total flour required for 9 cakes each = 9 \\u00d7 100g = 900g.\\nTotal flour available = 900g (needed) + 400g (Harris\'s) = 1300g.\\nFlour brought by Traci = 1300g - 400g = 900g.\\n\\nFinal: 900\\n","Total flour needed = 9 cakes \\u00d7 100g = 900g.\\nTotal flour available = 400g (Harris) + x (Traci).\\nEquation: 400 + x = 900.\\nx = 900 - 400 = 500.\\n\\nFinal: 500\\n","1. Total flour needed for 9 cakes = $9 \\\\times 100 = 900$g.\\n2. Harris contributed 400g.\\n3. Traci\'s contribution = Total needed - Harris\'s contribution = $900 - 400 = 500$g.\\n\\nFinal: 500\\n","Total flour needed = 9 cakes \\u00d7 100g/cake = 900g.\\nFlour Harris already has = 400g.\\nFlour Traci brought = Total needed - Flour Harris has = 900g - 400g = 500g.\\nFinal: 500\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6149,"question":"A bag of chips weighs 20 ounces, and a tin of cookies weighs 9 ounces. If Jasmine buys 6 bags of chips and 4 times as many tins of cookies, how many pounds does she have to carry?","ids":["b31be64c26f15d05b6f2b7dc202bad662b0e7c8474dc6b7fc74db2cc9e8b54b7","7c977daa5d332dca05c2ca0119730fc2155afdfc1f0b0fe06d270042f4c456b4","4266a0c554057a3527f9c2b44b277b8ebe54041b7643d53f7c728a17789d4889","db5faf3e92e7d0e61bba12cd86e0500c7f0e57016c2a587dfd204b0a5ee54794","d00339e41bfc9dd12d7eb7a5c22d3ee22b6310b1350a43a98e58c0da568a8292"],"replies":["First, calculate the weight of the chips:\\n$6 \\\\times 20 = 120$ ounces.\\n\\nNext, determine the number of tins of cookies:\\n$4 \\\\times 4 = 16$ tins.\\n\\nCalculate the weight of the cookies:\\n$16 \\\\times 9 = 144$ ounces.\\n\\nNow, sum the total weight in ounces:\\n$120 + 144 = 264$ ounces.\\n\\nConvert the total weight to pounds (since 16 ounces = 1 pound):\\n$264 \\\\div 16 = 16.5$ pounds.\\n\\nFinal: 16.5\\n","1. Calculate the total weight of the chips: $6 \\\\times 20 = 120$ ounces.\\n2. Calculate the number of tins: $4 \\\\times 4 = 16$ tins.\\n3. Calculate the total weight of the cookies: $16 \\\\times 9 = 144$ ounces.\\n4. Sum the total weight in ounces: $120 + 144 = 264$ ounces.\\n5. Convert ounces to pounds ($16$ ounces = $1$ pound): $264 \\\\div 16 = 16.5$ pounds.\\n\\nFinal: 16.5\\n","1. Calculate the total weight of chips: $6 \\\\text{ bags} \\\\times 20 \\\\text{ ounces/bag} = 120 \\\\text{ ounces}$.\\n2. Calculate the number of tins: $4 \\\\times 4 = 16 \\\\text{ tins}$.\\n3. Calculate the total weight of cookies: $16 \\\\text{ tins} \\\\times 9 \\\\text{ ounces/tin} = 144 \\\\text{ ounces}$.\\n4. Calculate the total weight in ounces: $120 + 144 = 264 \\\\text{ ounces}$.\\n5. Convert ounces to pounds ($1 \\\\text{ pound} = 16 \\\\text{ ounces}$): $264 \\\\div 16 = 16.5 \\\\text{ pounds}$.\\n\\nFinal: 16.5\\n","1. **Calculate the weight of chips:**\\n   $6 \\\\text{ bags} \\\\times 20 \\\\text{ ounces/bag} = 120 \\\\text{ ounces}$\\n\\n2. **Calculate the number of tins:**\\n   Jasmine buys 4 times as many tins as bags, so $4 \\\\times 6 = 24 \\\\text{ tins}$.\\n\\n3. **Calculate the weight of cookies:**\\n   $24 \\\\text{ tins} \\\\times 9 \\\\text{ ounces/tin} = 216 \\\\text{ ounces}$\\n\\n4. **Calculate total weight in ounces:**\\n   $120 + 216 = 336 \\\\text{ ounces}$\\n\\n5. **Convert ounces to pounds (16 ounces = 1 pound):**\\n   $336 \\\\div 16 = 21 \\\\text{ pounds}$\\n\\nFinal: 21\\n","1. Chips: $6 \\\\text{ bags} \\\\times 20 \\\\text{ oz/bag} = 120 \\\\text{ oz}$\\n2. Cookies: $4 \\\\times 6 = 24 \\\\text{ bags}$; $24 \\\\text{ bags} \\\\times 9 \\\\text{ oz/bag} = 216 \\\\text{ oz}$\\n3. Total ounces: $120 + 216 = 336 \\\\text{ oz}$\\n4. Convert to pounds: $336 \\\\div 16 = 21 \\\\text{ lbs}$\\n\\nFinal: 21\\n"],"token_pins":null,"correct":[false,false,false,true,true]}],"learning_rate":5e-05,"weight_decay":0.01,"eps":1e-08,"betas":[0.9,0.999],"seed":17,"rank":8,"scale":1.0,"regularizer":0.0001,"shape_fraction":0.1,"log_odds_limit":0.65,"limit_s":4500,"models":[["adam",16,1.0],["joint",16,1.0]],"safety":{"guard_mean_ce_rise":0.01,"guard_worst_ce_rise":0.05,"reference_kl":0.01,"previous_kl":0.002,"shadow_mean_ce_rise":0.01,"shadow_worst_ce_rise":0.05,"shadow_reference_kl":0.01,"reductions":[1.0,0.5,0.25,0.125,0.0625]},"eval_at":[0,1,4,8,16,32,48,64],"guard_positions_per_reply":8,"pass_criteria":{"equiv":0.8,"paired":0.9,"projection":0.35,"residual":0.25},"control_note":"Mean reply NLL per token. Check KL(P0||Pnew) and KL(Plast||Pnew) on 8 evenly spaced teacher-forced positions per independent monitor question. Shadow metrics never enter acceptance. A rejected arm is ineligible for promotion. No training on either holdout."}')
if __name__=="__main__":boot()
