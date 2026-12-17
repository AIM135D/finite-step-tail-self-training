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
    require(p.parent==Path('D:/Projects/RSI_Geometry_20261213'),'wrong workspace')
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
                require(sum(p.numel() for p in model.parameters())==1543714304,'unexpected architecture')
                run(model,seq)
                emit('completed',peak_reserved_gib=checkmem())
            except BaseException as exc:
                emit('failed',reason=str(exc),trace=traceback.format_exc()[-1800:]);raise

def run(model,seq):
    from model import LowRankLinear,LORA_SUFFIXES
    from torch.nn import functional as F
    import torch.nn as nn
    require(cfg['rank']==8 and cfg['scale']==1.0,'wrong adapter')
    model.requires_grad_(False).to('cuda')
    taps={};active=[False];mods=[]
    class PerSample(LowRankLinear):
        def forward(self,x):
            small=F.linear(x,self.a)
            y=F.linear(small,self.b)
            if active[0]:
                x0=x.detach();h0=small.detach()
                def save(dy):
                    with torch.no_grad():
                        db=torch.bmm(dy.transpose(1,2),h0)
                        da=torch.bmm((dy@self.b).transpose(1,2),x0)
                        taps[id(self)]=(da.flatten(1),db.flatten(1))
                y.register_hook(save)
            return self.base(x)+y
    for l in range(28):
        for sub in LORA_SUFFIXES:
            name=f'model.layers.{l}.{sub}'
            parent,k=name.rsplit('.',1);part=model.get_submodule(parent)
            adapt=PerSample(getattr(part,k),name,cfg['seed'])
            setattr(part,k,adapt);mods.append(adapt)
    require(len(mods)==196,'all layers required')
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
                    rows.append(G[:4]-G[4:])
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
                            discrepancy=float((true-rows[-1][0]).norm()/true.norm().clamp_min(1e-10))
                            emit('gradient_check',relative_error=discrepancy,sum_error=float(err),score_error=float(abs((terms[0]-terms[1]).detach()-(scores[0]-scores[4]))))
                            require(discrepancy<3e-4,'direct gradient mismatch')
                    del G
                del x
            if validate:emit('memory',pack=i,peak=torch.cuda.max_memory_reserved()/2**30,allocated=torch.cuda.memory_allocated()/2**30)
            if torch.cuda.memory_reserved()>18*2**30:torch.cuda.empty_cache()
            checkmem()
        model.zero_grad(set_to_none=True)
        return torch.stack(values),torch.cat(rows) if do_grad else None
    z0,J0=scores_and_rows(True,True)
    require(torch.isfinite(z0).all().item(),'bad initial scores')
    base,sh0=watch(guard),watch(shadow)
    a0=torch.tensor(cfg['a0'],device='cuda',dtype=torch.float64)
    emit('initialized',parameters=len(initial),raw=z0.tolist(),guard_ce=base[0].tolist(),shadow_ce=sh0[0].tolist(),peak_reserved_gib=checkmem())
    def gram(J,d):
        k=torch.zeros(24,24,dtype=torch.float64,device='cuda');b=torch.zeros(24,dtype=torch.float64,device='cuda')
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
        a=torch.as_tensor(alpha,dtype=torch.float64,device='cuda')
        corrected=torch.empty_like(d)
        for i in range(0,J.size(1),262144):
            sl=slice(i,i+262144);corrected[sl]=rate*d[sl].double()+a@J[:,sl].double()
        return corrected,dict(min_eig=float(lam[0]),max_eig=float(lam[-1]),unbounded=unconstrained,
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
            grad=resid.float()@J
            m.mul_(b1).add_(grad,alpha=1-b1)
            v.mul_(b2).addcmul_(grad,grad,value=1-b2)
            d=-eta*(mult if method=='adam_wide' else 1.)*(m/(1-b1**k)/(v.sqrt()/math.sqrt(1-b2**k)+cfg['eps'])+cfg['weight_decay']*theta)
            base_norm=float(d.norm());meta={}
            if method not in ('adam','adam_wide'):
                pred=(J@d).reshape(6,4).double()
                desired=targets(z,q,pred,method)
                d,meta=correct(J,d,desired,cap)
            d*=min(1.,cap/max(float(d.norm()),1e-20))
            require(torch.isfinite(d).all().item(),'nonfinite update')
            predicted=J@d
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

cfg=json.loads('{"model":"F:/Projects/RSI_Expansion_QwenMath_15B_aafeb0f_recovered","checkpoint":{"config.json":"a48e6ab280ad87a25f06da604d486aa819b9c1bc467dae7c25fe5d05c57f5511","generation_config.json":"6cdbb935125f725b568855b396e182b00c9c736fdfab1ef3970087f4ee5cac3f","merges.txt":"599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3","model.safetensors":"08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9","tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539","tokenizer_config.json":"d743761ff02297cc5cdf38a612b0f78d5cdf5ceb3f251ab1d25ad353d24b1887","vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},"a0":[-2.6592600369327783,-2.4769384801388235,-1.870802676568508,-3.170085660698769,-0.4307829160924542],"targets":{"Wshape_low":[-21.28452146747856,-16.012078536567877,-14.243995782917834,-8.401972149249225,-0.00022521289758339446],"hard_low":[-21.274080295462227,-14.968245369400442,-9.42515786738964,-8.844293206616339,-0.0002252128975833941]},"arms":["Wshape_low","hard_low"],"steps":16,"tag":"new-development","banks":[{"row":557,"question":"Andy harvests all the tomatoes from 18 plants that have 7 tomatoes each. If he dries half the tomatoes and turns a third of the remainder into marinara sauce, how many tomatoes are left?","ids":["960a134d4a27243a104dffde73d219e8e08789720e7d782ece2ae753addd2e10","d5c9292bb345a79c2ace6b14320c021d616cca5a801137432a96fae1cfdf0bb6","49053b3f34d804887a14520425db22a570cecbbff3d8cbdb6e3aef31b32ddaa5","5e2413c2f12ee2e51511463108db07f23a4464b16cb9e60b07a4bbc95913c303","56fc7fb7345c6caa00c255a24216fa127984007750dbb3b66337e69ca1821e08"],"replies":["1. Total tomatoes: $18 \\\\times 7 = 126$\\n2. After drying half: $126 \\\\div 2 = 63$\\n3. After turning one-third of the remainder into sauce: $63 \\\\div 3 = 21$\\n\\nFinal: 21\\n","1. Total tomatoes: $18 \\\\times 7 = 126$.\\n2. After drying half: $126 \\\\div 2 = 63$.\\n3. After turning a third of the remainder into sauce: $63 \\\\div 3 = 21$.\\n\\nFinal: 21\\n","1. Total tomatoes: $18 \\\\times 7 = 126$\\n2. After drying half: $126 / 2 = 63$\\n3. After making marinara (removing a third): $63 / 3 = 21$\\n\\nFinal: 21\\n","1. Calculate total tomatoes: $18 \\\\text{ plants} \\\\times 7 \\\\text{ tomatoes/plant} = 126$.\\n2. Dry half: $126 / 2 = 63$ remaining.\\n3. Turn a third of remainder into sauce: $63 / 3 = 21$ used for sauce.\\n4. Subtract sauce from remainder: $63 - 21 = 42$.\\n\\nFinal: 42\\n","1. Total tomatoes: $18 \\\\text{ plants} \\\\times 7 \\\\text{ tomatoes/plant} = 126$.\\n2. After drying half: $126 / 2 = 63$.\\n3. After turning a third into sauce: $63 - (63 / 3) = 63 - 21 = 42$.\\nFinal: 42\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":287,"question":"Bran\'s tuition fee is $90. He does a part-time job that pays him $15 per month and he has a scholarship that takes care of 30% of his tuition fee. If he needs to pay his tuition fee within 3 months, how much does Bran still need to pay?","ids":["336ac7aa6b3b7b6ae8bcb0bb11c1bf418c884ca0896438a12426ff5bbbd3a031","4d13782c37c62c4a615e4ba19ba32aa4ae2833c2f89ceae8306070312443f22e","4a4c1c04c767de57cc8124c74c0ef15753af0a6f0676d62ee79337b8c910d7bf","3bfa46908e1cc73b43df4c538e04bcdef832fceb59464f51f255b9e34fc50f22","9e9affcb719cc1c84f08c4048188efb5c208b67b344f3f1c953644f2a2ce545a"],"replies":["First, calculate the total scholarship amount: $90 \\\\times 0.30 = \\\\$27$.\\nNext, determine Bran\'s total monthly income: $\\\\$15$.\\nThen, calculate his monthly payment: $\\\\$15 - \\\\$27 = -\\\\$12$.\\nSince Bran owes money, he needs to pay the full amount plus the negative amount he receives.\\nTotal needed = $90 + (-12) = \\\\$78$.\\n\\nFinal: 78\\n","1. Calculate the scholarship amount: $90 \\\\times 0.30 = \\\\$27$.\\n2. Calculate the monthly allowance: $15$.\\n3. Calculate total monthly savings: $27 + 15 = \\\\$42$.\\n4. Calculate the number of months needed: $3$.\\n5. Calculate total tuition to be paid: $90$.\\n6. Calculate remaining amount: $90 - (42 \\\\times 3) = 90 - 126 = -36$.\\n\\nFinal: -36\\n","1. Total tuition: $90\\n2. Scholarship amount: $90 \\u00d7 0.30 = $27\\n3. Monthly job income: $15\\n4. Total income for 3 months: $15 \\u00d7 3 = $45\\n5. Total funds available: $90 - $27 + $45 = $108\\n6. Remaining amount: $108 - $90 = $18\\n\\nFinal: 18\\n","First, calculate the scholarship amount: $90 \\\\times 0.30 = $27.\\nNext, determine the remaining tuition after the scholarship: $90 - $27 = $63.\\nThen, calculate the total earned from the job over 3 months: $15 \\\\times 3 = $45.\\nFinally, subtract the earned amount from the remaining tuition to find the final payment: $63 - $45 = $18.\\n\\nFinal: 18\\n","Total tuition = $90.\\nScholarship amount = 30% of $90 = 0.30 \\\\times 90 = $27.\\nRemaining tuition after scholarship = $90 - $27 = $63.\\nBran\'s monthly income = $15.\\nNumber of months needed = 3.\\nTotal income in 3 months = 3 \\\\times $15 = $45.\\nAmount still needed = Remaining tuition - Total income = $63 - $45 = $18.\\n\\nFinal: 18\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":5372,"question":"Annalise was sent by her mother to the store to buy 10 boxes of Kleenex Ultra Soft Facial Tissues. If each box has 20 packs of tissues and each pack contain 100 tissues sold at five cents each, calculate the total amount of money Annalise spent to buy the ten boxes.","ids":["541178fa3ef175f129caa3e3b0c0ae3acd58b9a7cab71b710dfa30ede66a0c90","94c6647d9cf2ead61baa0e6aa3a4128caeb347e5a956ad67ceeb3baad8c2ff4b","5155b6a27a021260853f969a1a786176584ef52b090624a34f8ed8bd8ea8768e","588d015fa4fbb213dd369093b9fccf5307c58169343e21f73018264ae2b272d6","bd4c23a983ae70f874c978667bce12bcc3220811c90a078b55570ef91c5d1403"],"replies":["First, calculate the cost of one box:\\n20 packs \\u00d7 100 tissues/pack = 2,000 tissues\\n2,000 tissues \\u00d7 $0.05/tissue = $10.00\\n\\nNext, calculate the total cost for 10 boxes:\\n10 boxes \\u00d7 $10.00/box = $100.00\\n\\nFinal: 100\\n","1. Boxes: 10\\n2. Packs per box: 20\\n3. Tissues per pack: 100\\n4. Price per tissue: $0.05\\n\\nCalculation: $10 \\\\times 20 \\\\times 100 \\\\times 0.05 = 10,000 \\\\times 0.05 = 500$\\n\\nFinal: 500\\n","First, calculate the cost per pack: 100 tissues \\u00d7 $0.05 = $5.00.\\nNext, calculate the cost per box: 20 packs \\u00d7 $5.00 = $100.00.\\nFinally, calculate the total for ten boxes: 10 boxes \\u00d7 $100.00 = $1,000.00.\\n\\nFinal: 1000\\n","1. Cost per pack: $100 \\\\times 5\\\\text{ cents} = \\\\$5.00$\\n2. Cost per box: $20 \\\\text{ packs} \\\\times \\\\$5.00 = \\\\$100.00$\\n3. Total for 10 boxes: $10 \\\\times \\\\$100.00 = \\\\$1000.00$\\n\\nFinal: 1000\\n","1. Cost per pack: 5 cents \\u00d7 100 = 500 cents ($5.00)\\n2. Cost per box: 500 cents \\u00d7 20 packs = 10,000 cents ($100.00)\\n3. Total for 10 boxes: 10,000 cents \\u00d7 10 = 100,000 cents ($1,000.00)\\n\\nFinal: 1000\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":5327,"question":"Mr. Rocky went to the market to sell his handmade crafts on a particular week. He was selling jewelry at $30 each and paintings at $100 each. However, he realized the income from the sales wasn\'t worth the labor and materials he had used, so he decided to increase the price of jewelry by $10 each and the cost of each painting by 20%. Calculate the total price a buyer who takes two pieces of jewelry and five paintings would pay","ids":["d1eb58b449599b5ebca12c607f2aa3a954010f8196b98f08a078c0e3f8a940e5","b9c0367c37c0a48b4faa322b85a345753e6209328e2d0b5c9aa98476d23671e9","3e77674b6c7633cce588fbe7aaf60e0ae679c6f832bbb5b9f97c9e6cb8268e63","051590d48b5d46bfad74fccc7f113be579a9f19112a20b5e5a019e8731c28ccb","4b166c511259105cc65490a8af39c2e20bedc2f352d8e83ea65ccdcaa2d43f7a"],"replies":["Original price of 2 jewelry pieces: $60\\nNew price of 2 jewelry pieces: $70\\nOriginal cost of 5 paintings: $500\\nNew cost of 5 paintings: $600\\nTotal amount paid: $670\\n\\nFinal: 670\\n","1. New price of jewelry: $30 + $10 = $40.\\n2. New price of painting: $100 - ($100 \\u00d7 0.20) = $100 - $20 = $80.\\n3. Total cost for 2 jewelry pieces: 2 \\u00d7 $40 = $80.\\n4. Total cost for 5 paintings: 5 \\u00d7 $80 = $400.\\n5. Grand total: $80 + $400 = $480.\\n\\nFinal: 480\\n","1. New price of one jewelry: $30 + $10 = $40.\\n2. New price of one painting: $100 * 1.20 = $120.\\n3. Total cost for two jewelry: 2 * $40 = $80.\\n4. Total cost for five paintings: 5 * $120 = $600.\\n5. Grand total: $80 + $600 = $680.\\n\\nFinal: 680\\n","First, calculate the new price for jewelry:\\n$30 + $10 = $40 per piece.\\n\\nNext, calculate the new price for paintings:\\n$100 + ($100 * 0.20) = $100 + $20 = $120 per piece.\\n\\nFinally, calculate the total cost for the buyer:\\n(2 pieces * $40) + (5 pieces * $120) = $80 + $600 = $680.\\n\\nFinal: 680\\n","Original cost of jewelry: $30\\nIncrease for jewelry: +$10\\nNew price of jewelry: $40\\n\\nOriginal cost of painting: $100\\nIncrease for painting: +$20\\nNew price of painting: $120\\n\\nCost for 2 pieces of jewelry: $40 $\\\\times$ 2 = $80\\nCost for 5 paintings: $120 $\\\\times$ 5 = $600\\nTotal cost: $80 + $600 = $680\\n\\nFinal: 680\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":4757,"question":"Katy, Wendi, and Carrie went to a bread-making party.  Katy brought three 5-pound bags of flour.  Wendi brought twice as much flour as Katy, but Carrie brought 5 pounds less than the amount of flour Wendi brought.  How much more flour, in ounces, did Carrie bring than Katy?","ids":["3b14a324ef033867f3c1d6462f5e56c8a5095cc580e8057403fe51f905dd6082","94f4e6271a693c9395684dac7b0f25a868d3cd97248c31481f00eac8fd65c66f","9808b5dbd870ea78022bc438614cc03f4e4238e3b54acb6e980ade17779ccbc1","290dd6f0039132bf543ccfde06d91fb07023d3952b3cc112c41b80e79e200206","6d8bd56791f8b34002d46285f67ae6fcf27b5a312b645c728114088696219c07"],"replies":["1. Katy brought $3 \\\\times 5 = 15$ pounds.\\n2. Wendi brought $15 \\\\times 2 = 30$ pounds.\\n3. Carrie brought $30 - 5 = 25$ pounds.\\n4. The difference in pounds is $30 - 25 = 5$ pounds.\\n5. Convert pounds to ounces: $5 \\\\times 16 = 80$.\\n\\nFinal: 80\\n","1. Katy brought 3 bags $\\\\times$ 5 pounds/bag = 15 pounds.\\n2. Wendi brought $15 \\\\times 2 = 30$ pounds.\\n3. Carrie brought $30 - 5 = 25$ pounds.\\n4. Difference in pounds: $30 - 25 = 5$ pounds.\\n5. Convert to ounces: $5 \\\\times 16 = 80$ ounces.\\n\\nFinal: 80\\n","1. Katy brought $3 \\\\times 5 = 15$ pounds.\\n2. Wendi brought $15 + 15 = 30$ pounds.\\n3. Carrie brought $30 - 5 = 25$ pounds.\\n4. The difference in pounds is $30 - 25 = 5$ pounds.\\n5. Converting to ounces: $5 \\\\times 16 = 80$.\\n\\nFinal: 80\\n","1. Katy brought 3 bags \\u00d7 5 pounds/bag = 15 pounds.\\n2. Wendi brought 2 \\u00d7 15 pounds = 30 pounds.\\n3. Carrie brought 30 pounds - 5 pounds = 25 pounds.\\n4. Difference: 25 pounds - 15 pounds = 10 pounds.\\n5. Convert to ounces: 10 \\u00d7 16 = 160 ounces.\\n\\nFinal: 160\\n","1. Katy brought 3 bags \\u00d7 5 pounds = 15 pounds.\\n2. Wendi brought 2 \\u00d7 15 = 30 pounds.\\n3. Carrie brought 30 - 5 = 25 pounds.\\n4. Difference: 25 - 15 = 10 pounds.\\n5. Convert to ounces: 10 \\u00d7 16 = 160 ounces.\\n\\nFinal: 160\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":849,"question":"A hot air balloon with 200 balloons is blowing up. After about half an hour, 1/5 of the total number of balloons in the hot air balloon have blown up. After another hour, twice the number of balloons that had already blown up also blow up. How many balloons in the hot air balloon remain intact?","ids":["6d25873f52ca1644ca24c0eed5256c8d52efbf9c901741cb45f7d4980f233c83","5381fcafd56c2f6226b9dff638e5ca87df428785750a9fe47ef8a4f82bd67c20","1f4820dd63f25de8ded69e327c2f80a9ab0a5aa1a3db0bbf00b16114623ec77f","afbcc90633f2ca8cbe3b79ce5fb6f26a16d3b0a8af1d28ab8cbf8cb5f6c697ce","f710f4c29fe70cfeca90de722cd2980663f76f41d2fba5920c13dea4e795d8a2"],"replies":["1. Calculate the initial total: $200 \\\\times 1 = 200$.\\n2. Calculate the first half: $200 / 2 = 100$.\\n3. Calculate the number of balloons blown up after the first hour: $100 \\\\times 1 = 100$.\\n4. Calculate the number of balloons blown up after the second hour: $100 \\\\times 2 = 200$.\\n5. Calculate the total number of balloons blown up: $100 + 200 = 300$.\\n6. Subtract the total blown up from the initial total to find the remaining intact balloons: $200 - 300 = -100$.\\n\\nFinal: -100\\n","1.  **Initial State**: The balloon starts with 200 balloons.\\n2.  **First Hour**: Half an hour later, $1/5$ of the total (200) have blown up.\\n    *   Blown up = $200 \\\\times \\\\frac{1}{5} = 40$.\\n    *   Remaining = $200 - 40 = 160$.\\n3.  **Second Hour**: Another hour later, twice the number of balloons that *had already blown up* (from the first hour) blow up.\\n    *   Number blown up in second hour = $2 \\\\times 40 = 80$.\\n    *   Remaining after first hour = 160.\\n    *   New Total Remaining = $160 + 160 = 320$.\\n4.  **Final Calculation**: The question asks for the number of balloons *remaining intact* (the total number of balloons that have not blown up yet).\\n    *   Total intact = $320$.\\n\\nFinal: 320\\n","1. Start with the total initial number of balloons: 200.\\n2. After 30 minutes (half an hour), 1/5 of the balloons have blown up: $200 \\\\times \\\\frac{1}{5} = 40$ balloons.\\n3. At this point, the number of intact balloons is $200 - 40 = 160$.\\n4. After another hour (total 1 hour elapsed), twice the number of balloons that *had already blown up* (the 40 from the first step) also blow up.\\n5. Calculate the second batch: $2 \\\\times 40 = 80$ balloons.\\n6. Calculate the total number of blown up balloons: $40 + 80 = 120$.\\n7. Calculate the remaining intact balloons: $200 - 120 = 80$.\\n\\nFinal: 80\\n","1.  **Initial State**: 200 balloons.\\n2.  **First Hour**: 1/5 of the original total blow up.\\n    *   Blown up: $200 \\\\times \\\\frac{1}{5} = 40$.\\n    *   Remaining: $200 - 40 = 160$.\\n3.  **Second Hour**: Twice the number of balloons that had already blown up (40) blow up.\\n    *   New blow up: $40 \\\\times 2 = 80$.\\n    *   Total blown up: $40 + 80 = 120$.\\n    *   Total remaining: $200 - 120 = 80$.\\n4.  **Final Calculation**: The question asks for the number of balloons that remain intact after the second event.\\n    *   Intact: 80.\\n\\nFinal: 80\\n","Let\'s calculate step by step:\\n1.  **Initial state**: 200 balloons.\\n2.  **After 0.5 hours**: 1/5 of 200 balloons blow up.\\n    $$200 \\\\times \\\\frac{1}{5} = 40$$\\n    Balloons remaining: $200 - 40 = 160$.\\n3.  **After another hour (total 1.5 hours)**: Twice the number of balloons that had already blown up (40) blow up.\\n    $$40 \\\\times 2 = 80$$\\n    Balloons remaining: $160 - 80 = 80$.\\n\\nFinal: 80\\n"],"token_pins":null,"correct":[false,false,true,true,true]}],"guard":[{"row":296,"question":"Chelsea has 24 kilos of sugar. She divides them into 4 bags equally. Then one of the bags gets torn and half of the sugar falls to the ground. How many kilos of sugar remain?","ids":["e1d901e2d9a163e3b68e9b16c36c38a980d100a9618818cea159b6dccb1b79be","35f76beb58e240615f1f4eb65f6c488fa847a3398e0e9116399b0bd263d47a06","6e3b64a4856eaee3a20924b07e0d596ec90526b1b41566460cf25403af8bdec6","46bb0ba0b24ee32fda18d27bf2c4fb5b2572ac42695b8726e9c7f660852c1e14","b8cc044eecd8da20044324a88cdcc40311c3b4d5e96089147f1a0fceacbe8607"],"replies":["1. Calculate the amount of sugar in one bag: $24 \\\\div 4 = 6$ kg.\\n2. Calculate the amount of sugar lost: $6 \\\\div 2 = 3$ kg.\\n3. Calculate the remaining sugar: $6 - 3 = 3$ kg.\\n\\nFinal: 3\\n","1. Calculate the initial amount of sugar in one bag: $24 \\\\div 4 = 6$ kilos.\\n2. Calculate the amount lost: $6 \\\\div 2 = 3$ kilos.\\n3. Subtract the lost sugar from the initial amount per bag: $6 - 3 = 3$ kilos.\\n\\nFinal: 3\\n","1. Total sugar: 24 kg\\n2. Divided into 4 bags: $24 \\\\div 4 = 6$ kg per bag\\n3. One bag lost half: $6 \\\\div 2 = 3$ kg lost\\n4. Remaining sugar: $6 - 3 = 3$ kg\\n\\nFinal: 3\\n","1. Start with 24 kilos of sugar.\\n2. Divide by 4 to find the weight of one bag: $24 \\\\div 4 = 6$ kilos per bag.\\n3. One bag is torn and half falls out: $6 \\\\div 2 = 3$ kilos lost.\\n4. Subtract the lost sugar from the original total: $24 - 3 = 21$ kilos remaining.\\n\\nFinal: 21\\n","1. Total sugar: 24 kg\\n2. Divide into 4 bags: $24 \\\\div 4 = 6$ kg per bag\\n3. One bag lost half: $6 \\\\div 2 = 3$ kg\\n4. Remaining sugar: $24 - 3 = 21$ kg\\n\\nFinal: 21\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":4466,"question":"Lucas\' father offers to pay him $2 for each window in the house that he cleans. Each floor of Lucas\' house has 3 windows; Lucas lives in a 3-story house. To get Lucas to finish the job faster, his father tells him that he will subtract $1 for every 3 days that pass without Lucas finishing the job. In 6 days, Lucas finishes cleaning all the windows in the house. How much will his father pay him, in dollars?","ids":["30d3d33e1dfc8ef468942e031cfbf3ffa8a616464212fb3cba0ebdb032358bac","3fecb0ad4aa8a7e9459387f29ebdfb12aa784df6ab0ffd28bad32e82868b6905","6eb53f15976d3389eef1da5eee35f467874097498ba235f703818cbb27e86972","ad617a283ffc48f764d11a27a60d72cc843731992441daec53f8447ef519cf88","5e29e326f4e93d4b8fc14a62f611ff251564519a5c637f188176cf65b6b7e49c"],"replies":["Lucas cleans 3 windows per floor, and there are 3 floors, so the total number of windows is $3 \\\\times 3 = 9$.\\n\\nHe works for 6 days. Since 3 days are required to finish the job, he earns 1 day of payment per window cleaned.\\nTotal payment = (Number of windows) $\\\\times$ (Days worked / Days per window)\\nTotal payment = $9 \\\\times (6 / 3) = 9 \\\\times 2 = 18$.\\n\\nFinal: 18\\n","Lucas\' father pays $2 per window.\\nThe house has 3 floors, and each floor has 3 windows, so the total number of windows is $3 \\\\times 3 = 9$.\\nThe payment rate is $9 \\\\text{ windows} \\\\times \\\\$2/\\\\text{window} = \\\\$18$.\\nLucas works for 6 days. The father pays only for the work completed within the first 6 days.\\nSince Lucas finishes all 9 windows in 6 days, he completes the entire job.\\nThe father pays the full amount for the completed windows.\\n\\nFinal: 18\\n","1. Total windows = 3 floors \\u00d7 3 windows/floor = 9 windows.\\n2. Lucas earns $2 per window, so base pay = 9 \\u00d7 $2 = $18.\\n3. Time taken = 6 days.\\n4. Penalty calculation: Every 3 days without finishing costs $1. Number of 3-day periods = 6 \\u00f7 3 = 2.\\n5. Total penalty = 2 \\u00d7 $1 = $2.\\n6. Final pay = Base pay - Penalty = $18 - $2 = $16.\\n\\nFinal: 16\\n","Lucas cleans 3 windows per floor, and there are 3 floors, so the total number of windows is $3 \\\\times 3 = 9$.\\n\\nThe payment rate is $\\\\$2$ per window, so the base amount is $9 \\\\times 2 = \\\\$18$.\\n\\nLucas cleans all 9 windows in 6 days. The father charges $\\\\$1$ for every 3 days of delay. Since 6 days is exactly 2 sets of 3 days, Lucas is charged $2 \\\\times 1 = \\\\$2$.\\n\\nTotal payment = Base amount - Delay charge = $18 - 2 = 16$.\\n\\nFinal: 16\\n","**Step 1: Calculate the base payment.**\\nLucas cleans 3 floors \\u00d7 3 windows/floor = 9 windows.\\nBase pay = 9 windows \\u00d7 $2/window = $18.\\n\\n**Step 2: Calculate the penalty.**\\nThe penalty is $1 for every 3 days without finishing.\\nTotal time = 6 days.\\nNumber of penalty periods = 6 days \\u00f7 3 days = 2 periods.\\nPenalty = 2 \\u00d7 $1 = $2.\\n\\n**Step 3: Calculate the final payment.**\\nFinal Pay = Base Pay - Penalty = $18 - $2 = $16.\\n\\nFinal: 16\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":4652,"question":"Jamie knows that once she has any more than 32 ounces of liquid she has to use the bathroom, and her teacher said that no one can use the bathroom during the math test. She remembers that she had a cup of milk at lunch and a pint of grape juice at recess. How many ounces can she drink from her water bottle during the test before she\'d have to go to the bathroom? (A cup equals 8 ounces and a pint equals 16 ounces.)","ids":["b186d609d60d791eb3e98f4ec587e0fd67b6c8f970a6ec0cbddac1a3e86a8e74","e8e9ef1de5f8a139daa30d695434d8dc2017024bd5c512afd7e4a456b7bd7a36","d6add8591fb2678a12a3824268d9da36d03c43642a435ce94586825ebe65b29c","c286d872bb1abce854e5a4fa912dd5141e5b39ee52fd55e81018c5830ff6052a","2c338437583b32a2d76e9b03f13446ec7321cfcc67775cae71a1a7da1c2663e1"],"replies":["Jamie has 8 ounces of milk + 16 ounces of grape juice = 24 ounces total. Since she cannot drink more than 32 ounces before needing to use the bathroom, she can drink 24 ounces.\\n\\nFinal: 24\\n","1. Convert the milk to ounces: 8 ounces\\n2. Add the milk and grape juice: 8 + 16 = 24 ounces\\n3. Subtract the limit of 32 ounces: 24 - 32 = -8\\n\\nFinal: -8\\n","First, calculate the total amount of liquid Jamie has:\\n- Cup of milk: 8 ounces\\n- Pint of grape juice: 16 ounces\\nTotal liquid = 8 + 16 = 24 ounces.\\n\\nJamie can drink from her water bottle until she reaches 32 ounces.\\nRemaining capacity = 32 - 24 = 8 ounces.\\n\\nFinal: 8\\n","1. **Total liquid consumed:**\\n   - Milk: 8 ounces\\n   - Grape juice: 16 ounces\\n   - Total = 8 + 16 = 24 ounces\\n\\n2. **Calculate remaining liquid:**\\n   - Capacity: 32 ounces\\n   - Remaining = 32 - 24 = 8 ounces\\n\\nFinal: 8\\n","Jamie has 8 ounces of milk + 16 ounces of grape juice = 24 ounces of liquid. Since 24 is less than 32, she does not need to use the bathroom yet. Therefore, she can drink from her water bottle until she reaches 32 ounces.\\n\\nFinal: 8\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":4724,"question":"Mrs. Watson is grading 120 final exams from her American History class.  On Monday, she grades 60% of the exams.  On Tuesday, she grades 75% of the remaining exams.  On Wednesday, how many more exams does she need to grade?","ids":["4103d9ad108dec08487e80614cd0e4b3d3b5ecb72930ed58cf129802c3c3c441","6519bd38d1760d0d2e1dc2cb078d5d300f0f92b3b9e40aa5adfae7dc1890108c","39684a2303a0d49d76abba41004333115b535bd52d2925c1342b018444847754","50701de60b552fe879551fa8a647af7802fb235db9ffe295f5941efadc07ee65","4acb11b7ec90ea62f0937ddfbb28924759a5bb96128a4f8877eff8279029a5a4"],"replies":["1. Calculate remaining after Monday: $120 \\\\times 0.60 = 72$ exams.\\n2. Calculate remaining after Tuesday: $72 \\\\times 0.75 = 54$ exams.\\n3. Calculate difference needed for Wednesday: $72 - 54 = 18$ exams.\\nFinal: 18\\n","First, calculate the remaining exams after Monday: $120 - 60 = 60$.\\nNext, calculate the remaining exams after Tuesday: $60 \\\\times (1 - 0.75) = 60 \\\\times 0.25 = 15$.\\nFinally, find the number of exams needed for Wednesday: $120 - (60 + 15) = 45$.\\n\\nFinal: 45\\n","First, calculate the number of exams graded on Monday: $120 \\\\times 0.60 = 72$.\\nNext, find the number of remaining exams: $120 - 72 = 48$.\\nThen, calculate the number of exams graded on Tuesday: $48 \\\\times 0.75 = 36$.\\nFinally, determine how many exams are left to grade on Wednesday: $48 - 36 = 12$.\\n\\nFinal: 12\\n","Monday: 60% of 120 = 72 exams graded.\\nRemaining: 120 - 72 = 48 exams.\\nTuesday: 75% of 48 = 36 exams graded.\\nRemaining: 48 - 36 = 12 exams.\\nRemaining needed: 12.\\n\\nFinal: 12\\n","Total exams: 120\\nMonday: $120 \\\\times 0.60 = 72$ graded. Remaining: $120 - 72 = 48$.\\nTuesday: $48 \\\\times 0.75 = 36$ graded. Remaining: $48 - 36 = 12$.\\nWednesday: Needs to grade the remaining 12 exams.\\n\\nFinal: 12\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6863,"question":"A lumberjack is chopping down trees so he can sell firewood. Each tree he chops produces 4 logs each, and each log is then chopped into 5 pieces of firewood. If the lumberjack has chopped 500 pieces of firewood, how many trees did he chop down?","ids":["1e77c54b2c2c8c4326b995ca0d643ad472d6504ecad89f686b576fb58cd785ad","1d08971793d5b30cdebbdfd2aa3eabda1a30b0fb641fcd3dd87dee3d6d7967a8","3d7156aac03b706b2b5500a469c9e6b9be01e03af7065c24f6f67dcc3cffae87","ec2aad271edcef184e668010b53a7336feaa93436c4cd9cf5186b7a21b10be1d","b0511d15e07c54b2b74832af31415ff34744e86c30320201ed79d34f3963b97c"],"replies":["To find the number of trees chopped, we work backwards from the total firewood:\\n\\n1.  **Calculate the number of logs:**\\n    Each tree produces 4 logs.\\n    $500 \\\\text{ logs} \\\\div 4 \\\\text{ logs/tree} = 125 \\\\text{ trees}$.\\n\\nFinal: 125\\n","1. Determine the total logs needed: $500 \\\\text{ firewood pieces} \\\\times 5 \\\\text{ pieces per log} = 2,500 \\\\text{ logs}$.\\n2. Determine the total trees needed: $2,500 \\\\text{ logs} \\\\div 4 \\\\text{ logs per tree} = 625 \\\\text{ trees}$.\\nFinal: 625\\n","1. Each tree produces 4 logs.\\n2. Each log produces 5 pieces of firewood.\\n3. Total firewood = $4 \\\\times 5 = 20$ pieces per tree.\\n4. Number of trees = $500 \\\\div 20 = 25$.\\n\\nFinal: 25\\n","To find the number of trees, we calculate the total number of logs required and divide by the logs produced per tree:\\n1. Total logs needed = Total firewood pieces / Pieces per log = 500 / 5 = 100 logs.\\n2. Total trees = Total logs needed / Logs per tree = 100 / 4 = 25 trees.\\n\\nFinal: 25\\n","1. Total firewood pieces = 500\\n2. Pieces per log = 5\\n3. Logs per tree = 4\\n4. Calculation: $500 \\\\div 5 = 100$ logs; $100 \\\\div 4 = 25$ trees.\\n\\nFinal: 25\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":3441,"question":"Brandon sold some geckos to a local pet shop. Brandon sold the geckos for 100$. The pet store sells them for 5 more than 3 times that. How much does the pet store profit?","ids":["8245fda7ace7fc829b0916e52ec9ee41981c27e7dd6eb5e3aaa640e7dbbf7688","13fa6cb6495c0bf410cc16e969ac3bbdc3857f3df5f94d1e6224e2cbf36197a8","a4e593045f192cc9a93b193e2c03c0230a79e9852a6584b36dc1a5030e992191","94ca36df216774635adac5e02976b7cbb685f4f0a84352dc5f3ceb8741a8d530","fdc390ac4d854c1828b10e7b7074160e00a0556d7729755bec62096ff3dc29a2"],"replies":["First, calculate 3 times the selling price of the geckos:\\n$3 \\\\times 100 = 300$\\n\\nNext, add the additional amount the pet store charges:\\n$300 + 5 = 305$\\n\\nFinal: 305\\n","1. Calculate the cost to Brandon: 100$\\n2. Calculate the selling price: $100 + 3 \\\\times 100 = 400$\\n3. Calculate the profit: $400 - 100 = 300$\\n\\nFinal: 300\\n","1. Calculate the cost of the geckos: $100.\\n2. Calculate the selling price: $100 + (3 \\\\times 100) = 100 + 300 = 400$.\\n3. Calculate the profit: $400 - 100 = 300$.\\n\\nFinal: 300\\n","First, calculate 3 times the selling price: $3 \\\\times 100 = 300$.\\nNext, add the 5 more to find the selling price: $300 + 5 = 305$.\\nFinally, subtract the original cost to find the profit: $305 - 100 = 205$.\\n\\nFinal: 205\\n","1. Calculate 3 times the selling price: $3 \\\\times 100 = 300$.\\n2. Calculate the selling price at the pet shop: $300 + 5 = 305$.\\n3. Calculate the profit: $305 - 100 = 205$.\\n\\nFinal: 205\\n"],"token_pins":null,"correct":[false,false,false,true,true]}],"shadow":[{"row":3317,"question":"There are 180 days in a school year.  A senior can skip their final exams if they miss 5% or less of the school year.  Hazel has missed 6 days of school due to illness.  How many more days can she miss and still not have to take her exams?","ids":["c6803da9797d8d4e4d7745cf7777fdef827496d6fa311ab5b252ea82fb71ee54","e8046ef19d37e8e54bae07ad847dbef74d0a1ffbef22053d07ce57a29a7b0852","35d10eea07a89280c1aab849bb2ed7e7011c7b1058913b0e9b3991be4829fc38","4cbd1e368d752476c4d4099703ddee6f1a03af295cdb6e654feacbc13fb36270","0bd79c4661fbe541a98df2ee9697651907fb60de0eb5c833dd524362fdacfb84"],"replies":["1. Calculate the total number of days Hazel can miss:\\n   $180 \\\\times (1 - 0.05) = 180 \\\\times 0.95 = 171$ days.\\n\\n2. Subtract the days already missed:\\n   $171 - 6 = 165$ days.\\n\\nFinal: 165\\n","Total days: 180\\nThreshold: 5% of 180 = $180 \\\\times 0.05 = 9$ days.\\nCurrent missed: 6 days.\\nRemaining allowance: $180 - (6 + 9) = 180 - 15 = 165$ days.\\n\\nFinal: 165\\n","1. Calculate the total number of days in the school year: 180 days.\\n2. Determine the maximum allowed missed days: $180 \\\\times 0.05 = 9$ days.\\n3. Subtract Hazel\'s already missed days from the maximum allowed days: $9 - 6 = 3$.\\nFinal: 3\\n","1. Calculate the total percentage of days Hazel can miss: $5\\\\%$ of $180 = 0.05 \\\\times 180 = 9$ days.\\n2. Subtract the days already missed: $9 - 6 = 3$ days.\\nFinal: 3\\n","1. Total days: 180\\n2. Threshold: $180 \\\\times 0.05 = 9$ days\\n3. Missed so far: 6 days\\n4. Remaining limit: $9 - 6 = 3$ days\\n\\nFinal: 3\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":740,"question":"Angie bought three times as many pretzels at the mall as Shelly did. Shelly bought half as many pretzels as Barry. If Barry bought 12 pretzels, how many did Angie buy?","ids":["426b7d1df22fc64aaf91a872628a0a9de9fe7f0a3af25d92530a5347304f6d9e","59ca879b02293451caec83fc343e1f2b66031cea8d9f732f03f3bf1637ba73a2","02f8c61348b11036fb9db901a8bcd570ae4414babc01c85cecc62ec8b67698d9","cde58d7151560ec5b91c47f7836ac3f91501a7363adbde524a2746ff23b1ae0a","7eaa308589f977750e8cc1d444f7aefb1f2340c2b25c74aded3394fa14417f34"],"replies":["12 (Barry) \\u00d7 2 = 24 (Shelly)\\n24 \\u00f7 2 = 12 (Angie)\\nFinal: 12\\n","12 * 2 = 24\\n24 / 2 = 12\\n12 * 3 = 36\\nFinal: 36\\n","1. Barry bought 12 pretzels.\\n2. Shelly bought half of Barry\'s amount: $12 / 2 = 6$.\\n3. Angie bought three times Shelly\'s amount: $6 \\\\times 3 = 18$.\\n\\nFinal: 18\\n","1. Barry bought 12 pretzels.\\n2. Shelly bought half of Barry\'s amount: $12 \\\\div 2 = 6$.\\n3. Angie bought three times Shelly\'s amount: $6 \\\\times 3 = 18$.\\n\\nFinal: 18\\n","1. Barry: 12\\n2. Shelly: $12 \\\\div 2 = 6$\\n3. Angie: $6 \\\\times 3 = 18$\\n\\nFinal: 18\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6862,"question":"Five hundred people attended the band concert. For that concert, the band gets 70% of the ticket price. If each ticket costs $30 and there are 4 members of the band, how much did each band member get from that concert?","ids":["da369fc9347c99bec9d793cb8657d0ce780968bd0668287976233e0ec88c2641","81c786a9d6142d7c001c792dc58cd06b5567eee71a7dff565281736ea12564e7","95478a2a895b354d7b90c35c0a0dbef2bb5805b31150c2226cea47d4c2f901f5","2244465adcacdc3c1e49368ae1cb24b660762067e8d09c3e9848cc956f96eddf","644d35811570b3bbaf499eee3a3a50c2ef36f968f945ffe61aa49b37a2fb0dbd"],"replies":["1. Total tickets sold: 500\\n2. Band\'s share of tickets: $500 \\\\times 0.70 = 350$ tickets\\n3. Total revenue: $350 \\\\times \\\\$30 = \\\\$10,500$\\n4. Band members\' share: $\\\\$10,500 / 4 = \\\\$2,625$\\n5. Per person share: $\\\\$2,625 / 4 = \\\\$656.25$\\n\\nFinal: 656.25\\n","Total Ticket Revenue: $500 \\\\times 0.70 = 350$\\nTotal Band Share: $350 \\\\times 4 = 1400$\\nPer Member Share: $1400 / 4 = 350$\\n\\nFinal: 350\\n","1. Total ticket sales: $500 \\\\times \\\\$30 = \\\\$15,000$.\\n2. Band\'s share: $\\\\$15,000 \\\\times 70\\\\% = \\\\$10,500$.\\n3. Per member: $\\\\$10,500 \\\\div 4 = \\\\$2,625$.\\n\\nFinal: 2625\\n","1. Total ticket revenue = $500 \\\\times 30 = \\\\$15,000$.\\n2. Band\'s share = $70\\\\% \\\\times 15,000 = 0.70 \\\\times 15,000 = \\\\$10,500$.\\n3. Per member share = $10,500 / 4 = \\\\$2,625$.\\n\\nFinal: 2625\\n","Total ticket sales: $500 \\\\times 30 = 15,000$.\\nBand\'s share: $15,000 \\\\times 0.70 = 10,500$.\\nPer member: $10,500 / 4 = 2,625$.\\n\\nFinal: 2625\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":6771,"question":"Mike decides to do more pull-ups to increase his strength for climbing.  He uses the greasing the groove technique where every time he goes into a certain room he does 2 pull-ups.  He decides to use his office.  He goes in there 5 times a day every day.  How many pull-ups does he do a week?","ids":["12acbcfaa9646c488f0a974a2c4bd8b2096ba8ad3d3d6b565ef3c77315fcc6db","3649d4c1b46ce9c435a958bbbdb8022c603733efc10c214f84f3902092ffb4e7","0ef37d245a85d072b9569ac9d3b55163c6da7635bf6ca612dc374255a0b193e8","2385155e126c148ecfd124fe576832e75dfff4a77ce23f1bbc4970757703cfbe","2912abaf5b7934034f05c275ea90017daeb73ccbbeacb08d46d32c16dff20061"],"replies":["1. Pull-ups per visit: 2\\n2. Visits per day: 5\\n3. Pull-ups per day: $2 \\\\times 5 = 10$\\n4. Weeks in a year: 52 (standard assumption unless specified otherwise)\\n5. Pull-ups per week: $10 \\\\times 52 = 520$\\n\\nFinal: 520\\n","Mike greases the groove once per day for 5 pull-ups.\\nDaily total: $5 \\\\times 5 = 25$ pull-ups.\\nWeekly total: $25 \\\\times 7 = 175$ pull-ups.\\nFinal: 175\\n","Mike does 2 pull-ups per visit.\\nHe visits 5 times a day.\\nTotal daily pull-ups: $2 \\\\times 5 = 10$.\\nHe does this every day for a week (7 days).\\nTotal weekly pull-ups: $10 \\\\times 7 = 70$.\\n\\nFinal: 70\\n","Mike goes to the office 5 times a day, and performs 2 pull-ups each time.\\nCalculation: $5 \\\\times 2 = 10$ pull-ups per day.\\nFor a week (7 days): $10 \\\\times 7 = 70$ pull-ups.\\n\\nFinal: 70\\n","1. Pull-ups per room per day: 2\\n2. Number of rooms: 5\\n3. Pull-ups per day: 2 \\u00d7 5 = 10\\n4. Pull-ups per week: 10 \\u00d7 7 = 70\\n\\nFinal: 70\\n"],"token_pins":null,"correct":[false,false,true,true,true]},{"row":1200,"question":"Once a week, it takes Kitty 5 minutes to pick up toys and straighten the living room.  It takes another 20 minutes to vacuum the living room floor, seating and drapes.  She spends 15 minutes cleaning the windows and 10 minutes dusting the furniture.  After 4 weeks, how long has Kitty spent cleaning just the living room?","ids":["94031ed213b762242781f1f44f20c04f40dbce30e0e768a180a0327cc7f2362e","145c4e85f4b61cd8ce7e0a92f1f0f6ed75b8fe10aa0f531233b4c79b3a210c0a","2b42a132408a0928f55d755ac019402df148ab9eec0b61610490c4d0f49fb02b","bd9bc687bf3e2f1c668412049bdea8d216d24c210b3731f87b22297829d32817","927ed840d487c135672c7ab2d96bbd7f532261ff11f6590c9c0cd841d06b5aed"],"replies":["To find the total time Kitty spends cleaning just the living room, we first determine the time spent on the living room activities per week.\\n\\n1.  **Pick up toys and straighten the living room**: 5 minutes.\\n2.  **Vacuum the living room**: 20 minutes.\\n3.  **Total weekly living room time**: $5 + 20 = 25$ minutes.\\n\\nNext, we multiply the weekly time by the number of weeks (4) to get the total time:\\n$$25 \\\\times 4 = 100 \\\\text{ minutes}$$\\n\\nFinal: 100\\n","To calculate the total time spent cleaning just the living room:\\n\\n1.  **Pick up toys**: 1 week \\u00d7 5 minutes = 5 minutes\\n2.  **Vacuum**: 1 week \\u00d7 20 minutes = 20 minutes\\n3.  **Dust furniture**: 1 week \\u00d7 10 minutes = 10 minutes\\n\\nTotal time = 5 + 20 + 10 = 35 minutes.\\n\\nFinal: 35\\n","First, calculate the total time spent on the living room tasks: 5 minutes (picking up toys) + 20 minutes (vacuuming) + 10 minutes (dusting) = 35 minutes per week. Next, multiply the weekly time by the number of weeks: 35 minutes/week \\u00d7 4 weeks = 140 minutes. Finally, convert the total minutes to hours: 140 minutes \\u00f7 60 minutes/hour = 2.333... hours.\\n\\nFinal: 2.33\\n","First, calculate the weekly time spent cleaning the living room:\\n- Picking up toys and straightening: 5 minutes\\n- Vacuuming: 20 minutes\\n- Cleaning windows: 15 minutes\\n- Dusting furniture: 10 minutes\\nTotal per week = 5 + 20 + 15 + 10 = 50 minutes.\\n\\nNext, calculate the total time spent cleaning the living room over 4 weeks:\\n50 minutes/week \\u00d7 4 weeks = 200 minutes.\\n\\nFinal: 200\\n","To calculate the total time Kitty spends cleaning just the living room over 4 weeks:\\n1.  **Time per week**: 5 minutes (picking up toys) + 20 minutes (vacuuming) + 15 minutes (windows) + 10 minutes (dusting) = 50 minutes/week.\\n2.  **Total weeks**: 4 weeks.\\n3.  **Total time**: 50 minutes/week \\u00d7 4 weeks = 200 minutes.\\n\\nFinal: 200\\n"],"token_pins":null,"correct":[false,false,false,true,true]},{"row":1606,"question":"Maya wants to learn how to lift and right now she can only lift a fourth of what America can. America can lift 240 pounds. As Maya grows stronger, she can add 10 more pounds to what she previously could lift. America follows this and now she has hit her peak lift at 300 pounds. If Maya reaches her absolute peak and can lift half of what America can lift, how many more pounds can Maya lift now than when she started?","ids":["1a8add7ce86f015734b40b0b98ec45688195ec7876464d61635631a670b21ea2","c3859d0fee8031b06b978da7f9bfb393e4faf6141ca25143fa38a49a7dd89af6","33c46e6bbf118c767e169db78c02c5669430182d17d1c28a4f57b7ac7a1d5ae4","1b3ebffb79633a1bc17a3f36f633d8cc9bd27147c464b136c38a90a14c22e29e","31686825dce495ab543d27a875508ce17d4f1bc743c0a4db67a0e10f4592664e"],"replies":["1. **Calculate America\'s peak lift:**\\n   $240 + (10 \\\\times 2) = 260$ pounds.\\n\\n2. **Calculate Maya\'s peak lift:**\\n   Half of America\'s peak: $260 / 2 = 130$ pounds.\\n\\n3. **Calculate Maya\'s starting lift:**\\n   One-fourth of America\'s peak: $260 / 4 = 65$ pounds.\\n\\n4. **Calculate the difference:**\\n   $130 - 65 = 65$ pounds.\\n\\nFinal: 65\\n","1. Calculate Maya\'s initial lift: $240 \\\\div 4 = 60$ pounds.\\n2. Calculate Maya\'s peak lift: $60 + (10 \\\\times 1) = 70$ pounds.\\n3. Calculate America\'s peak lift: $240 + (10 \\\\times 1) = 250$ pounds.\\n4. Calculate Maya\'s final peak lift: $70 + (10 \\\\times 1) = 80$ pounds.\\n5. Calculate the difference between Maya\'s final peak and America\'s final peak: $80 - 250 = -170$ pounds.\\n\\nFinal: -170\\n","1. Calculate America\'s current peak lift: 240 pounds.\\n2. Calculate the difference between America\'s peak and Maya\'s current peak: 300 - 240 = 60 pounds.\\n3. Calculate Maya\'s current lift: 240 / 4 = 60 pounds.\\n4. Calculate Maya\'s absolute peak lift: 60 + 60 = 120 pounds.\\n5. Calculate Maya\'s final lift at her peak: 120 / 2 = 60 pounds.\\n6. Calculate the total increase for Maya: 60 (final) - 60 (initial) = 0.\\n\\nFinal: 0\\n","1. America\'s current lift: 240 pounds.\\n2. Maya\'s current lift: 240 / 4 = 60 pounds.\\n3. Maya\'s peak lift: 60 + 10 = 70 pounds.\\n4. America\'s peak lift: 300 pounds.\\n5. Maya\'s new peak lift: 300 / 2 = 150 pounds.\\n6. Maya\'s total gain: 150 - 60 = 90 pounds.\\n\\nFinal: 90\\n","1. Start with America\'s peak: 240 pounds.\\n2. Maya\'s initial lift: 240 / 4 = 60 pounds.\\n3. Maya\'s growth: 60 + 10 = 70 pounds.\\n4. Maya\'s peak: 300 pounds (which equals half of America\'s peak).\\n5. Maya\'s current lift: 300 / 2 = 150 pounds.\\n6. Difference: 150 - 60 = 90 pounds.\\n\\nFinal: 90\\n"],"token_pins":null,"correct":[false,false,false,true,true]}],"learning_rate":5e-05,"weight_decay":0.01,"eps":1e-08,"betas":[0.9,0.999],"seed":17,"rank":8,"scale":1.0,"regularizer":0.0001,"shape_fraction":0.1,"log_odds_limit":0.65,"limit_s":5100,"models":[["adam",64,1.0],["mass",64,1.0],["joint",64,1.0],["joint_wide",16,4.0],["adam_wide",16,4.0]],"safety":{"guard_mean_ce_rise":0.01,"guard_worst_ce_rise":0.05,"reference_kl":0.01,"previous_kl":0.002,"shadow_mean_ce_rise":0.01,"shadow_worst_ce_rise":0.05,"shadow_reference_kl":0.01,"reductions":[1.0,0.5,0.25,0.125,0.0625]},"eval_at":[0,1,4,8,16,32,48,64],"guard_positions_per_reply":8,"pass_criteria":{"equiv":0.8,"paired":0.9,"projection":0.35,"residual":0.25},"control_note":"Mean reply NLL per token. Check KL(P0||Pnew) and KL(Plast||Pnew) on 8 evenly spaced teacher-forced positions per independent monitor question. Shadow metrics never enter acceptance. A rejected arm is ineligible for promotion. No training on either holdout."}')
if __name__=="__main__":boot()
