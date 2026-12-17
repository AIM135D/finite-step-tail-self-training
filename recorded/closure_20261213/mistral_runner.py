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
