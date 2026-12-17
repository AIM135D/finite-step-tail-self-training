def run(model,seq):
    """Raw, synchronized optimizer timing. Single aggregate CE backward per five-response problem."""
    from model import LowRankLinear,LORA_SUFFIXES,TokenLogLikelihood
    from torch.utils.checkpoint import checkpoint
    model.requires_grad_(False).to('cuda')
    mods=[]
    for i in range(28):
        for sub in LORA_SUFFIXES:
            name=f'model.layers.{i}.{sub}'
            path,attr=name.rsplit('.',1)
            parent=model.get_submodule(path)
            a=LowRankLinear(getattr(parent,attr),name,cfg['seed'])
            setattr(parent,attr,a);mods.append(a)
    def ck(fn):
        def call(*a,**kw):
            return checkpoint(fn,*a,use_reentrant=False,preserve_rng_state=False,**kw) if torch.is_grad_enabled() else fn(*a,**kw)
        return call
    for lyr in model.model.layers:lyr.forward=ck(lyr.forward)
    params=[p for m in mods for p in (m.a,m.b)]
    require(sum(p.numel() for p in params)==9232384,'unexpected rank')
    orig=[p.detach().clone() for p in params]
    def pack(row):
        w=max(len(pre)+len(ans)-1 for pre,ans,_ in row)
        ids=torch.zeros(5,w,dtype=torch.long,device='cuda')
        mask=torch.zeros_like(ids);index=[];label=[];lens=[]
        for i,(pre,ans,_) in enumerate(row):
            a=pre+ans[:-1];ids[i,:len(a)]=torch.tensor(a,device='cuda');mask[i,:len(a)]=1
            index+=list(range(i*w+len(pre)-1,i*w+len(a)));label+=ans;lens.append(len(ans))
        return ids,mask,torch.tensor(index,device='cuda'),torch.tensor(label,device='cuda'),lens
    batches=list(map(pack,seq['banks']))
    def scores(b):
        ids,mask,index,label,lens=b
        hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
        h=hidden.flatten(0,1).index_select(0,index)
        # Same fixed-vocabulary loss as the production scorer. Compute just the aggregate gradient.
        ret=[];off=0
        for size in lens:
            vs=[]
            for start in range(off,off+size,128):
                end=min(off+size,start+128)
                vs.append(TokenLogLikelihood.apply(model.lm_head(h[start:end]),label[start:end,None]))
            ret.append(torch.stack(vs).sum());off+=size
        return torch.stack(ret)
    a0=torch.tensor(cfg['a0'],device='cuda',dtype=torch.float64)
    targets={a:torch.tensor(cfg['targets'][a],device='cuda',dtype=torch.float64).exp() for a in cfg['arms']}
    with torch.no_grad():start=[scores(b) for b in batches]
    def reset():
        with torch.no_grad():
            for p,t in zip(params,orig):p.copy_(t)
        return torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['betas']),eps=cfg['eps'],foreach=True)
    def train(optim,q):
        optim.zero_grad(set_to_none=True)
        for b,v in zip(batches,start):
            loss=-(torch.log_softmax(scores(b)-v+a0,dim=0)*q).sum()/6
            loss.backward()
        optim.step()
    opt=reset()
    for _ in range(2):train(opt,targets[cfg['arms'][0]])
    torch.cuda.synchronize()
    checkmem();del opt
    emit('warmup',steps=2,raw=torch.stack(start).tolist())
    for arm in cfg['arms']:
        opt=reset();q=targets[arm]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for step in range(64):
            deadline()
            train(opt,q)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-begin
        peak=checkmem()
        with torch.no_grad():final=torch.stack([scores(b) for b in batches])
        require(torch.isfinite(final).all().item(),'nonfinite')
        emit('benchmark',steps=64,arm=arm,wall_seconds=elapsed,peak_reserved_gib=peak,endpoint_outside_timer=final.tolist())
        del opt
