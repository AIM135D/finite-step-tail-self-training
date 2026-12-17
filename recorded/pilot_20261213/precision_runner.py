def run(model,seq):
    # Keep complete FP32 checkpoint and masters in host memory. Gradients are BF16 per sequence and summed in FP32.
    from model import TokenLogLikelihood
    orig=[p.detach().clone() for p in model.parameters()]
    model.to(dtype=torch.bfloat16,device='cuda')
    weights=list(model.parameters())
    accum=[torch.zeros_like(p,dtype=torch.float32) for p in weights]
    def score(pair):
        pre,reply,_=pair
        inputs=torch.tensor([pre+reply[:-1]],device='cuda')
        label=torch.tensor(reply,device='cuda').view(-1,1)
        hidden=model.model(input_ids=inputs,use_cache=False,return_dict=True).last_hidden_state[0,len(pre)-1:]
        require(len(hidden)==len(reply),'off by one')
        return torch.stack([TokenLogLikelihood.apply(model.lm_head(hidden[k:k+32]),label[k:k+32]) for k in range(0,len(reply),32)]).sum()
    banks=seq['banks']
    @torch.no_grad()
    def full():return np.array([[float(score(pair)) for pair in bank] for bank in banks])
    with torch.no_grad():
        for p,x in zip(weights,orig):p.copy_(x)
    z0=full()
    require(np.isfinite(z0).all(),'initial nonfinite')
    for arm in cfg['arms']:
        master=[x.clone() for x in orig]
        with torch.no_grad():
            for p,x in zip(weights,master):p.copy_(x)
        raw=full()
        require(np.array_equal(raw,z0),'reset mismatch')
        target=np.exp(cfg['targets'][arm])
        for k in range(cfg['steps']+1):
            deadline()
            z=np.array(cfg['a0'])+(raw-z0)
            lp=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
            require(np.isfinite(z).all(),'nonfinite')
            emit('step',arm=arm,step=k,raw=raw.tolist(),z=z.tolist(),loss=float(-(lp@target).mean()),peak_reserved_gib=checkmem())
            if k==cfg['steps']:break
            residual=(np.exp(lp)-target)/len(banks)
            for g in accum:g.zero_()
            for i,bank in enumerate(banks):
                for j,pair in enumerate(bank):
                    val=score(pair)
                    require(abs(float(val.detach())-raw[i,j])<1e-6,'replay discrepancy')
                    val.backward(val.new_tensor(float(residual[i,j])))
                    with torch.no_grad():
                        for g,p in zip(accum,weights):
                            require(p.grad is not None,'missing gradient')
                            g.add_(p.grad);p.grad=None
                checkmem()
            with torch.no_grad():
                for x,p,g in zip(master,weights,accum):
                    x.add_(g.cpu(),alpha=-cfg['sgd']);p.copy_(x)
            raw=full()
        del master
