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

cfg=json.loads('{"model":"F:/Projects/RSI_Expansion_QwenMath_15B_aafeb0f_recovered","checkpoint":{"config.json":"a48e6ab280ad87a25f06da604d486aa819b9c1bc467dae7c25fe5d05c57f5511","generation_config.json":"6cdbb935125f725b568855b396e182b00c9c736fdfab1ef3970087f4ee5cac3f","merges.txt":"599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3","model.safetensors":"08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9","tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539","tokenizer_config.json":"d743761ff02297cc5cdf38a612b0f78d5cdf5ceb3f251ab1d25ad353d24b1887","vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},"a0":[-2.6592600369327783,-2.4769384801388235,-1.870802676568508,-3.170085660698769,-0.4307829160924542],"targets":{"Wshape_low":[-21.28452146747856,-16.012078536567877,-14.243995782917834,-8.401972149249225,-0.00022521289758339446],"hard_low":[-21.274080295462227,-14.968245369400442,-9.42515786738964,-8.844293206616339,-0.0002252128975833941]},"arms":["Wshape_low","hard_low"],"steps":16,"tag":"precision-h1","banks":[{"row":1357,"question":"Lizzy\'s mother gave her 80 cents and her father gave her 40 cents for keeping to her promise. She went to her uncle\'s and spent 50 cents buying candy for her little cousin. Her uncle gave her another 70 cents. How many cents does she have now?","ids":["0af4587b9675fe79fa19c8166a66e55c40df852ec9e142794fbfcdbd5c97055c","1e7ea76ed6f6cf0169c89fe361080b241dc0c32eae458613570c0fc1fa5be258","4049784a17e5ee79de006ece5a5ed0b4d10d49bc42dfd20f0db29d6c3ec04114","5fc2519b765bb6744a522d875f02d52bae4d90d64c07235f6848b3004e63e668","ec377abf714e98a5f26c56cdc705a8a1a85761740bc68d153d349bd12389b57e"],"replies":["120 cents\\n","Start with 80 cents, add 40 cents, subtract 50 cents, and add the final 70 cents:\\n$80 + 40 - 50 + 70 = 110$\\n\\nFinal: 110\\n","1. Start with the initial money: 80 + 40 = 120 cents.\\n2. Subtract the candy cost: 120 - 50 = 70 cents.\\n3. Add the money from the uncle: 70 + 70 = 140 cents.\\n\\nFinal: 140\\n","Start with the initial 120 cents, subtract the 50 cents spent, then add the 70 cents received.\\n120 - 50 + 70 = 140\\n\\nFinal: 140\\n","Summing the amounts received: 80 cents + 40 cents + 70 cents = 190 cents.\\nSubtracting the amount spent: 190 cents - 50 cents = 140 cents.\\nFinal: 140\\n"],"token_pins":["688081c67af369dcf539291b33174d440719ff9cc8fa88999fe2068cd02ba705","7b0b75a6b70a0383221137a02f590eb0f518c74c83b391cf46694dc8b0b3df5a","bd26ecab047fe34ba69019ccbe08d7d94487b30ee90f79ea08c0b76bba195f7c","05f678f119f958a55e17843c2d018f96392c7ef1a16cb2b0532eb6dd841bb676","f767690ea74d25b692dd1d63a3e8a61c3d102919aab9558fa9371769863a4f51"],"correct":[false,false,true,true,true]},{"row":6310,"question":"Tracy, John and Jake found their combined weight to be 158 kilograms. If Tracy weighs 52 kg and Jake weighs 8kg more than Tracy, what is the range of their weights?","ids":["b61b327924e6119bd64317461aa9205e756125e6dcda8abf6186542b31391d5a","e944fa0d145ed43178a81e3e3dc58a6ee4cb86d9d1bb0c7f255c2b053122edcc","2e2f9edef6625c77cb8bb1389440bb112c04168acf1f4f929aea6f86786fc82b","b4cab00ccecb033c175e0e8f17935e98a35b3f50b346c296db72444e43b9adae","ab671019e60a2fcedea9f1c1b713edffaddb6395b7d35566817ef113926a7702"],"replies":["1. Calculate Jake\'s weight: $52 + 8 = 60$ kg.\\n2. Calculate Tracy\'s and Jake\'s combined weight: $52 + 60 = 112$ kg.\\n3. Calculate John\'s weight by subtracting the combined weight from the total: $158 - 112 = 46$ kg.\\n4. Determine the range by subtracting the smallest weight (Tracy) from the largest weight (John): $46 - 52 = -6$.\\n\\nFinal: -6\\n","1. Calculate Jake\'s weight: $52 + 8 = 60$ kg.\\n2. Calculate John\'s weight: $158 - 52 - 60 = 46$ kg.\\n3. Determine the range by subtracting the smallest weight (Jake) from the largest weight (Tracy): $52 - 46 = 6$.\\n\\nFinal: 6\\n","1. Calculate Jake\'s weight: $52 + 8 = 60$ kg.\\n2. Calculate Tracy\'s and John\'s combined weight: $158 - 52 - 60 = 46$ kg.\\n3. Find John\'s weight: $46$ kg.\\n4. Calculate the range (difference between heaviest and lightest): $60 - 46 = 14$ kg.\\n\\nFinal: 14\\n","1. Calculate Jake\'s weight: $52 + 8 = 60$ kg.\\n2. Calculate John\'s weight by subtracting Tracy\'s and Jake\'s weights from the total: $158 - 52 - 60 = 46$ kg.\\n3. Determine the range: The minimum weight is 46 kg and the maximum weight is 60 kg.\\n4. Calculate the difference: $60 - 46 = 14$.\\n\\nFinal: 14\\n","First, determine Jake\'s weight: $52 + 8 = 60$ kg.\\nNext, calculate John\'s weight by subtracting the others from the total: $158 - 52 - 60 = 46$ kg.\\nFinally, find the range by subtracting the smallest weight (John\'s 46 kg) from the largest weight (Jake\'s 60 kg): $60 - 46 = 14$.\\n\\nFinal: 14\\n"],"token_pins":["0f99f9eef372f8eaacb0ad26ba3a9415eeae9561c00980e8053e26a44ad4163b","e8992ab234e1b4361513d3c7db8067eda4d18d003738ddfa6fdfd4e489d59ecb","2787ae659d0386dbe05169fea1b9c1de02f040fd4387524919c846694fba8a17","ea6aa583e98e5b1e718f78b7be31e74898ffd7c5c6197d7807994f5c226ae046","f1540058bb02e5692b51dc3b1a1ce98e49354d17abc945753215f4456285fcbe"],"correct":[false,false,true,true,true]},{"row":4718,"question":"James writes from 1 PM to 4 PM every night.  He can write 5 pages per hour.  How many weeks will it take to finish his 735-page book?","ids":["42dee2dd1490dfae73a7c087fe3b4de0849f62578ffc8304fe6b2835ece03f0f","c9df0993c0025c81f98cce7ba791f15996b7bed1f11bd2dbadcaed0395fe2a01","593c3042b3ee9605ad94eb33e47e5ac1dde65947d0ad76438b5bbf3e4a91f6e8","89d1314e010b72df164448c5aeea9f54dde0b6161390312d4bc76a0691f7444e","829c02bab0e7e5a1f0206553af531fd611add905376f3340860b350ad1ae0238"],"replies":["First, calculate the total writing time in hours:\\n1. Convert the time range (1 PM to 4 PM) to hours: 4 - 1 = 3 hours.\\n2. Calculate total pages written in one night: 3 hours \\u00d7 5 pages/hour = 15 pages.\\n\\nNext, determine the number of nights required:\\n3. Divide the total pages by the pages written per night: 735 \\u00f7 15 = 49.\\n\\nFinal: 49\\n","First, calculate the total hours James works in one week. He works from 1 PM to 4 PM, which is 3 hours.\\n$$3 \\\\text{ hours/week} \\\\times 5 \\\\text{ pages/hour} = 15 \\\\text{ pages/week}$$\\n\\nNext, divide the total number of pages by the weekly production rate to find the number of weeks needed.\\n$$735 \\\\text{ pages} \\\\div 15 \\\\text{ pages/week} = 49 \\\\text{ weeks}$$\\n\\nFinal: 49\\n","First, calculate the total writing hours in one week:\\n- From 1 PM to 4 PM is 3 hours.\\n- 3 hours/night \\u00d7 7 nights = 21 hours/week.\\n\\nNext, find the total pages written in one week:\\n- 21 hours/week \\u00d7 5 pages/hour = 105 pages/week.\\n\\nFinally, divide the total book pages by the weekly output:\\n- 735 \\u00f7 105 = 7 weeks.\\n\\nFinal: 7\\n","First, calculate the total number of hours James spends writing per week.\\nHe writes from 1 PM to 4 PM, which is 3 hours.\\nThere are 7 days in a week, so the total weekly hours are $3 \\\\times 7 = 21$ hours.\\n\\nNext, determine the total number of pages he can write in one week.\\nHe writes 5 pages per hour, so $21 \\\\times 5 = 105$ pages per week.\\n\\nFinally, divide the total book pages by the weekly production to find the number of weeks needed.\\n$735 \\\\div 105 = 7$ weeks.\\n\\nFinal: 7\\n","To calculate the total time James spends writing:\\n1.  **Total writing hours**: 4 PM - 1 PM = 3 hours per night.\\n2.  **Total writing hours per week**: 3 hours/night \\u00d7 7 nights = 21 hours/week.\\n3.  **Total pages per hour**: 5 pages/hour.\\n4.  **Total hours needed**: 735 pages \\u00f7 5 pages/hour = 147 hours.\\n5.  **Total weeks**: 147 hours \\u00f7 21 hours/week = 7 weeks.\\n\\nFinal: 7\\n"],"token_pins":["1df98d74748c5aeed70d2f498921512a679dc9b4638e49aece02d99552d4870c","d3ab5b88c05d83dee531670f203294e5756e904d853abb87e2021caa5c1b3d22","1eb487e5772f6b01234830a550bb8533adff660b9cf873ddaeadc3ed5caa7e39","70dcd26c380fc90a0792bf746f60628855713925931c33293dc85deb3ae5cdf8","335f8d7ca9470fcf171d4dbd0b10a07d1ae3caf989ab392fa5213ac080991ea7"],"correct":[false,false,true,true,true]},{"row":819,"question":"James decides to build a tin house by collecting 500 tins in a week. On the first day, he collects 50 tins. On the second day, he manages to collect 3 times that number. On the third day, he collects 50 tins fewer than the number he collected on the second day. If he collects an equal number of tins on the remaining days of the week, what\'s the number of tins he collected each day for the rest of the week?","ids":["117764d82dda62b99f3a865ccc7dce869843690fec1f91bda20deb4ea4589ee3","23bf46cf76356159467c3269669397bc3e1a9169d760f8a93f7e5e7ab3146fbd","c14dc7dc0678bbdb0ff56ddc0c5257628e9e580f2fcd105d9d4f22037af460fe","ab234b657129759b640c9df93fa12f7e5e45b1f456caeb91e357d1bad4af1b99","8028fef37d297d346723471a1d20ff8e39c8f664e19c8f544f5fb315f5be912d"],"replies":["First, calculate the tins collected on days 1, 2, and 3:\\n- Day 1: 50\\n- Day 2: $50 \\\\times 3 = 150$\\n- Day 3: $150 - 50 = 100$\\n\\nTotal collected so far: $50 + 150 + 100 = 300$.\\n\\nRemaining tins needed: $500 - 300 = 200$.\\nNumber of remaining days: $6 - 3 = 3$.\\n\\nDivide the remaining tins by the number of days: $200 \\\\div 3 = 66$ with a remainder of 2.\\n\\nFinal: 66\\n","1. Calculate the number of tins collected on Day 2: $50 \\\\times 3 = 150$.\\n2. Calculate the number of tins collected on Day 3: $150 - 50 = 100$.\\n3. Calculate the remaining days: $7 - 3 = 4$.\\n4. Calculate the total tins collected so far: $50 + 150 + 100 = 300$.\\n5. Calculate the number of tins per day for the remaining days: $300 \\\\div 4 = 75$.\\n\\nFinal: 75\\n","1. Calculate Day 1: 50 tins.\\n2. Calculate Day 2: $50 \\\\times 3 = 150$ tins.\\n3. Calculate Day 3: $150 - 50 = 100$ tins.\\n4. Total collected so far: $50 + 150 + 100 = 300$ tins.\\n5. Remaining tins needed: $500 - 300 = 200$ tins.\\n6. Calculate remaining days: $7 - 3 = 4$ days.\\n7. Calculate daily amount for rest: $200 \\\\div 4 = 50$ tins.\\n\\nFinal: 50\\n","1. Day 1: 50 tins.\\n2. Day 2: $50 \\\\times 3 = 150$ tins.\\n3. Day 3: $150 - 50 = 100$ tins.\\n4. Total collected so far: $50 + 150 + 100 = 300$ tins.\\n5. Remaining tins needed: $500 - 300 = 200$ tins.\\n6. Remaining days: $7 - 3 = 4$ days.\\n7. Tins per remaining day: $200 / 4 = 50$.\\n\\nFinal: 50\\n","First, calculate the total tins collected on the first three days:\\n- Day 1: 50 tins\\n- Day 2: $50 \\\\times 3 = 150$ tins\\n- Day 3: $150 - 50 = 100$ tins\\n\\nTotal for the first three days: $50 + 150 + 100 = 300$ tins.\\n\\nSubtract this from the weekly goal to find the total for the remaining 4 days:\\n$500 - 300 = 200$ tins.\\n\\nDivide this remaining amount equally among the 4 remaining days:\\n$200 \\\\div 4 = 50$ tins per day.\\n\\nFinal: 50\\n"],"token_pins":["31b100e7bd7f06a0b123973eb275f823e7e25761ea1b5d88f7f1458a29ef177f","bbc2640a6d6151e84fa6df72f37cd59d94b09d2762e7eef2797b97606e25eb3a","924e713846dd9eb9a94843d295e5a64bc61ad99b5a0f5f9fa2250d152c84cbda","3f413f646057fc017590a1433e215a09b32166529dc2fbb0fc8082dc53df5790","5679499c492f3206f679a512e5252719fbfd4e7c60cb775aba7518d09c67783e"],"correct":[false,false,true,true,true]},{"row":204,"question":"Jack has a stack of books that is 12 inches thick. He knows from experience that 80 pages is one inch thick. If he has 6 books, how many pages is each one on average?","ids":["e2b76d604e76e5a13f4acdd0975881afa28af3e0d9b96a01ff74ef9858981913","a626ec93739cfcbb2c8479722064e2f1158a4b4b0af16505ed2a0c2d4425f8cb","acc71d60e3b525ae9c988cfcc5e4d4756bf16c805596e417d5ef194b7b3df13c","979232e01e4a349f29b4c13172be4997f9d0599813b9357aa1d09fa8c757d45b","07409dd08effa8654f6cf5e1f05be4b4858e152b43662a54179a8ce7ca2a1231"],"replies":["Total thickness = 6 books \\u00d7 12 inches/book = 72 inches.\\nPages per inch = 80 pages/inch.\\nTotal pages = 72 inches \\u00d7 80 pages/inch = 5760 pages.\\nPages per book = 5760 pages / 6 books = 960 pages.\\n\\nFinal: 960\\n","First, calculate the total thickness of the 6 books:\\n$6 \\\\times 12 = 72$ inches.\\n\\nNext, determine the total number of pages by multiplying the total inches by the thickness of one inch:\\n$72 \\\\times 80 = 5760$ pages.\\n\\nFinally, divide the total number of pages by the number of books to find the average pages per book:\\n$5760 / 6 = 960$.\\n\\nFinal: 960\\n","First, determine the total number of pages for the entire stack:\\n$12 \\\\text{ inches} \\\\times 80 \\\\text{ pages/inch} = 960 \\\\text{ pages}$.\\n\\nNext, divide the total number of pages by the number of books to find the average per book:\\n$960 \\\\div 6 = 160$.\\n\\nFinal: 160\\n","1. Total thickness: $12 \\\\text{ inches} \\\\times 80 \\\\text{ pages/inch} = 960 \\\\text{ pages}$.\\n2. Pages per book: $960 \\\\text{ pages} / 6 \\\\text{ books} = 160 \\\\text{ pages/book}$.\\nFinal: 160\\n","1. Total thickness: $12 \\\\text{ inches} \\\\times 80 \\\\text{ pages/inch} = 960 \\\\text{ pages}$.\\n2. Pages per book: $960 \\\\text{ pages} \\\\div 6 \\\\text{ books} = 160 \\\\text{ pages/book}$.\\n\\nFinal: 160\\n"],"token_pins":["3a267ccbed3086c14db1cb225f987d62425a7b83722969c3683ff16f271bf2c3","74f394657dcc3e4d1140b7c1e5e6a08ee49e799c4122d1084390d2f8788f20de","f6400db9575dc6f36df2f480d0bdb39000c23e9f982c37369a396bd6fc1145fe","729f98c6e3730750bdc2d32f3273fc6468f07a303c175eb1ed4723a60c23d5a5","54312970ba6b36b9091054460f206a944d570f4aa765d0f9dbf66501c9627c64"],"correct":[false,false,true,true,true]},{"row":3427,"question":"In four years, Annika will be three times as old as Hans. If Hans is now 8 years old, how old is Annika now?","ids":["9958cda6826d15c2c0b693d2cb4a481878a74ec9d083db6741e0e1a9bfc6da1f","f84dca7c8d49d267a6121dc4384025cea3ba582a6cb3e9a34bfa247cea754f2e","bcc198aa7db9a7897224c53287bb7db705dcbcf58bbe3b030711e119a9018b01","5814b45aac16b56ab3b98f65f5cf8d6a6c44dc01774ef7771cc74db29b35e714","4667426cc99a2beb664f874809cf815d89902275b849a9c8578e84da2fb95238"],"replies":["1. Determine Annika\'s age in four years: $8 + 4 = 12$.\\n2. Set up the equation based on the future relationship: $12 = 3 \\\\times (\\\\text{Annika\'s current age})$.\\n3. Solve for Annika\'s current age: $12 \\\\div 3 = 4$.\\n\\nFinal: 4\\n","1. Determine Annika\'s age in 4 years: $8 + 4 = 12$.\\n2. Set up the equation: $12 = 3 \\\\times (\\\\text{Annika\'s current age})$.\\n3. Solve for Annika\'s current age: $12 \\\\div 3 = 4$.\\n\\nFinal: 4\\n","1. Hans is 8.\\n2. In 4 years, Hans will be $8 + 4 = 12$.\\n3. Annika will be three times Hans\'s age in 4 years: $12 \\\\times 3 = 36$.\\n4. Annika is now $36 - 4 = 32$.\\n\\nFinal: 32\\n","1. Current age of Hans = 8.\\n2. Four years from now, Hans will be $8 + 4 = 12$.\\n3. In four years, Annika will be $3 \\\\times 12 = 36$.\\n4. Annika\'s current age is $36 - 4 = 32$.\\n\\nFinal: 32\\n","1. Hans is 8.\\n2. In 4 years, Hans will be $8 + 4 = 12$.\\n3. Annika will be $3 \\\\times 12 = 36$.\\n4. Annika\'s current age is $36 - 4 = 32$.\\n\\nFinal: 32\\n"],"token_pins":["f3f489ad961c2e64ae18d8189d016dee202599c44a5d06ce06ea514898acd9ca","efa1b19fd3594a49f31d58df9342aac4e4ac8830bb15b75b9112c3ccf334384d","9d72b92f2f1682203a7257a31aa330dd778114e161a48f5d891046a9f2c1232d","51c771b0a38671972acb6a0cd358df1fca07354e93b93de6056fd8a94971e1cd","c4e4beef54fc14c75d774e4a46f1f33d15c7d12cf03ab1b52ac80bd945dfc070"],"correct":[false,false,true,true,true]}],"sgd":1e-05,"limit_s":1140}')
if __name__=="__main__":boot()
