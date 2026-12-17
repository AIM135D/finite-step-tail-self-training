"""Render article-size vector plots from verified observations, with 8-10 pt text at column width."""
import json,math
from pathlib import Path
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
D=Path(__file__).resolve().parent
P=D.parent/'pilot_20261213'
out=D/'plots';out.mkdir(exist_ok=True)
W=460
ink='#122C43';gray='#445C70';grid='#D7E1E8';blue='#135E9F';red='#BC4721';teal='#00746B';white='#FFFFFF'
def new(name,height):
    global c
    c=canvas.Canvas(str(out/(name+'.pdf')),pagesize=(W,height),invariant=1)
    c.setTitle(name)
def t(x,y,s,size=8,color=ink,bold=False,anchor=0):
    f='Helvetica-Bold' if bold else 'Helvetica'
    w=stringWidth(s,f,size)
    assert x-anchor*w/2>=0 and x+(1-anchor/2)*w<=W,(s,x,w)
    c.setFillColor(HexColor(color));c.setFont(f,size)
    [c.drawString,c.drawCentredString,c.drawRightString][anchor](x,y,s)
def l(x,y,a,b,color=grid,width=.5,dash=()):
    c.setStrokeColor(HexColor(color));c.setLineWidth(width);c.setDash(list(dash));c.line(x,y,a,b);c.setDash([])
def dot(x,y,color,j,r=2.25):
    c.setStrokeColor(HexColor(color));c.setFillColor(HexColor(color if j==0 else white));c.setLineWidth(.95)
    if j==1:c.rect(x-r,y-r,2*r,2*r,fill=1,stroke=1)
    else:c.circle(x,y,r,fill=1,stroke=1)
def panel(left,y,s):
    t(left,y,s,9.8,ink,True)
def legend(x,y,s,color,j):
    l(x,y,x+15,y,color,1.3,[2,2] if j==1 else []);dot(x+7,y,color,j)
    t(x+21,y-2.7,s,8.4,color,True)
def read(name):return json.loads((P/name).read_bytes())
def match_plot(name,subjects,methods,arr,plotrange,headers,labels,side,units):
    new(name,204)
    for j,(s,color) in enumerate(methods):legend([64,248][j],194,s,color,j)
    for i in [0,1]:
        xo=3+231*i;lo,hi,gap=plotrange[i]
        X=lambda v:xo+29+182*(v-lo)/(hi-lo)
        panel(xo,171,headers[i])
        if i==0 and name=='window-tilt':
            b=math.log(1.1);c.setFillColor(HexColor('#DDF0E9'));c.rect(X(-b),34,X(b)-X(-b),126,fill=1,stroke=0)
        for ix in range(int(round((hi-lo)/gap))+1):
            at=lo+gap*ix;xx=X(at);l(xx,34,xx,160,grid if abs(at)>1e-12 else gray)
            t(xx,23,labels[i](at),7.9,gray,False,1)
        for h,subject in enumerate(subjects):
            y=151-h*21.5
            t(xo+24,y-2.7,str(subject),8,gray,False,2)
            a,b=[arr[i][j][h] for j in [0,1]]
            assert lo-1e-8<=min(a,b) and max(a,b)<=hi+1e-8
            l(X(a),y,X(b),y,'#99ADB7',1)
            for j,v in enumerate([a,b]):dot(X(v),y,methods[j][1],j)
        t(xo+119,7,units[i],8,gray,False,1)
    c.showPage();c.save()
a=read('precision-results.json')['arms'];arms=['Wshape_low','hard_low']
models=['Qwen-FP32','Qwen-BF16']
subjects=[x['id'] for x in a[arms[0]][models[0]]['traces']]
for m in models:
    for ar in arms:assert [u['id'] for u in a[ar][m]['traces']]==subjects
arr=[[[r['efficiency'] for r in a[ar][m]['traces']] for m in models] for ar in arms]
match_plot('precision-geometry',subjects,[('Qwen 1.5B, FP32',blue),('Qwen 1.5B, BF16',red)],arr,
          [(0,1,.25)]*2,['A   Fixed conditional shape','B   Hard-gap target'],[lambda v:f'{100*v:.0f}%']*2,
          None,['Net displacement / path length']*2)
a=read('transfer-results.json');cfg=read('transfer.json');subjects=[z['row'] for z in cfg['banks']]
stream=[json.loads(z) for z in (P/'transfer'/a['source']).read_bytes().splitlines()]
ref=np.array(next(r['raw'] for r in stream if r.get('kind')=='initialized'))
def delta(m):
    ls=[]
    for arm in ['W','E']:
        v=np.array(next(r['raw'] for r in stream if r.get('method')==m and r.get('arm')==arm and r['kind']=='step' and r['step']==16))
        z=v-ref+cfg['a0'];ls.append(np.logaddexp.reduce(z[:,:4],1)-np.logaddexp.reduce(z,1))
    return ls[0]-ls[1]
arr=[[delta(m) for m in ('adam','joint')],[a['runs'][m]['paired']['16']['per_question_fisher'] for m in ('adam','joint')]]
match_plot('window-tilt',subjects,[('AdamW',blue),('Joint correction',teal)],arr,[(-1.,1.,.5),(0.,1.25,.25)],
        ['A   Endpoint mass agreement','B   Conditional direction'],[lambda x:f'{x:g}',lambda x:f'{x:.2f}'],None,
        ['log(window mass / tilt mass)','Fisher projection'])
d=read('joint-results.json');cfg=read('joint.json')
raw=[json.loads(z) for z in (P/'joint'/d['source']).read_bytes().splitlines()]
ref=np.array(next(r['raw'] for r in raw if r.get('kind')=='initialized'))
new('joint-geometry',354)
methods=[('adam','AdamW',blue),('mass','Mass only',red),('joint','Joint correction',teal)]
for j,(m,s,color) in enumerate(methods):legend([13,122,232][j],344,s,color,j)
l(367,344,383,344,gray,.9,[3,2]);t(389,341.3,'Threshold',8.3,gray)
for i,(title,lo,hi,ticks,thresh) in enumerate([
 ('A   Equivalent pairs',0,6,[0,2,4,6],5),('B   Fisher projection',0,1,[0,.25,.5,.75,1],.35),
 ('C   Median absolute log mass error',0,8,[0,2,4,6,8],None),('D   Held-out NLL change',-.005,.015,[-.005,0,.005,.010,.015],.01)]):
    xo=3+231*(i%2);yo=205-174*(i//2)
    X=lambda x:xo+34+x*179/64;Y=lambda v:yo+103*(v-lo)/(hi-lo)
    panel(xo,yo+114,title)
    for v in ticks:
        l(X(0),Y(v),X(64),Y(v));t(X(0)-5,Y(v)-2.7,f'{v:.3f}' if i==3 else f'{v:g}',7.9,gray,False,2)
    if thresh is not None:l(X(0),Y(thresh),X(64),Y(thresh),gray,.85,[3,2])
    for tick in [0,16,32,48,64]:t(X(tick),yo-11,str(tick),8,gray,False,1)
    t(X(32),yo-24,'Accepted update',8.1,gray,False,1)
    for j,(m,s,color) in enumerate(methods):
        points=[]
        z=[r for r in d['observations'] if r['method']==m]
        if i in [0,1]:
            points=[(0,6 if i==0 else 0)]+[(r['step'],r[('equivalence','a')[i]]) for r in z]
        elif i==2:
            for k in range(65):
                v=np.stack([np.array(r['raw'])-ref+cfg['a0'] for r in raw if r.get('method')==m and r['kind']=='step' and r.get('step')==k])
                ls=np.logaddexp.reduce(v[:,:,:4],-1)-np.logaddexp.reduce(v,-1)
                points.append((k,float(np.median(abs(ls-math.log(d['q']))))))
        else:
            arms=d['runs'][m]['arms']
            points=[(0,0)]+[(k,max(y['shadow'][str(k)]['mean_ce_delta'] for y in arms.values())) for k in cfg['eval_at'] if k]
        assert all(lo<=y<=hi for x,y in points)
        for (u,v),(x,y) in zip(points,points[1:]):
            if i==0:
                l(X(u),Y(v),X(x),Y(v),color,1.2);l(X(x),Y(v),X(x),Y(y),color,1.15)
            else:l(X(u),Y(v),X(x),Y(y),color,1.3,[2.2,1.1] if j==1 else [])
        for x,y in points:
            if x and (i==3 or x%16==0):dot(X(x),Y(y),color,j,2.75 if j==1 else 1.6)
c.showPage();c.save()
