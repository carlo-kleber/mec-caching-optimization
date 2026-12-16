"""Independent diagnostic reconstruction, not the historical experimental code."""
import numpy as np
import networkx as nx
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, vstack
from itertools import product
import csv, json, time
from pathlib import Path


def topology(nrouters=7, per_router=3):
    g=nx.Graph()
    for r in range(nrouters):
        g.add_edge(('r',r),('r',(r+1)%nrouters),rate=10.)
    loc=[('a',i) for i in range(nrouters*per_router)]
    for i,a in enumerate(loc): g.add_edge(a,('r',i//per_router),rate=1.)
    # directed resource accounting; demand paths follow original request-to-server convention
    edges=list(g.to_directed().edges()); ix={e:i for i,e in enumerate(edges)}
    H=np.zeros((len(edges),len(loc),len(loc)),dtype=np.int8)
    for l,k in product(range(len(loc)),repeat=2):
        p=nx.shortest_path(g,loc[l],loc[k]);
        for e in zip(p,p[1:]): H[ix[e],l,k]=1
    return H,np.array([g.edges[e]['rate'] for e in edges])


def instance(mean,seed,H,rates,small=False):
    # Same category probabilities and selection mechanism as public implementation;
    # NumPy categorical draws are not bitwise equivalent to Python random.choices.
    rng=np.random.default_rng(seed); L=H.shape[1]
    counts=(12,8) if small else (6888,1512)
    q=np.zeros((sum(counts),L),int)
    sizes=np.repeat([2.,8.192],counts) # Gbit
    for l in range(L):
        n=rng.poisson(mean); f=rng.binomial(n,.5)
        offset=0
        for c,k in zip(counts,[n-f,f]):
            w=1/np.arange(1,c+1); q[offset:offset+c,l]=rng.multinomial(k,w/w.sum()); offset+=c
    selected=[]; offset=0
    for c in counts:
        order=np.argsort(-q[offset:offset+c].sum(axis=1),kind='stable')
        selected.extend(offset+order[:max(1,round(c*(.25 if small else .01)))])
        offset+=c
    selected=sorted(selected,key=lambda m:-q[m].sum()); selected=np.array([m for m in selected if q[m].sum()>0])
    return q[selected],sizes[selected]


def metrics(q,s,H,rates,window,y,a,capacity=81.92):
    M,L=q.shape
    assert y.shape==(M,L) and a.shape==(M,L)
    assert np.all((y==0)|(y==1))
    assert np.all(a[q==0]==-1) and np.all((a[q>0]>=0)&(a[q>0]<L))
    m,l=np.where(q>0); k=a[m,l]; assert np.all(y[m,k]==1), 'availability'
    storage=s@y; assert np.all(storage<=capacity+1e-7),'storage'
    flow=q[m,l]*s[m]; loads=H[:,l,k]@flow
    assert np.all(loads<=rates*window+1e-7),'link capacity'
    delay=s[m]/.5 + s[m]*(H[:,l,k].T@(1/rates))
    return dict(requests=int(q.sum()),delay_s=float(q[m,l]@delay/q.sum()),traffic_Gbit=float(loads.sum()),hit_pct=float(q[m,l][l==k].sum()/q.sum()*100),max_storage_Gbit=float(storage.max()),max_link_util=float((loads/(rates*window)).max()))


def exact(q,s,H,rates,window,capacity=81.92,limit=10):
    M,L=q.shape; pairs=list(zip(*np.where(q>0))); P=len(pairs); Y=M*L; N=Y+P*L
    rr=[];cc=[];vv=[];lo=[];hi=[]
    def row(cols,vals,l=-np.inf,u=np.inf):
        rr.extend([len(lo)]*len(cols));cc.extend(cols);vv.extend(vals);lo.append(l);hi.append(u)
    c1=np.zeros(N); c2=np.zeros(N)
    for j,(m,l) in enumerate(pairs):
        ids=list(range(Y+j*L,Y+(j+1)*L));row(ids,[1]*L,1,1)
        for k,i in enumerate(ids):
            row([i,m*L+k],[1,-1],u=0)
            c1[i]=q[m,l]*s[m]*(H[:,l,k]@(1/rates)) # local access term constant
            c2[i]=q[m,l]*s[m]*H[:,l,k].sum()
    for k in range(L):row([m*L+k for m in range(M)],list(s),u=capacity)
    for e in range(len(rates)):
        cols=[]; vals=[]
        for j,(m,l) in enumerate(pairs):
            for k in np.flatnonzero(H[e,l]):cols.append(Y+j*L+k);vals.append(q[m,l]*s[m])
        row(cols,vals,u=rates[e]*window)
    A=coo_matrix((vv,(rr,cc)),shape=(len(lo),N)).tocsc(); opts={'time_limit':limit,'mip_rel_gap':1e-8}
    args=dict(integrality=np.ones(N),bounds=Bounds(0,1),options=opts)
    r=milp(c1,constraints=LinearConstraint(A,lo,hi),**args)
    base=float((q.sum(axis=1)*s).sum()/.5); Q=int(q.sum()); bound=getattr(r,'mip_dual_bound',None)
    info={'stage1_status':r.status,'stage1_gap':getattr(r,'mip_gap',None),'stage2_status':None,'stage1_transport_bound':bound,'stage1_transport_incumbent':r.fun,'variables':N,'constraints':len(lo),'delay_lower_bound_s':(base+max(0,bound))/Q if bound is not None and np.isfinite(bound) else base/Q}
    if r.x is None:return None,None,info
    if r.status==0:
        r2=milp(c2,constraints=LinearConstraint(vstack([A,coo_matrix(c1.reshape(1,-1))]).tocsc(),[*lo,-np.inf],[*hi,float(c1@r.x)+1e-7]),**args)
        info.update(stage2_status=r2.status,stage2_gap=getattr(r2,'mip_gap',None))
        if r2.x is not None:r=r2
    y=np.rint(r.x[:Y]).reshape(M,L).astype(int);a=np.full((M,L),-1,int)
    for j,(m,l) in enumerate(pairs):a[m,l]=np.argmax(r.x[Y+j*L:Y+(j+1)*L])
    return y,a,info


def depo(q,s,H,rates,window,capacity=81.92):
    # Reconstruction of public DEPO's weighted-delay initial placement and local replication.
    M,L=q.shape; d=np.einsum('elk,e->lk',H,1/rates); y=np.zeros((M,L),int);a=np.full((M,L),-1,int);res=np.full(L,capacity); loads=np.zeros(len(rates))
    for m in range(M):
        score=q[m]@d; candidates=np.argsort(score,kind='stable'); src=np.flatnonzero(q[m])
        old=np.zeros(len(rates));
        for k in candidates:
            if res[k]+1e-8<s[m]:continue
            y[m,k]=1;res[k]-=s[m];
            for l in src:
                if a[m,l]<0 or d[l,k]<d[l,a[m,l]]:a[m,l]=k
            new=H[:,src,a[m,src]]@(q[m,src]*s[m]);
            if np.all(loads+new<=rates*window+1e-8):loads+=new;break
        else:return None,None
    for k in range(L):
        for m in np.argsort(-q[:,k],kind='stable'):
            if res[k]<s.max():break # retain public algorithm's conservative stopping rule
            if y[m,k] or res[k]<s[m]:continue
            src=np.flatnonzero((q[m]>0)&(d[:,k]<d[np.arange(L),a[m]]));
            new=loads-H[:,src,a[m,src]]@(q[m,src]*s[m])+H[:,src,k]@(q[m,src]*s[m]);
            if np.all(new<=rates*window+1e-8):
                y[m,k]=1;res[k]-=s[m];a[m,src]=k;loads=new
    return y,a


def grasp(q,s,H,rates,window,seed,alpha=.2,capacity=81.92,max_attempts=20):
    rng=np.random.default_rng(seed);M,L=q.shape;d=np.einsum('elk,e->lk',H,1/rates)
    rcl=[np.flatnonzero(d[l]<=d[l].min()+alpha*np.ptp(d[l])+1e-12) for l in range(L)]
    for attempt in range(1,max_attempts+1):
        y=np.zeros((M,L),int);a=np.full((M,L),-1,int);res=np.full(L,capacity)
        for m,l in zip(*np.where(q>0)):
            k=rng.choice(rcl[l]);
            if y[m,k]:a[m,l]=k
            elif res[k]>=s[m]:y[m,k]=1;res[k]-=s[m];a[m,l]=k
        failed=False
        for m,l in zip(*np.where((q>0)&(a<0))):
            cand=np.flatnonzero(y[m]);
            if len(cand):a[m,l]=cand[np.argmin(d[l,cand])]
            else:
                cand=np.flatnonzero(res>=s[m]);
                if not len(cand):failed=True;break
                k=cand[0];a[m,l]=k;y[m,k]=1;res[k]-=s[m]
        if failed:continue
        for k in range(L):
            # Equivalent candidate support to rejection sampling in public code.
            # Every destination occurs in its own RCL.
            while True:
                cand=np.flatnonzero(y[:,k]==0)
                if not len(cand):break
                m=rng.choice(cand)
                if res[k]<s[m]:break
                y[m,k]=1;res[k]-=s[m]
        for m,l in zip(*np.where(q>0)):
            cand=np.flatnonzero(y[m]);a[m,l]=cand[np.argmin(d[l,cand])]
        try:metrics(q,s,H,rates,window,y,a,capacity);return y,a,attempt
        except AssertionError:pass
    return None,None,max_attempts


def run():
    rows=[]
    for small,mean,window in [(True,10,600),(False,100,600),(False,500,600),(False,1000,600)]:
        H,r=topology(3,1) if small else topology();q,s=instance(mean,20261216,H,r,small)
        for method in ['DEPO-reconstructed','GRASP-reconstructed','ILP-HiGHS']:
            t=time.monotonic();info={}
            if method.startswith('DEPO'):y,a=depo(q,s,H,r,window)
            elif method.startswith('GRASP'):y,a,n=grasp(q,s,H,r,window,20261216);info={'attempts':n}
            else:
                if not small and mean>100:continue
                y,a,info=exact(q,s,H,r,window,limit=8)
            result=dict(small=small,mean=mean,window=window,seed=20261216,method=method,objects=len(s),seconds=round(time.monotonic()-t,4),**info)
            if y is not None:result.update(valid=True,**metrics(q,s,H,r,window,y,a))
            else:result.update(valid=False)
            rows.append(result);print(json.dumps(result),flush=True)
    p=Path(__file__).parent/'results.json';p.write_text(json.dumps(rows,indent=2));
    with (p.parent/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
