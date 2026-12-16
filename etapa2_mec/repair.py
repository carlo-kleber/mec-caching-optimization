"""Diagnostic variants, not a recovery of the historical implementation."""
from pilot import *


def cover_missing(q,s,y,res,d,eviction='least_local'):
    """Ensure one replica per requested object; evict only redundant copies.
    Transactional per object; does not guarantee feasible packing or routing.
    """
    M,L=q.shape; count=y.sum(axis=1); evictions=0
    for m in np.flatnonzero(count==0):
        candidates=np.argsort(q[m]@d,kind='stable')
        for k in candidates:
            removable=np.flatnonzero((y[:,k]>0)&(count>1))
            order=sorted(removable,key=lambda i: (q[i,k] if eviction=='least_local' else -q[i,k],i))
            freed=0.; chosen=[]
            for i in order:
                if res[k]+freed>=s[m]-1e-8:break
                chosen.append(i);freed+=s[i]
            if res[k]+freed<s[m]-1e-8:continue
            for i in chosen:y[i,k]=0;count[i]-=1;res[k]+=s[i];evictions+=1
            y[m,k]=1;count[m]+=1;res[k]-=s[m];break
        else:return False,evictions
    return True,evictions


def route(q,s,y,H,rates,window,d):
    """Greedy capacitated assignment; largest request groups first."""
    a=np.full(q.shape,-1,int);loads=np.zeros(len(rates));budget=rates*window
    pairs=sorted(zip(*np.where(q>0)),key=lambda p:(-q[p]*s[p[0]],p))
    for m,l in pairs:
        for k in sorted(np.flatnonzero(y[m]),key=lambda k:(d[l,k],k)):
            inc=H[:,l,k]*(q[m,l]*s[m]);
            if np.all(loads+inc<=budget+1e-8):a[m,l]=k;loads+=inc;break
        else:return None
    return a


def grasp_repaired(q,s,H,rates,window,seed,alpha=.2,capacity=81.92,max_attempts=20):
    rng=np.random.default_rng(seed);M,L=q.shape;d=np.einsum('elk,e->lk',H,1/rates)
    rcl=[np.flatnonzero(d[l]<=alpha*np.ptp(d[l])+d[l].min()+1e-12) for l in range(L)]
    stats=dict(coverage_fail=0,routing_fail=0,evictions=0)
    for attempt in range(1,max_attempts+1):
        y=np.zeros((M,L),int);res=np.full(L,capacity,dtype=float)
        for m,l in zip(*np.where(q>0)):
            k=rng.choice(rcl[l]);
            if not y[m,k] and res[k]>=s[m]-1e-8:y[m,k]=1;res[k]-=s[m]
        ok,n=cover_missing(q,s,y,res,d);stats['evictions']+=n
        if not ok:stats['coverage_fail']+=1;continue
        for k in range(L):
            while True:
                cand=np.flatnonzero(y[:,k]==0)
                if not len(cand):break
                m=rng.choice(cand)
                if res[k]<s[m]-1e-8:break
                y[m,k]=1;res[k]-=s[m]
        a=route(q,s,y,H,rates,window,d)
        if a is None:stats['routing_fail']+=1;continue
        metrics(q,s,H,rates,window,y,a,capacity);return y,a,dict(attempts=attempt,**stats)
    return None,None,dict(attempts=max_attempts,**stats)


def depo_local(q,s,H,rates,window,capacity=81.92):
    """Local-first interpretation of manuscript; explicit safe repair, not exact Alg.2."""
    M,L=q.shape;d=np.einsum('elk,e->lk',H,1/rates);y=np.zeros((M,L),int);res=np.full(L,capacity,dtype=float)
    for l in range(L):
        for m in np.argsort(-q[:,l],kind='stable'):
            if q[m,l]>0 and res[l]>=s[m]-1e-8:y[m,l]=1;res[l]-=s[m]
    ok,n=cover_missing(q,s,y,res,d,eviction='most_local')
    if not ok:return None,None,dict(evictions=n,failure='coverage')
    a=route(q,s,y,H,rates,window,d)
    if a is None:return None,None,dict(evictions=n,failure='routing')
    metrics(q,s,H,rates,window,y,a,capacity);return y,a,dict(evictions=n)


def run():
    rows=[]
    for mean in [100,500,1000]:
        H,r=topology();q,s=instance(mean,20261216,H,r)
        for win in [60,600,3600]:
            for name in ['GRASP-v1','GRASP-repair','DEPO-public-v1','DEPO-local-variant']:
                t=time.monotonic();info={}
                if name=='GRASP-v1':y,a,n=grasp(q,s,H,r,win,20261216);info={'attempts':n}
                elif name=='GRASP-repair':y,a,info=grasp_repaired(q,s,H,r,win,20261216)
                elif name=='DEPO-public-v1':y,a=depo(q,s,H,r,win)
                else:y,a,info=depo_local(q,s,H,r,win)
                row=dict(mean=mean,window=win,seed=20261216,method=name,requests=int(q.sum()),valid=y is not None,seconds=round(time.monotonic()-t,5),**info)
                if y is not None:row.update(metrics(q,s,H,r,win,y,a))
                rows.append(row)
    Path('results_v2.json').write_text(json.dumps(rows,indent=2));
    with open('results_v2.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
    for x in rows:print(x['mean'],x['window'],x['method'],x['valid'],round(x.get('delay_s',0),4),round(x.get('traffic_Gbit',0),2),round(x.get('hit_pct',0),2),x.get('coverage_fail'),x.get('routing_fail'))
if __name__=='__main__':run()
