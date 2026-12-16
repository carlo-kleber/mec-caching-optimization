"""Explicit local-first interpretation of manuscript v9 Algorithm 2.
New diagnostic variant, not historical code. All volumes are Gbit.
"""
from repair import *

def depo_alg2(q,s,H,rates,window,capacity=81.92,max_repairs=5000):
    M,L=q.shape; d=np.einsum('elk,e->lk',H,1/rates); budget=rates*window
    y=np.zeros((M,L),int); a=np.full((M,L),-1,int); res=np.full(L,capacity,dtype=float)
    loads=np.zeros(len(rates)); stats=dict(repairs=0,evictions=0,remote_copies=0,existing_remote=0)
    ordered=[sorted(np.flatnonzero(q[:,l]),key=lambda m:(-q[m,l],m)) for l in range(L)]
    def assign(m,l,k):
        a[m,l]=k; loads[:]+=H[:,l,k]*(q[m,l]*s[m])
    def remove(m,k):
        for l in np.flatnonzero(a[m]==k):
            loads[:]-=H[:,l,k]*(q[m,l]*s[m]); a[m,l]=-1
        y[m,k]=0;res[k]+=s[m]
    def add(m,k):
        y[m,k]=1;res[k]-=s[m]
    # Two-phase interpretation: initialize local storage for all localities before repair.
    for l in range(L):
        for m in ordered[l]:
            if res[l]>=s[m]-1e-8:add(m,l);assign(m,l,l)
    pairs=[(m,l) for l in range(L) for m in ordered[l]]
    candidates=[np.argsort(d[l],kind='stable') for l in range(L)]
    seen=set()
    while True:
        pending=next(((m,l) for m,l in pairs if a[m,l]<0),None)
        if pending is None:
            metrics(q,s,H,rates,window,y,a,capacity);return y,a,stats
        m,l=pending
        for k in candidates[l]:
            if not y[m,k] and res[k]<s[m]-1e-8:continue
            inc=H[:,l,k]*(q[m,l]*s[m])
            if not np.all(loads+inc<=budget+1e-8):continue
            if not y[m,k]:add(m,k);stats['remote_copies']+=int(k!=l)
            elif k!=l:stats['existing_remote']+=1
            assign(m,l,k);break
        else:
            # No feasible remote assignment: force local placement and evict in decreasing local popularity.
            # Do not remove an arbitrary remote replica; no tentative copy was committed.
            state=(y.tobytes(),a.tobytes())
            if state in seen:return None,None,dict(stats,failure='repair_cycle')
            seen.add(state)
            if stats['repairs']>=max_repairs:return None,None,dict(stats,failure='repair_limit')
            if s[m]>capacity+1e-8:return None,None,dict(stats,failure='oversize')
            stats['repairs']+=1
            for i in sorted(np.flatnonzero(y[:,l]),key=lambda i:(-q[i,l],i)):
                if res[l]>=s[m]-1e-8:break
                if i==m:continue
                remove(i,l);stats['evictions']+=1
            if not y[m,l]:
                if res[l]<s[m]-1e-8:return None,None,dict(stats,failure='storage')
                add(m,l)
            assign(m,l,l)
            # Restart scanning from first unassigned group; affected assignments invalidated by remove().


def run_v3():
    rows=[]
    for seed in [20261216,20261217,20261218]:
        for mean in [100,500,1000]:
            H,r=topology();q,s=instance(mean,seed,H,r)
            for win in [60,600,3600]:
                for method in ['GRASP-repair','DEPO-public-v1','DEPO-local-v2','DEPO-Alg2-v3']:
                    t=time.monotonic();info={}
                    if method=='GRASP-repair':y,a,info=grasp_repaired(q,s,H,r,win,seed)
                    elif method=='DEPO-public-v1':y,a=depo(q,s,H,r,win)
                    elif method=='DEPO-local-v2':y,a,info=depo_local(q,s,H,r,win)
                    else:y,a,info=depo_alg2(q,s,H,r,win)
                    row=dict(seed=seed,mean=mean,window=win,method=method,requests=int(q.sum()),valid=y is not None,seconds=time.monotonic()-t,**info)
                    if y is not None:row.update(metrics(q,s,H,r,win,y,a))
                    rows.append(row)
    Path('results_v3.json').write_text(json.dumps(rows,indent=2))
    with open('results_v3.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
    print('runs',len(rows))
    for method in sorted(set(x['method'] for x in rows)):
        sub=[x for x in rows if x['method']==method];print(method,sum(x['valid'] for x in sub),len(sub))
    for win in [60,600,3600]:
        for mean in [100,500,1000]:
            for method in sorted(set(x['method'] for x in rows)):
                sub=[x for x in rows if x['window']==win and x['mean']==mean and x['method']==method]; ok=[x for x in sub if x['valid']];print(win,mean,method,len(ok),[(k,round(np.mean([x[k] for x in ok]),4)) for k in ['delay_s','traffic_Gbit','hit_pct']] if ok else [], [x.get('failure') for x in sub if not x['valid']])
if __name__=='__main__':run_v3()
