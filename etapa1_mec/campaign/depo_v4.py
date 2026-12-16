"""Diagnostic DEPO variant: transactional eviction, no loss of previously served groups."""
from depo_alg2 import *

def depo_v4(q,s,H,rates,window,capacity=81.92):
    M,L=q.shape; d=np.einsum('elk,e->lk',H,1/rates); budget=rates*window
    y=np.zeros((M,L),int); a=np.full((M,L),-1,int);res=np.full(L,capacity,dtype=float);loads=np.zeros(len(rates))
    stats=dict(evictions=0,remote_copies=0,transactions=0,rerouted=0)
    order=[sorted(np.flatnonzero(q[:,l]),key=lambda m:(-q[m,l],m)) for l in range(L)]
    cand=[sorted(range(L),key=lambda k:(d[l,k],k)) for l in range(L)]
    pairs=[(m,l) for l in range(L) for m in order[l]]
    for l in range(L):
        for m in order[l]:
            if res[l]>=s[m]-1e-8:y[m,l]=1;res[l]-=s[m];a[m,l]=l
    for m,l in pairs:
        if a[m,l]>=0:continue
        # First try an existing copy or a new copy without eviction, nearest first.
        for k in cand[l]:
            inc=H[:,l,k]*(q[m,l]*s[m])
            if not np.all(loads+inc<=budget+1e-8):continue
            if not y[m,k]:
                if res[k]<s[m]-1e-8:continue
                y[m,k]=1;res[k]-=s[m];stats['remote_copies']+=int(k!=l)
            a[m,l]=k;loads+=inc;break
        else:
            # Transaction: evict redundant copies only, reroute all affected groups,
            # never discard a committed assignment. Reject failed transactions.
            for k in cand[l]:
                if y[m,k]:continue
                yt=y.copy();at=a.copy();rt=res.copy();lt=loads.copy();ev=0;rr=0
                stats['transactions']+=1
                for i in sorted(np.flatnonzero(yt[:,k]),key=lambda i:(q[i,k],i)):
                    if rt[k]>=s[m]-1e-8:break
                    if yt[i].sum()<2:continue
                    # Nested transaction for this replica: free its previous flows first.
                    at2=at.copy();lt2=lt.copy();affected=np.flatnonzero(at[i]==k)
                    for u in affected:lt2-=H[:,u,k]*(q[i,u]*s[i]);at2[i,u]=-1
                    ok=True
                    for u in sorted(affected,key=lambda u:(-q[i,u]*s[i],u)):
                        for j in cand[u]:
                            if j==k or not yt[i,j]:continue
                            inc2=H[:,u,j]*(q[i,u]*s[i])
                            if np.all(lt2+inc2<=budget+1e-8):at2[i,u]=j;lt2+=inc2;break
                        else:ok=False;break
                    if not ok:continue
                    yt[i,k]=0;rt[k]+=s[i];at,lt=at2,lt2;ev+=1;rr+=len(affected)
                inc=H[:,l,k]*(q[m,l]*s[m])
                if rt[k]<s[m]-1e-8 or not np.all(lt+inc<=budget+1e-8):continue
                yt[m,k]=1;rt[k]-=s[m];at[m,l]=k;lt+=inc
                y,a,res,loads=yt,at,rt,lt;stats['evictions']+=ev;stats['rerouted']+=rr;stats['remote_copies']+=int(k!=l);break
            else:return None,None,dict(stats,failure='transactional_repair_failed')
    metrics(q,s,H,rates,window,y,a,capacity)
    return y,a,stats

def run():
    rows=[]
    for seed in [20261216,20261217,20261218]:
        for mean in [100,500,1000]:
            H,r=topology();q,s=instance(mean,seed,H,r)
            for win in [60,600,3600]:
                for method,fun in [('V3',depo_alg2),('V4',depo_v4)]:
                    t=time.monotonic();y,a,info=fun(q,s,H,r,win)
                    row=dict(seed=seed,mean=mean,window=win,method=method,requests=int(q.sum()),valid=y is not None,seconds=time.monotonic()-t,**info)
                    if y is not None:row.update(metrics(q,s,H,r,win,y,a))
                    rows.append(row)
    # Small exact comparisons, including a constrained test.
    for seed in [20261216,20261217,20261218]:
        H,r=topology(3,1);q,s=instance(25,seed,H,r,True)
        for method,fun in [('V3',depo_alg2),('V4',depo_v4),('ILP',exact)]:
            t=time.monotonic();y,a,info=fun(q,s,H,r,600,capacity=12)
            row=dict(seed=seed,mean=25,window=600,method=method,requests=int(q.sum()),valid=y is not None,seconds=time.monotonic()-t,small=True,capacity=12,**info)
            if y is not None:row.update(metrics(q,s,H,r,600,y,a,12))
            rows.append(row)
    Path('results_v4.json').write_text(json.dumps(rows,indent=2))
    with open('results_v4.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
