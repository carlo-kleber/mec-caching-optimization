"""Frozen V4 algorithms; topology-2 diagnostic only. One seed, not final campaign."""
from topology2 import *
from repair import grasp_repaired
from depo_v4 import depo_v4
import hashlib

def generate(mean,seed,H,rates,skew):
    rng=np.random.default_rng(seed);L=H.shape[1];counts=(6888,1512);q=np.zeros((sum(counts),L),int);sizes=np.repeat([2.,8.192],counts)
    probs=[(1/np.arange(1,c+1,dtype=float)**skew) for c in counts];probs=[p/p.sum() for p in probs]
    for l in range(L):
        n=rng.poisson(mean);f=rng.binomial(n,.5);offset=0
        for c,k,p in zip(counts,[n-f,f],probs):q[offset:offset+c,l]=rng.multinomial(k,p);offset+=c
    selected=[];offset=0
    for c in counts:
        order=np.argsort(-q[offset:offset+c].sum(axis=1),kind='stable');selected.extend(offset+order[:round(c*.01)]);offset+=c
    selected=np.array([m for m in sorted(selected,key=lambda m:-q[m].sum()) if q[m].sum()>0]);return q[selected],sizes[selected],int(q.sum())

def main():
    H,r,g,loc=topology2(); seed=20261216; rows=[]
    h1,r1=topology();qa,sa=instance(100,seed,h1,r1);qb,sb,_=generate(100,seed,h1,r1,1.);assert np.array_equal(qa,qb) and np.array_equal(sa,sb)
    q=np.zeros((1,90),int);q[0,0]=1;s=np.array([2.]);y=np.zeros_like(q);y[0,1]=1;a=np.full_like(q,-1);a[0,0]=1;v=metrics(q,s,H,r,60,y,a);assert abs(v['delay_s']-8)<1e-10 and v['traffic_Gbit']==4 and v['hit_pct']==0
    print('Analytic and generator tests passed',flush=True)
    cases=[(z,m,w) for z in [.2,1.,2.] for m in [100,500,1000] for w in ([600,3600] if z==1 else [3600])]
    for z,mean,win in cases:
        q,s,total=generate(mean,seed,H,r,z);ident=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest()
        for name,func in [('GRASP-repair',lambda:grasp_repaired(q,s,H,r,win,seed)),('DEPO-V4',lambda:depo_v4(q,s,H,r,win))]:
            t=time.monotonic();y,a,info=func();row=dict(topology=2,seed=seed,zipf=z,mean=mean,window=win,method=name,objects=len(s),requests=int(q.sum()),total_requests=total,instance_sha256=ident,valid=y is not None,seconds=time.monotonic()-t,**info)
            if y is not None:row.update(metrics(q,s,H,r,win,y,a))
            rows.append(row);print(json.dumps(row),flush=True)
            Path('results_v5.json').write_text(json.dumps(rows,indent=2));
            with open('results_v5.csv','w') as f:
                writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
