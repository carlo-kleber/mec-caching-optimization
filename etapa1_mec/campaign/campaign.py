from run_v5 import *
from concurrent.futures import ProcessPoolExecutor

def work(case):
    topo,z,mean,win,seed=case
    H,r=topology() if topo==1 else topology2()[:2]
    q,s,total=generate(mean,seed,H,r,z); ident=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest(); rows=[]
    for name,func in [('GRASP-repair',lambda:grasp_repaired(q,s,H,r,win,seed)),('DEPO-V4',lambda:depo_v4(q,s,H,r,win))]:
        t=time.monotonic(); row=dict(topology=topo,seed=seed,zipf=z,mean=mean,window=win,method=name,objects=len(s),requests=int(q.sum()),total_requests=total,instance_sha256=ident)
        try:
            y,a,info=func(); row.update(info);row.update(valid=y is not None,seconds=time.monotonic()-t)
            if y is not None:row.update(metrics(q,s,H,r,win,y,a))
        except Exception as e:row.update(valid=False,seconds=time.monotonic()-t,error=repr(e))
        rows.append(row)
    return rows
if __name__=='__main__':
    import sys
    start=int(sys.argv[1]); end=int(sys.argv[2]); cases=[(t,z,m,w,s) for s in range(start,end) for t in [1,2] for z in [.2,1.,2.] for m in [100,500,1000] for w in [600,3600]]
    with ProcessPoolExecutor(max_workers=4) as pool,open(f'campaign_{start}_{end}.jsonl','w') as f:
        for rows in pool.map(work,cases,chunksize=1):
            for row in rows:f.write(json.dumps(row)+'\n')
            f.flush()
