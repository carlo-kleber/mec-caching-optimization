from run_v5 import *
seeds=[20261401,20261402,20261403]
rows=[]
with open('results.jsonl','w') as f:
 for topo in [1,2]:
  H,r=topology() if topo==1 else topology2()[:2]
  for mean in [100,500]:
   for seed in seeds:
    q,s,total=generate(mean,seed,H,r,1.); ident=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest()
    methods=[('GRASP',a,lambda a=a:grasp_repaired(q,s,H,r,3600,seed,alpha=a)) for a in [.2,.5,.9]]+[('DEPO',None,lambda:depo_v4(q,s,H,r,3600))]
    offset=(seed+topo+mean)%4; methods=methods[offset:]+methods[:offset]
    for name,alpha,func in methods:
     t=time.perf_counter(); y,a,info=func(); elapsed=time.perf_counter()-t
     row=dict(topology=topo,mean=mean,seed=seed,zipf=1.,window=3600,method=name,alpha=alpha,valid=y is not None,seconds=elapsed,instance_sha256=ident,**info)
     if y is not None:row.update(metrics(q,s,H,r,3600,y,a))
     rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
with open('results.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
print('completed',len(rows))
