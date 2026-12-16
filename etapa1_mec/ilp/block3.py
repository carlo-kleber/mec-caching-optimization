import sys
from run_v5 import *
import pandas as pd
hist=pd.read_csv(Path(__file__).resolve().parents[1] / 'campaign' / 'results.csv'); H,r=topology(); seed=int(sys.argv[1])
for z,mean,win in [(1.,100,3600),(1.,500,3600),(2.,500,3600)]:
 q,s,total=generate(mean,seed,H,r,z); ident=hashlib.sha256(q.tobytes()+s.tobytes()).hexdigest(); h=hist[(hist.topology==1)&(hist.seed==seed)&(hist.zipf==z)&(hist['mean']==mean)&(hist.window==win)]; assert len(h)==2 and (h.instance_sha256==ident).all()
 t=time.monotonic(); y,a,info=exact(q,s,H,r,win,limit=5); row=dict(seed=seed,zipf=z,mean=mean,window=win,sha256=ident,requests=int(q.sum()),seconds=time.monotonic()-t,limit_per_stage=5,**info)
 if y is not None:row.update(metrics(q,s,H,r,win,y,a))
 for _,v in h.iterrows():
  key='depo' if v.method=='DEPO-V4' else 'grasp';row[key+'_valid']=bool(v.valid);row[key+'_delay_s']=float(v.delay_s) if v.valid else None
  if v.valid:row[key+'_gap_upper_pct']=100*(v.delay_s/row['delay_lower_bound_s']-1)
 with open('block3.jsonl','a') as f:f.write(json.dumps(row)+'\n')
 print(row,flush=True)
