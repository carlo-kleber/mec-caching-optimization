from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
out=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else out.parent
A=pd.read_csv(root/'etapa1_mec/campaign/results.csv'); I=pd.read_csv(root/'etapa1_mec/ilp/priority_30.csv'); B=pd.read_csv(root/'etapa2_mec/results.csv'); full=pd.read_csv(root/'etapa1_mec/ilp/consolidated_block4.csv')
keys=['topology','window','zipf','mean','seed']; metrics=['delay_s','traffic_Gbit','hit_pct']; methods=['GRASP-repair','DEPO-V4']; G=A[A.method==methods[0]]; D=A[A.method==methods[1]]; P=G.merge(D,on=keys,suffixes=('_g','_d'),validate='one_to_one'); assert (P.instance_sha256_g==P.instance_sha256_d).all(); assert len(P)==360
V=P[P.valid_g & P.valid_d].copy()
for m in metrics: V[m+'_benefit']=V[m+'_d']-V[m+'_g'] if m=='hit_pct' else V[m+'_g']-V[m+'_d']
V.to_csv(out/'paired_instances.csv',index=False)
def stats(x):
 x=np.array(x,dtype=float); n=len(x); a=x.mean() if n else np.nan; h=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else np.nan; return a,a-h,a+h
rows=[]
for k,p in P.groupby(keys[:-1]):
 v=V[(V[keys[:-1]]==pd.Series(k,index=keys[:-1])).all(axis=1)]; r=dict(zip(keys[:-1],k)); r.update(n=len(p),grasp_success=int(p.valid_g.sum()),depo_success=int(p.valid_d.sum()),pairs=len(v))
 for m in metrics:
  for a in ['g','d']: r[m+'_'+a+'_mean']=v[m+'_'+a].mean()
  r[m+'_benefit_mean'],r[m+'_ci_low'],r[m+'_ci_high']=stats(v[m+'_benefit'])
  if m!='hit_pct': r[m+'_reduction_pct']=100*r[m+'_benefit_mean']/r[m+'_g_mean'] if r[m+'_g_mean']>0 else np.nan
 rows.append(r)
S=pd.DataFrame(rows); S.to_csv(out/'scenario_summary.csv',index=False)
F=A.groupby(['topology','window','method']).valid.agg(['sum','count']).reset_index(); F.to_csv(out/'feasibility_summary.csv',index=False)
R=[]
for k,g in I.groupby(['zipf','mean']):
 r=dict(zip(['zipf','mean'],k));r['n']=len(g);r['delay_certified']=int((g.stage1_status==0).sum());r['lex_certified']=int(((g.stage1_status==0)&(g.stage2_status==0)).sum())
 for name in ['grasp','depo']:
  col=name+'_gap_upper_pct'; r[col+'_mean'],r[col+'_ci_low'],r[col+'_ci_high']=stats(g[col]);r[col+'_max']=g[col].max()
 r['delay_benefit_ms'],r['delay_benefit_ci_low'],r['delay_benefit_ci_high']=stats(g.difference_s*1000); R.append(r)
R=pd.DataFrame(R);R.to_csv(out/'ilp_summary.csv',index=False)
T=B.groupby(['topology','mean','method','alpha'],dropna=False).agg(n=('valid','size'),success=('valid','sum'),median_ms=('seconds',lambda x:1000*x.median()),delay_s=('delay_s','mean')).reset_index();T.to_csv(out/'benchmark_sensitivity.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':140})
def save(f,name):
 f.savefig(out/(name+'.pdf'),bbox_inches='tight');f.savefig(out/(name+'.png'),bbox_inches='tight',dpi=180);plt.close(f)
# Figure 4: upper bounds, all individual data; no interpretation of mean CI as true gap
f,ax=plt.subplots(figsize=(6.1,2.9));x=np.arange(len(R));
for j,(name,label,mark) in enumerate([('grasp','GRASP','o'),('depo','DEPO','s')]):
 for i,k in enumerate(R[['zipf','mean']].itertuples(index=False,name=None)):
  vals=I[(I.zipf==k[0])&(I['mean']==k[1])][name+'_gap_upper_pct']; xx=x[i]+(-.14 if j==0 else .14); ax.scatter(np.linspace(xx-.055,xx+.055,len(vals)),vals,marker=mark,facecolors='none',edgecolors=f'C{j}',s=25,label=label if i==0 else None);ax.plot([xx-.075,xx+.075],[vals.mean()]*2,color=f'C{j}',lw=2)
ax.set_xticks(x,[f'Zipf = {z:.1f}\nDemand = {m}' for z,m in R[['zipf','mean']].itertuples(index=False,name=None)]);ax.set_ylabel('Upper bound on delay gap (%)');ax.set_ylim(bottom=0);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);f.tight_layout();save(f,'fig4_ilp_gap')
# Figures 5/6: paired differences, individual 95% CIs, all Zipf values, missing marked.
for name,ms,labels in [('fig5_delay',['delay_s'],['Delay reduction (ms)']),('fig6_traffic_hit',['traffic_Gbit','hit_pct'],['Traffic reduction (Gbit)','Local hit gain (pp)'])]:
 f,axs=plt.subplots(len(ms),2,figsize=(8,3.5 if len(ms)==1 else 5.5),squeeze=False,sharex=True)
 for i,(m,lab) in enumerate(zip(ms,labels)):
  for j,top in enumerate([1,2]):
   ax=axs[i,j];q=S[(S.topology==top)&(S.window==3600)]; scale=1000 if m=='delay_s' else 1
   for h,z in enumerate([.2,1,2]):
    d=q[q.zipf==z].sort_values('mean'); good=d.pairs>1; dd=d[good]; xx=np.arange(3)[good.to_numpy()]+(h-1)*.15; y=dd[m+'_benefit_mean']*scale; lo=dd[m+'_ci_low']*scale; hi=dd[m+'_ci_high']*scale
    ax.errorbar(xx,y,yerr=[y-lo,hi-y],fmt=['o','s','^'][h],capsize=3,label=f'Zipf = {z:.1f}',linestyle='none');
    for ix,yy,n in zip(xx,y,dd.pairs):
     if n<10: ax.annotate(f'n = {n}',(ix,yy),xytext=(3,6),textcoords='offset points',fontsize=8)
    # Missing pairs are described in the LaTeX captions, avoiding overlap.
   ax.margins(y=.10);ax.axhline(0,color='.5',lw=.8);ax.set_title(f'({chr(97+2*i+j)}) Topology {top}' if i==0 else f'({chr(97+2*i+j)})');ax.set_ylabel(lab if j==0 else '');
   if m=='delay_s': ax.set_ylim(-200,450)
   if m=='hit_pct': ax.set_ylim(-3,8)
   if m=='traffic_Gbit': ax.margins(y=.18)
   ax.grid(axis='y',alpha=.2);ax.set_xticks(range(3),['100','500','1000']);
   if i==len(ms)-1:ax.set_xlabel('Mean requests per locality')
 handles,labels0=axs[0,0].get_legend_handles_labels();f.legend(handles,labels0,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01));f.tight_layout(rect=[0,0,1,.94]);save(f,name)
f,axs=plt.subplots(1,2,figsize=(8,3.25));x=np.arange(4); width=.34
for j,method in enumerate(methods):
 v=F[F.method==method].sort_values(['topology','window']);axs[0].bar(x+(j-.5)*width,v['sum']/v['count']*100,width,label=['GRASP','DEPO'][j]);
axs[0].set_xticks(x,['T1\n600 s','T1\n3600 s','T2\n600 s','T2\n3600 s']);axs[0].set_ylabel('Feasibility rate (%)');axs[0].set_ylim(0,119);axs[0].set_title('(a) Feasibility rate');axs[0].set_xlabel('Topology / planning interval')
for j,method in enumerate(['GRASP','DEPO']):
 v=T[(T.method==method)&((T.alpha==.2) if j==0 else T.alpha.isna())].sort_values(['topology','mean']);axs[1].bar(x+(j-.5)*width,v.median_ms,width,label=method)
axs[1].set_xticks(x,['T1\n100','T1\n500','T2\n100','T2\n500']);axs[1].set_ylabel('Median execution time (ms)');axs[1].set_xlabel('Topology / mean request load');axs[1].set_title('(b) Computational time');axs[1].set_ylim(0,750)
for j,ax in enumerate(axs):
 for k,c in enumerate(ax.containers): ax.bar_label(c,fmt='%.1f' if j==0 else '%.0f',padding=2+6*k if j==0 else 2,fontsize=7.5)
for ax in axs:ax.grid(axis='y',alpha=.2)
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False);f.tight_layout(rect=[0,0,1,.9]);save(f,'fig7_success_runtime')
print('paired',len(V),'primary',len(V[V.window==3600]),'dominance',((V.delay_s_benefit>=-1e-8)&(V.traffic_Gbit_benefit>=-1e-8)).sum());print(R.to_string(index=False));print(S[(S.topology==2)&(S.window==3600)&(S.zipf==1)].to_string(index=False));print('ILP statuses',full.groupby(['stage1_status','stage2_status'],dropna=False).size())
