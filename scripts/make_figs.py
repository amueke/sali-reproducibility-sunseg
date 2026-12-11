import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666',
 'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.axisbelow':True,'legend.frameon':False})
C={'SALI':'#257de0','HN':'#f47230','PNS+':'#00b894'}; GRAY='#9c9c9c'; TXT='#191919'
LBL={'SALI':'SALI','HN':'SALI + hard negatives','PNS+':'PNS+'}
def save(f,n): f.savefig(f'figs/{n}.png',dpi=300,bbox_inches='tight'); f.savefig(f'figs/{n}.pdf',bbox_inches='tight'); plt.close(f)

# ---------- Fig 1: small-flat vs other failure rate, all models (SUN-SEG Hard-Unseen)
s=pd.read_csv('summary_by_set.csv')
def agg(prefix,name):
    r=s[s.set.str.match(prefix)]; return dict(name=name,sf=r.fail_sf.mean(),ot=r.fail_other.mean())
rows=[agg(r'SALI:s20\d\d_best','SALI (best, 3 seeds)'),agg(r'SALI:s20\d\d_final','SALI (final, 3 seeds)'),
      agg(r'PNSPlus_own','PNS+ (our inference)')]
for _,r in s[s.set.str.startswith('bench:')&~s.set.str.contains('MIR-PNS', regex=False)].iterrows():
    rows.append(dict(name=r.set.split('-',2)[-1].replace('23DCNN','2/3D'),sf=r.fail_sf,ot=r.fail_other))
d=pd.DataFrame(rows).sort_values('ot',ascending=True).reset_index(drop=True)
f,ax=plt.subplots(figsize=(6.3,4.2))
y=np.arange(len(d))
ax.hlines(y,d.ot,d.sf,color='#cfcfcf',lw=2,zorder=1)
ax.scatter(d.ot,y,s=28,color=GRAY,zorder=2,label='Other polyps',edgecolor='white',lw=1)
ax.scatter(d.sf,y,s=28,color=C['SALI'],zorder=3,label='Small, flat polyps (Paris IIa, ≤ 7 mm)',edgecolor='white',lw=1)
for i,r in d.iterrows(): ax.text(max(r.sf,r.ot)+1.5,i,f'×{r.sf/r.ot:.1f}',va='center',fontsize=7,color='#666666')
ax.set_yticks(y); ax.set_yticklabels(d.name); ax.set_xlabel('Failure rate on SUN-SEG Hard-Unseen (% of frames with Dice < 0.5)')
ax.set_xlim(0,108); ax.grid(axis='y',visible=False)
ax.legend(loc='lower right',fontsize=7.5)
save(f,'fig1_smallflat_all_models')

# ---------- Fig 2: failure rate by polyp size, SUN-SEG vs PolypGen
sun={'SALI':[63.5,8.5,7.1],'HN':[61.8,8.8,9.2],'PNS+':[66.7,23.2,26.4]}
pg=pd.read_csv('perframe_polypgen_v4.csv.gz')
pg['model']=np.select([pg.set=='PNSPlus',pg.set.str.startswith('raw_h3')],['PNS+','HN'],np.where(pg.set.str.startswith('raw_s'),'SALI','x'))
pg['ckpt']=np.where(pg.set=='PNSPlus','best',pg.set.str.split('_').str[-1])
P=pg[(pg.model!='x')&(pg.split=='Positive')&(pg.gt_frac>0)].copy(); P['fail']=P.dice<.5
P['bin']=pd.cut(P.gt_frac,[0,.01,.05,1],labels=['< 1%','1–5%','> 5%'])
Pb=P[P.ckpt=='best']
pgr=Pb.groupby(['model','set','bin'],observed=True).fail.mean().groupby(['model','bin'],observed=True).agg(['mean','std'])*100
f,axs=plt.subplots(1,2,figsize=(6.3,2.6),sharey=True)
bins=['< 1%','1–5%','> 5%']; w=0.26; x=np.arange(3)
for k,m in enumerate(['SALI','HN','PNS+']):
    axs[0].bar(x+(k-1)*w,sun[m],w*0.92,color=C[m],label=LBL[m])
    mu=[pgr.loc[(m,b),'mean'] for b in bins]; sd=[pgr.loc[(m,b),'std'] for b in bins]
    axs[1].bar(x+(k-1)*w,mu,w*0.92,color=C[m],yerr=None if m=='PNS+' else sd,error_kw=dict(lw=0.8,capsize=2,ecolor='#444444'))
for a,t in zip(axs,['a  SUN-SEG Hard-Unseen','b  PolypGen (external)']):
    a.set_xticks(x); a.set_xticklabels(bins); a.set_xlabel('Polyp area (% of image)'); a.set_title(t,loc='left',fontsize=8.5,color=TXT); a.grid(axis='x',visible=False); a.set_ylim(0,100)
axs[0].set_ylabel('Failure rate (% of frames)')
axs[0].legend(fontsize=7,loc='upper right')
save(f,'fig2_failure_by_size')

# ---------- Fig 3: Dice by frame gap
idx=pd.read_csv('polypgen_index.csv'); idx['split']=idx.split.str.capitalize()
g=idx[idx.split=='Positive'].sort_values(['seq','idx']).groupby('seq').orig_frame_no.apply(lambda v: np.median(np.diff(v.values))).rename('gap').reset_index()
g['gc']=pd.cut(g.gap,[0,4.5,15,1000],labels=['≤ 4','6–12','20–80'])
Q=P.merge(g,on='seq')
f,ax=plt.subplots(figsize=(3.3,2.6))
for m,ck,ls in [('SALI','best','-'),('SALI','final','--'),('HN','best','-'),('PNS+','best','-')]:
    q=Q[(Q.model==m)&(Q.ckpt==ck)].groupby(['set','gc'],observed=True).dice.mean().groupby('gc',observed=True).mean()*100
    ax.plot(range(3),q.values,ls,marker='o',ms=5,lw=2,color=C[m],label=LBL[m]+(' (final)' if ck=='final' else ''),mec='white',mew=1)
ax.set_xticks(range(3)); ax.set_xticklabels(['≤ 4\n(13 seq.)','6–12\n(6 seq.)','20–80\n(4 seq.)'])
ax.set_xlabel('Median gap between annotated frames'); ax.set_ylabel('Mean Dice on PolypGen (%)'); ax.set_ylim(0,85); ax.grid(axis='x',visible=False)
ax.legend(fontsize=6.5,loc='lower left',handlelength=3)
save(f,'fig3_frame_gap')

# ---------- Fig 4: polyp-free frames
E=pg[(pg.model!='x')&(pg.gt_frac==0)].copy()
cuts=[0.005,0.01,0.05]
res={}
for m in ['SALI','HN','PNS+']:
    e=E[(E.model==m)&(E.ckpt=='best')]
    res[m]=[(e.groupby('set').pred_frac.apply(lambda v:(v>c).mean()).mean()*100, e.groupby('set').pred_frac.apply(lambda v:(v>c).mean()).std()*100) for c in cuts]
f,axs=plt.subplots(1,2,figsize=(6.3,2.7),gridspec_kw=dict(width_ratios=[1.1,1]))
x=np.arange(3)
for k,m in enumerate(['SALI','HN','PNS+']):
    mu=[a for a,b in res[m]]; sd=[b if m!='PNS+' else 0 for a,b in res[m]]
    axs[0].bar(x+(k-1)*w,mu,w*0.92,color=C[m],label=LBL[m],yerr=None if m=='PNS+' else sd,error_kw=dict(lw=0.8,capsize=2,ecolor='#444444'))
axs[0].set_xticks(x); axs[0].set_xticklabels(['> 0.5%','> 1%','> 5%']); axs[0].set_xlabel('Predicted area on a polyp-free frame (% of image)')
axs[0].set_ylabel('Polyp-free frames with a false region (%)'); axs[0].set_ylim(0,100); axs[0].grid(axis='x',visible=False)
axs[0].set_title('a  4,790 polyp-free PolypGen frames',loc='left',fontsize=8.5)
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=7.5,bbox_to_anchor=(0.5,1.08))
# b: per sequence paired, best ckpts, >1%
E['fp']=E.pred_frac>0.01
sq=E[E.ckpt=='best'].groupby(['seq','model','set']).fp.mean().groupby(['seq','model']).mean().unstack()*100
sq=sq.sort_values('SALI')
yy=np.arange(len(sq))
axs[1].hlines(yy,sq.HN,sq.SALI,color='#d9d9d9',lw=1.2)
axs[1].scatter(sq.SALI,yy,s=12,color=C['SALI'],label='SALI',zorder=3)
axs[1].scatter(sq.HN,yy,s=12,color=C['HN'],label='SALI + hard negatives',zorder=3)
axs[1].set_yticks([]); axs[1].set_ylabel('Sequences (43), sorted by SALI'); axs[1].set_xlabel('Frames with a false region > 1% (%)')
axs[1].set_xlim(-2,102); axs[1].grid(axis='y',visible=False)
axs[1].set_title('b  Per sequence: −42 points (95% CI −48 to −37)',loc='left',fontsize=8.5)
save(f,'fig4_polyp_free_frames')

# ---------- Fig 5: trade-off Dice vs FP
pts=[]
for st,grp in pg[pg.model!='x'].groupby('set'):
    pos=grp[(grp.split=='Positive')&(grp.gt_frac>0)]; emp=grp[grp.gt_frac==0]
    pts.append(dict(set=st,model=grp.model.iloc[0],ckpt=grp.ckpt.iloc[0],seed=(__import__('re').search(r's(\d{4})',st).group(1) if st!='PNSPlus' else ''),dice=pos.dice.mean()*100,fp=(emp.pred_frac>0.01).mean()*100))
pts=pd.DataFrame(pts)
f,ax=plt.subplots(figsize=(4.2,3.2))
for m in ['SALI','HN']:
    t=pts[pts.model==m]
    for sd in t.seed.unique():
        b=t[(t.seed==sd)&(t.ckpt=='best')].iloc[0]; fi=t[(t.seed==sd)&(t.ckpt=='final')].iloc[0]
        ax.annotate('',xy=(b.fp,b.dice),xytext=(fi.fp,fi.dice),arrowprops=dict(arrowstyle='->',color=C[m],lw=1,alpha=0.6))
    ax.scatter(t[t.ckpt=='final'].fp,t[t.ckpt=='final'].dice,s=34,facecolor='white',edgecolor=C[m],lw=1.5,zorder=3)
    ax.scatter(t[t.ckpt=='best'].fp,t[t.ckpt=='best'].dice,s=34,color=C[m],edgecolor='white',lw=1,zorder=4,label=LBL[m])
p=pts[pts.model=='PNS+'].iloc[0]
ax.scatter(p.fp,p.dice,s=40,color=C['PNS+'],marker='D',edgecolor='white',lw=1,zorder=4,label='PNS+')
ax.scatter([],[],s=34,facecolor='white',edgecolor='#666666',label='final checkpoint (open)')
ax.set_xlabel('Polyp-free frames with a false region > 1% (%)'); ax.set_ylabel('Mean Dice on frames with a polyp (%)')
ax.set_xlim(0,100); ax.set_ylim(40,72)
ax.legend(fontsize=6.8,loc='lower right')
ax.text(2,70.5,'better ↖',fontsize=7,color='#666666')
save(f,'fig5_tradeoff')
print(pts.round(1).to_string()); print(d.round(1).to_string())
