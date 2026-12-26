"""The README chart. usage: chart.py <page tag> [older page tag]"""
import sys,json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=json.load(open('results.json')); new=R[sys.argv[1]]['places']; old=R[sys.argv[2]]['places'] if len(sys.argv)>2 else {}; P=[('Shenzhen','Shenzhen, China'),('Montgomery','Montgomery, US'),('Delhi','Delhi, India'),('Pakistan','Pakistan'),('Brazil','Brazil')]
plt.rcParams.update({'font.family':['Helvetica Neue','Arial'],'font.size':12}); f,a=plt.subplots(figsize=(9,4.6),dpi=200); f.subplots_adjust(left=.2,right=.94,top=.7,bottom=.12); ink,soft='#191919','#666666'
for i,(k,_) in enumerate(P):
    n,o=new[k],old.get(k)
    if o: a.plot(o['auc'],i,'o',ms=9,color='#b9b9b9',mec='white',mew=2,zorder=3,clip_on=False)
    a.plot([n['lo'],n['hi']],[i,i],lw=2,color='#257de0',alpha=.45,solid_capstyle='round',zorder=2); a.plot(n['auc'],i,'o',ms=10,color='#257de0',mec='white',mew=2,zorder=4,clip_on=False); a.text(1.012,i,f"{n['auc']:.2f}",va='center',color=ink,fontsize=13)
a.set_yticks(range(len(P)),[f'{l}\n' for _,l in P]); a.set_yticklabels([l for _,l in P],color=ink,fontsize=13); a.invert_yaxis(); a.set_xlim(.5,1); a.set_ylim(len(P)-.5,-.5); a.set_xticks([.5,.6,.7,.8,.9,1],['0.5\nguessing','0.6','0.7','0.8','0.9','1.0\nperfect'],color=soft); a.tick_params(length=0); a.grid(axis='x',color='#e6e6e6',lw=1); a.set_axisbelow(True); [s.set_visible(False) for s in a.spines.values()]
f.text(.02,.93,'TB or not: five places the model never trained on',fontsize=17,color=ink); f.text(.02,.865,'AUC, the chance that a TB X-ray scores higher than one without TB. Lines show the 95% range.',color=soft)
f.text(.045,.785,'New model',color=ink); old and f.text(.215,.785,'First model on the page',color=ink); b=f.add_axes([0,0,1,1],facecolor='none'); b.axis('off'); b.set_xlim(0,1); b.set_ylim(0,1); b.plot(.03,.795,'o',ms=10,color='#257de0'); old and b.plot(.2,.795,'o',ms=9,color='#b9b9b9'); f.savefig('results.png',facecolor='white')
