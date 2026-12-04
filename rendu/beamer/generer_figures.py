from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
OUT.mkdir(exist_ok=True)
p=pd.read_csv(ROOT/'outputs/predictions_test.csv',parse_dates=['date_cible'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#173044','text.color':'#173044','axes.edgecolor':'#A4B2BD','figure.facecolor':'white','axes.facecolor':'white','savefig.bbox':'tight'})
TEAL='#007F86'; NAVY='#173044'; GOLD='#C88628'
# Season assignment learned from rainfall in the initial training block, as in notebook.
d=pd.read_csv(ROOT/'data/processed/solar_daily_clean.csv',parse_dates=['DATE']).set_index('DATE')
r=d.loc['1984-01-30':'2013-06-03','PRECTOTCORR'].dropna()
r=r.groupby(r.index.month).mean()*30.4
f=r/r.sum(); seasons=f.apply(lambda x:'Sèche' if x<.02 else ('Pluvieuse' if x>=.08 else 'Transition'))
p['saison']=p.date_cible.dt.month.map(seasons)
fig,ax=plt.subplots(figsize=(10.8,3.9))
x=np.arange(3); labels=['Sèche','Transition','Pluvieuse']
for name,offset,col in [('Persistance',-.18,'#B9C7D0'),('Gradient boosting',.18,TEAL)]:
 vals=[np.abs(g.reference-g[name]).mean() for season in labels for _,g in [(season,p[p.saison==season])]]
 bars=ax.bar(x+offset,vals,.34,color=col,label='XGBoost' if name=='Gradient boosting' else name)
 ax.bar_label(bars,labels=[f'{v:.3f}'.replace('.',',') for v in vals],padding=4,fontsize=12)
ax.set_xticks(x,labels);ax.set_ylim(0,1.6);ax.set_ylabel('MAE (kWh/m²/jour)');ax.legend(frameon=False,ncol=2,loc='upper left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(OUT/'saisons.pdf');plt.close(fig)
s=p[p.date_cible.between('2025-06-01','2025-09-30')]
fig,ax=plt.subplots(figsize=(11.5,4))
ax.plot(s.date_cible,s.reference,color=NAVY,lw=1.3,label='Référence NASA POWER')
ax.plot(s.date_cible,s['Gradient boosting'],color=GOLD,lw=1.8,label='Prévision XGBoost')
ax.set_ylabel('Irradiation (kWh/m²/jour)');ax.set_ylim(0,8.5);ax.set_xlim(s.date_cible.min(),s.date_cible.max());ax.xaxis.set_major_locator(mdates.MonthLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'));ax.legend(frameon=False,ncol=2,loc='upper center');ax.grid(alpha=.15)
fig.tight_layout();fig.savefig(OUT/'prevision_2025.pdf');plt.close(fig)
print('Figures générées :',OUT)
