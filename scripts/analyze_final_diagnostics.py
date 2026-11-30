"""Descriptive diagnostics of the fixed final model; no calibration fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import brier_score_loss, log_loss
from scripts.analyze_final_predictions import metrics

ROOT = Path(__file__).resolve().parents[1]

def main():
    base = ROOT / 'outputs/reports/final_evaluation'
    out = base / 'diagnostics'
    out.mkdir(exist_ok=True)
    selection = json.loads((base/'records/threshold_selection.json').read_text())
    threshold = selection['threshold']
    frames = {s: pd.read_csv(base/f'records/{s}_evaluation/predictions.csv', dtype={'Patient ID':str}) for s in ('val','test')}
    prior = float(frames['val'].pneumonia.mean())
    calibration = {}
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    for split, d in frames.items():
        d['bin'] = np.minimum((d.score * 10).astype(int),9)
        bins = d.groupby('bin').agg(images=('score','size'), positives=('pneumonia','sum'),mean_score=('score','mean'),observed_rate=('pneumonia','mean')).reset_index()
        bins.to_csv(out/f'{split}_calibration_bins.csv',index=False)
        ece = float((bins.images * abs(bins.mean_score-bins.observed_rate)).sum()/len(d))
        calibration[split] = dict(images=len(d),prevalence=float(d.pneumonia.mean()),mean_score=float(d.score.mean()),brier=float(brier_score_loss(d.pneumonia,d.score)),log_loss=float(log_loss(d.pneumonia,d.score)),ece_10_uniform=ece,validation_prior_baseline_brier=float(brier_score_loss(d.pneumonia,np.full(len(d),prior))))
        axes[0].plot(bins.mean_score,bins.observed_rate,'o-',label=split)
        axes[1].hist(d.score,bins=np.linspace(0,1,31),density=True,histtype='step',label=split)
    axes[0].plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    axes[0].set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',xlim=(0,1),ylim=(0,1),title='Reliability (10 uniform bins)')
    axes[1].set(xlabel='Model score',ylabel='Density',title='Score distribution')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=160); plt.close(fig)
    meta = pd.read_csv(ROOT/'data/raw/Data_Entry_2017.csv',usecols=['Image Index','Patient Age','Patient Gender','View Position'])
    d = frames['test'].merge(meta,on='Image Index',validate='one_to_one',how='left',indicator=True)
    assert d['_merge'].eq('both').all()
    age = pd.to_numeric(d['Patient Age'],errors='coerce')
    d['age_group'] = np.select([age.between(0,39),age.between(40,59),age.between(60,120)],['<40','40-59','60+'],default='Unknown/invalid')
    rows=[]
    for attribute in ['View Position','Patient Gender','age_group']:
        for group, g in d.groupby(attribute,dropna=False):
            y=g.pneumonia.to_numpy(); score=g.score.to_numpy()
            point=metrics(y,score,threshold) if len(np.unique(y))==2 else {}
            pred=score>=threshold
            rows.append(dict(attribute=attribute,group=str(group),images=len(g),patients=g['Patient ID'].nunique(),positives=int(y.sum()),prevalence=float(y.mean()),tp=int(((y==1)&pred).sum()),fn=int(((y==1)&~pred).sum()),fp=int(((y==0)&pred).sum()),tn=int(((y==0)&~pred).sum()),**point))
    subgroup=pd.DataFrame(rows)
    subgroup.to_csv(out/'test_subgroups.csv',index=False)
    pred=d.score>=threshold
    d['outcome']=np.select([(d.pneumonia==1)&pred,(d.pneumonia==0)&pred,(d.pneumonia==1)&~pred],['TP','FP','FN'],default='TN')
    d.drop(columns=['bin','_merge']).to_csv(out/'test_cases.csv',index=False)
    chosen=[]
    for outcome in ['TP','FN','FP','TN']:
        chosen.append(d[d.outcome==outcome].sort_values(['score','Image Index'],ascending=[outcome in ['FN','TN'],True]).drop_duplicates('Patient ID').head(3))
    cases=pd.concat(chosen)
    cases.drop(columns=['bin','_merge']).to_csv(out/'selected_cases.csv',index=False)
    fig,axes=plt.subplots(4,3,figsize=(12,16))
    for ax,(_,case) in zip(axes.flat,cases.iterrows()):
        with Image.open(ROOT/'data/raw/images'/case['Image Index']) as im:
            ax.imshow(im.convert('L'),cmap='gray')
        ax.set_title(f"{case.outcome} | label={case.pneumonia} | score={case.score:.3f}\n{case['Image Index']} | {case['View Position']}",fontsize=10)
        ax.axis('off')
    fig.suptitle('Purposefully selected extremes; 3 distinct patients per outcome\nPositive = dataset Pneumonia label, negative does not mean healthy',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(out/'error_cases.png',dpi=130); plt.close(fig)
    result={'calibration':calibration,'threshold':threshold,'age_invalid_images':int((~age.between(0,120)).sum()),'subgroups':rows,'case_selection':'TP/FP highest scores; FN/TN lowest scores; distinct patients within each outcome; not representative random sampling','calibration_applied':False}
    (out/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
