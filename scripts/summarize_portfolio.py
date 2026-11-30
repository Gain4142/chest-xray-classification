"""Audit 27 completed runs and build reproducible portfolio comparison tables."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'outputs/reports'
SOURCES = [
    ('baseline_3seeds_8ep/records', None),
    ('vit_lastblock_3seeds/records', 'ViT last block / constant'),
    ('vit_frozen_warmcos_3seeds/records', 'ViT frozen / warmup cosine'),
    ('vit_clahe_3seeds/records', 'ViT frozen / CLAHE'),
    ('vit_clahe_posweight3_3seeds/records', 'ViT frozen / CLAHE / pos_weight 3'),
    ('vit_additional_9runs/records/vit_lastblock_warmcos_8ep_ap_v1', 'ViT last block / warmup cosine'),
    ('vit_additional_9runs/records/vit_llrd_constant_8ep_ap_v1', 'ViT LLRD / constant'),
    ('vit_additional_9runs/records/vit_llrd_warmcos_8ep_ap_v1', 'ViT LLRD / warmup cosine'),
]


def main():
    out = REPORTS / 'portfolio'
    out.mkdir(exist_ok=True)
    rows, histories, files = [], [], []
    cohorts = None
    for source,label in SOURCES:
        source_path = REPORTS / source
        comparison = pd.read_csv(source_path/'comparison.csv')
        for _, entry in comparison.iterrows():
            run = source_path/f'{entry.model}_seed{entry.seed}'
            c = json.loads((run/'config.json').read_text())
            complete = json.loads((run/'completed.json').read_text())
            history = pd.read_csv(run/'history.csv')
            assert history.epoch.tolist() == list(range(1,9))
            assert complete['epochs'] == 8 and not c['smoke'] and not c['augmentation']
            assert c['selection_metric'] == 'auprc' and c['optimizer']=='adam' and c['batch_size']==8
            assert c['train_images']==4076 and c['val_images']==16872
            if cohorts is None: cohorts = c['manifest_sha256']
            assert c['manifest_sha256']==cohorts
            best = history.loc[history.val_auprc.idxmax()]
            assert int(best.epoch)==int(entry.best_epoch)
            assert np.isclose(best.val_auprc,entry.val_average_precision,atol=1e-12,rtol=0)
            assert np.isclose(best.val_auroc,entry.val_auroc,atol=1e-12,rtol=0)
            assert np.isclose(history.seconds.sum()/60,entry.training_and_validation_minutes,atol=1e-8,rtol=0)
            name = label or ('DenseNet frozen / constant' if entry.model=='densenet' else 'ViT frozen / constant')
            row = dict(setting=name,experiment_id=source_path.name if source_path.name!='records' else Path(c['output_root']).name,model=c['model'],seed=int(c['seed']),best_epoch=int(best.epoch),val_auroc=float(best.val_auroc),val_average_precision=float(best.val_auprc),minutes=float(history.seconds.sum()/60),lr=c['lr'],scheduler=c.get('scheduler','constant'),vit_training=c.get('vit_training','last_block' if c.get('vit_last_block') else 'frozen'),clahe=c['clahe'],pos_weight=c['pos_weight'],source=source)
            rows.append(row)
            history['setting']=name; history['seed']=c['seed']; histories.append(history)
            for filename in ['config.json','history.csv','completed.json']:
                p=run/filename
                files.append({'path':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    runs = pd.DataFrame(rows)
    assert len(runs)==27 and runs.groupby('setting').seed.apply(lambda s:set(s)=={42,123,2026}).all()
    runs.to_csv(out/'all_runs.csv',index=False)
    pd.concat(histories,ignore_index=True).to_csv(out/'all_histories.csv',index=False)
    summary = runs.groupby('setting').agg(runs=('seed','size'),ap_mean=('val_average_precision','mean'),ap_sd=('val_average_precision','std'),auroc_mean=('val_auroc','mean'),auroc_sd=('val_auroc','std'),minutes_mean=('minutes','mean')).sort_values('ap_mean',ascending=False).reset_index()
    summary.to_csv(out/'comparison_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,6))
    for i,row in summary.iterrows():
        ax.errorbar(row.ap_mean,i,xerr=row.ap_sd,fmt='o',color='black',capsize=4)
        for seed,color in zip([42,123,2026],['#1f77b4','#ff7f0e','#2ca02c']):
            score=runs[(runs.setting==row.setting)&(runs.seed==seed)].val_average_precision.iloc[0]
            ax.scatter(score,i+.12,s=22,color=color,label=f'seed {seed}' if i==0 else None)
    ax.set_yticks(range(len(summary)),summary.setting); ax.invert_yaxis()
    ax.set(xlabel='Validation average precision (AP)',title='9 settings / 27 runs | mean +/- sample SD across 3 seeds')
    ax.grid(axis='x',alpha=.25); ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(out/'experiment_comparison.png',dpi=160); plt.close(fig)
    all_history=pd.concat(histories,ignore_index=True)
    selected=['ViT frozen / constant','ViT frozen / CLAHE / pos_weight 3','ViT last block / constant','ViT LLRD / constant','ViT LLRD / warmup cosine']
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    for name in selected:
        h=all_history[all_history.setting==name].groupby('epoch')[['train_loss','val_loss','val_auprc']].mean()
        for ax,key in zip(axes,['train_loss','val_loss','val_auprc']): ax.plot(h.index,h[key],marker='.',label=name)
    for ax,title in zip(axes,['Training objective (3-seed mean)','Validation objective (3-seed mean)','Validation AP (3-seed mean)']):
        ax.set(title=title,xlabel='Epoch'); ax.grid(alpha=.2)
    axes[0].set_yscale('log')
    axes[1].legend(fontsize=7)
    fig.suptitle('Weighted and unweighted BCE objectives have different scales; use AP for selection',fontsize=11)
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=160); plt.close(fig)
    audit={'runs':len(runs),'settings':len(summary),'epochs_per_run':8,'seeds':[42,123,2026],'cohort_hashes':cohorts,'checks':'completion, contiguous epochs, best AP row, AUROC, timing, fixed cohorts, no smoke, common Adam/batch8/no augmentation','sources':files}
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))


if __name__=='__main__': main()
