"""Audit fixed-cohort predictions and bootstrap test metrics by patient.

No inference, fitting, threshold tuning on test or checkpoint selection occurs here.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, scores, threshold, weights=None):
    if weights is None:
        weights = np.ones(len(y))
    positive = scores >= threshold
    tp = float(weights[(y == 1) & positive].sum())
    fn = float(weights[(y == 1) & ~positive].sum())
    fp = float(weights[(y == 0) & positive].sum())
    tn = float(weights[(y == 0) & ~positive].sum())
    def ratio(a, b):
        return a / b if b else float('nan')
    return {
        'auroc': float(roc_auc_score(y, scores, sample_weight=weights)),
        'average_precision': float(average_precision_score(y, scores, sample_weight=weights)),
        'sensitivity': ratio(tp, tp + fn), 'specificity': ratio(tn, tn + fp),
        'ppv': ratio(tp, tp + fp), 'npv': ratio(tn, tn + fn),
        'f1': ratio(2 * tp, 2 * tp + fp + fn),
        'positive_call_rate': ratio(tp + fp, tp + fn + fp + tn),
    }


def analyze(archive, output, n_bootstrap=1000, seed=42):
    if n_bootstrap < 100:
        raise ValueError('Use at least 100 bootstrap replicates')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames = {}
    summaries = {}
    with ZipFile(archive) as package:
        if package.testzip() is not None:
            raise ValueError('Damaged transfer ZIP')
        selection = json.loads(package.read('threshold_selection.json'))
        config = json.loads(package.read('config.json'))
        expected_checkpoint = json.loads((ROOT / 'outputs/reports/portfolio/checkpoint_verification.json').read_text())['selected']['sha256']
        if selection['checkpoint_sha256'] != expected_checkpoint:
            raise ValueError('Checkpoint identity differs from the backed-up final model')
        threshold = selection['threshold']
        if config['seed'] != 123 or config['pos_weight'] != 3 or not config['clahe']:
            raise ValueError('Unexpected final recipe')
        records = output / 'records'
        for split in ('val', 'test'):
            name = f'{split}_evaluation/predictions.csv'
            data = package.read(name)
            if split == 'val' and hashlib.sha256(data).hexdigest() != selection['validation_predictions_sha256']:
                raise ValueError('Validation predictions differ from threshold selection')
            frame = pd.read_csv(io.BytesIO(data), dtype={'Patient ID': str})
            summary = json.loads(package.read(f'{split}_evaluation/metrics.json'))
            manifest = ROOT / f'data/processed/reduced_train_full_eval_qc/{split}.csv'
            fixed = pd.read_csv(manifest, dtype={'Patient ID': str})
            keys = ['Image Index', 'Patient ID', 'pneumonia']
            if not frame[keys].equals(fixed[keys]):
                raise ValueError(f'{split}: image/label/patient order differs from fixed cohort')
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != summary['manifest_sha256']:
                raise ValueError('Cohort manifest hash mismatch')
            if (summary['checkpoint_epoch'] != selection['checkpoint_epoch'] or summary['split'] != split
                or len(frame) != summary['images'] or frame['Patient ID'].nunique() != summary['patients']
                or frame.pneumonia.sum() != summary['positive_images']
                or not frame.score.between(0, 1).all() or frame['Image Index'].duplicated().any()):
                raise ValueError('Invalid predictions or summary')
            point = metrics(frame.pneumonia.to_numpy(), frame.score.to_numpy(), threshold)
            for key in ('auroc','average_precision'):
                if not np.isclose(point[key], summary[key], rtol=0, atol=1e-12):
                    raise ValueError(f'{split}: metric reproduction failure')
            frames[split] = frame
            summaries[split] = {**summary, 'operating_point': point}
        if set(frames['val']['Patient ID']) & set(frames['test']['Patient ID']):
            raise ValueError('Validation/test patients overlap')
        train = pd.read_csv(ROOT / 'experiments/splits/train.csv', dtype={'Patient ID':str})
        if set(train['Patient ID']) & set(frames['test']['Patient ID']):
            raise ValueError('Train/test patients overlap')
        validation = frames['val']
        _, sensitivity, thresholds = roc_curve(validation.pneumonia, validation.score, drop_intermediate=False)
        chosen = thresholds[np.isfinite(thresholds) & (sensitivity >= .95)].max()
        if chosen != threshold:
            raise ValueError('Recorded validation threshold does not reproduce')
        for name in package.namelist():
            target = (records / name).resolve()
            if not target.is_relative_to(records.resolve()):
                raise ValueError('Unsafe archive path')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(package.read(name))

    frame = frames['test']
    y = frame.pneumonia.to_numpy()
    scores = frame.score.to_numpy()
    cm = confusion_matrix(y, scores >= threshold, labels=[0,1])
    val_cm = confusion_matrix(validation.pneumonia, validation.score >= threshold, labels=[0,1])
    for key, value in zip(('tn','fp','fn','tp'), val_cm.ravel()):
        if selection['validation'][key] != int(value):
            raise ValueError('Validation threshold confusion matrix mismatch')
    codes, patients = pd.factorize(frame['Patient ID'], sort=True)
    rng = np.random.default_rng(seed)
    draws = []
    for i in range(n_bootstrap):
        # Uniformly sample patients with replacement, retaining ALL images per draw.
        # Integer image weights are mathematically equivalent to repeating whole clusters.
        sampled = rng.integers(0, len(patients), size=len(patients))
        weights = np.bincount(sampled, minlength=len(patients))[codes]
        if weights[y == 1].sum() == 0 or weights[y == 0].sum() == 0:
            continue
        draws.append(metrics(y, scores, threshold, weights))
        if (i + 1) % 200 == 0:
            print(f'Patient bootstrap {i+1}/{n_bootstrap}', flush=True)
    bootstrap = pd.DataFrame(draws)
    if len(bootstrap) < .95 * n_bootstrap:
        raise ValueError('Too many bootstrap replicates lacked both classes')
    point = summaries['test']['operating_point']
    intervals = {key: {'value': point[key], 'ci95_low': float(bootstrap[key].quantile(.025)),
                       'ci95_high': float(bootstrap[key].quantile(.975))} for key in point}
    result = {
        'model': 'Frozen ViT + CLAHE + BCE pos_weight=3', 'seed': 123,
        'checkpoint_epoch': selection['checkpoint_epoch'],
        'checkpoint_sha256': selection['checkpoint_sha256'], 'threshold': threshold,
        'images':len(frame), 'patients':len(patients), 'positive_images':int(y.sum()),
        'prevalence':float(y.mean()), 'confusion_matrix':dict(zip(('tn','fp','fn','tp'),map(int,cm.ravel()))),
        'test_metrics':intervals, 'validation':summaries['val'],
        'bootstrap':{'unit':'patient', 'requested_replicates':n_bootstrap,'valid_replicates':len(bootstrap),
                     'seed':seed,'method':'unstratified patient-cluster percentile bootstrap',
                     'scope':'Image-level metrics with patient clustering; checkpoint and validation threshold fixed. '
                             'Does not include training, model-selection or threshold-selection uncertainty.'},
        'audit':{'fixed_manifests_match':True, 'patient_splits_disjoint':True,
                 'reported_metrics_reproduced':True,'validation_threshold_reproduced':True},
    }
    (output/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    bootstrap.to_csv(output/'bootstrap_samples.csv',index=False)
    pd.DataFrame([{'metric':k,**v} for k,v in intervals.items()]).to_csv(output/'metrics_with_ci.csv',index=False)
    plot(frame, threshold, cm, result, output)
    print(json.dumps(result, indent=2))
    return result


def plot(frame, threshold, cm, result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    y, s = frame.pneumonia, frame.score
    fig, axes = plt.subplots(1,3,figsize=(14,4.3))
    fpr,tpr,_ = roc_curve(y,s)
    axes[0].plot(fpr,tpr,label=f"AUROC={result['test_metrics']['auroc']['value']:.4f}")
    axes[0].plot([0,1],[0,1],'--',color='gray')
    op=result['test_metrics']
    axes[0].scatter(1-op['specificity']['value'],op['sensitivity']['value'],label='Fixed validation cutoff')
    axes[0].set(title='Test ROC',xlabel='False positive rate',ylabel='Sensitivity');axes[0].legend(fontsize=8)
    precision,recall,_ = precision_recall_curve(y,s)
    axes[1].plot(recall,precision,label=f"AP={op['average_precision']['value']:.4f}")
    axes[1].axhline(y.mean(),linestyle='--',color='gray',label=f'Prevalence={y.mean():.2%}')
    axes[1].set(title='Test PR (precision axis: 0 to 0.08)',xlabel='Recall',ylabel='Precision',ylim=(0,.08));axes[1].legend(fontsize=8)
    axes[2].imshow(cm/cm.sum(axis=1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
    for (i,j),value in np.ndenumerate(cm):
        axes[2].text(j,i,f'{value:,}\n({value/cm[i].sum():.1%} of row)',ha='center',va='center',
                     color='white' if value/cm[i].sum()>.5 else 'black')
    axes[2].set(xticks=[0,1],yticks=[0,1],xticklabels=['Negative','Positive'],yticklabels=['Negative','Positive'],
                xlabel='Predicted label',ylabel='Dataset label',title=f'Fixed cutoff={threshold:.6f}')
    for ax in axes[:2]:ax.grid(alpha=.2)
    fig.suptitle('Final held-out test: 16,725 images / 4,621 patients | no threshold fitting on test',fontsize=11)
    fig.tight_layout();fig.savefig(output/'test_performance.png',dpi=170);plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/reports/final_evaluation')
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    analyze(args.archive,args.output,args.bootstrap,args.seed)
