"""Fixed final cases: layerwise signed-target Grad-CAM and head randomization."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
from src.vit_model import ViTBinaryClassifier, ViTInputTransform

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', type=Path, default=Path.home()/'Downloads/vit_clahe_posweight3_best_backup.zip')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    base=ROOT/'outputs/reports/final_evaluation'
    out=base/'gradcam'; out.mkdir(exist_ok=True)
    selection=json.loads((base/'records/threshold_selection.json').read_text())
    run=ROOT/'outputs/models/final_vit_seed123'
    run.mkdir(exist_ok=True)
    with ZipFile(args.backup) as z:
        for name in ['best.pt','preprocessor_config.json','config.json','completed.json']:
            target=run/name
            if not target.exists(): target.write_bytes(z.read('vit_seed123/'+name))
    sha=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    assert sha==selection['checkpoint_sha256']
    checkpoint=torch.load(run/'best.pt',weights_only=True,map_location='cpu')
    model=ViTBinaryClassifier(ViTForImageClassification(ViTConfig(num_labels=1)))
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.eval().requires_grad_(False)
    processor=ViTImageProcessor.from_pretrained(run,local_files_only=True)
    transform=ViTInputTransform(processor,True)
    cases=pd.read_csv(base/'diagnostics/selected_cases.csv')
    captured={}; handles=[]; layers=[0,5,11]
    for i in layers:
        def hook(module,inputs,output,index=i): captured[index]=output
        handles.append(model.network.vit.encoder.layer[i].layernorm_before.register_forward_hook(hook))
    def maps(x):
        captured.clear()
        logit=model(x.clone().requires_grad_(True)).sum()
        activations=[captured[i] for i in layers]
        grads=torch.autograd.grad(logit,activations)
        results={}
        for i,a,g in zip(layers,activations,grads):
            raw=(g[:,1:,:].mean(1,keepdim=True)*a[:,1:,:]).sum(2).reshape(1,1,14,14)
            for sign in [1,-1]:
                heat=F.interpolate(F.relu(sign*raw),(224,224),mode='bilinear',align_corners=False)[0,0].detach().numpy()
                maximum=float(heat.max()); heat=heat/maximum if maximum>0 else heat
                assert np.isfinite(heat).all()
                results[(i,sign)]=(heat,maximum)
        return float(logit.detach().sigmoid()),results
    head={k:v.clone() for k,v in model.classifier.state_dict().items()}
    random_head=torch.nn.Linear(768,1).state_dict()
    rows=[]
    try:
        for outcome in ['TP','FN','FP','TN']:
            selected=cases[cases.outcome==outcome]
            fig,axes=plt.subplots(len(selected),6,figsize=(17,3.6*len(selected)),squeeze=False)
            for axrow,(_,case) in zip(axes,selected.iterrows()):
                with Image.open(ROOT/'data/raw/images'/case['Image Index']) as im:
                    original=np.asarray(im.convert('RGB').resize((224,224)))/255
                    x=transform(im.convert('RGB')).unsqueeze(0)
                model.classifier.load_state_dict(head)
                score,heat=maps(x)
                delta=abs(score-case.score)
                if delta>1e-4: raise ValueError(f'Saved score mismatch: {delta}')
                model.classifier.load_state_dict(random_head)
                _,random_maps=maps(x)
                model.classifier.load_state_dict(head)
                a=heat[(11,1)][0].ravel(); b=random_maps[(11,1)][0].ravel()
                cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b)>0 else None
                axrow[0].imshow(original)
                axrow[0].set_title(f"{outcome} label={case.pneumonia} p={score:.3f}\n{case['Image Index']}",fontsize=9)
                configs=[(1,'Positive logit: block 1',heat[(0,1)][0]),(2,'Positive logit: block 6',heat[(5,1)][0]),(3,'Positive logit: block 12',heat[(11,1)][0]),(4,'Negative logit: block 12',heat[(11,-1)][0]),(5,'Random head: positive logit',random_maps[(11,1)][0])]
                for col,title,h in configs:
                    axrow[col].imshow(original); axrow[col].imshow(h,cmap='inferno',vmin=0,vmax=1,alpha=.5)
                    axrow[col].set_title(title,fontsize=9)
                for ax in axrow: ax.axis('off')
                np.savez_compressed(out/(case['Image Index']+'.npz'),**{f'block{i+1}_target{sign}':v[0] for (i,sign),v in heat.items()},random_head=random_maps[(11,1)][0])
                rows.append({**case.to_dict(),'cpu_score':score,'score_absolute_difference':delta,'random_head_cam_cosine':cosine,**{f'block{i+1}_positive_raw_max':heat[(i,1)][1] for i in layers}})
                print(f"{outcome} {case['Image Index']} score_delta={delta:.2g} random_head_cosine={cosine}",flush=True)
            fig.suptitle('Final ViT + CLAHE | per-map relative intensity | exploratory attribution, not lesion localization\nOriginal shown; model receives CLAHE input. Positive/negative refer to target logit, not dataset label.',fontsize=11)
            fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(out/f'{outcome}.png',dpi=140); plt.close(fig)
    finally:
        for h in handles: h.remove()
    pd.DataFrame(rows).to_csv(out/'cases_and_checks.csv',index=False)
    (out/'method.json').write_text(json.dumps(dict(checkpoint_sha256=sha,epoch=checkpoint['epoch'],layers=[1,6,12],target='positive logit and negative logit (block12)',method='Spatial-mean patch gradients, weighted patch activations, ReLU, bilinear 14x14 to224x224, per-map max normalization',sanity='fixed-seed randomized classifier only; exploratory sensitivity check, not full cascading model randomization',score_tolerance=1e-4,device='cpu',clahe=True),indent=2),encoding='utf-8')

if __name__=='__main__': main()
