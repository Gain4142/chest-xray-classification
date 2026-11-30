"""Compare class-agnostic attention rollout with fixed final-model Grad-CAM."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
from src.vit_model import ViTBinaryClassifier, ViTInputTransform

ROOT = Path(__file__).resolve().parents[1]


def rollout(attentions):
    joint = torch.eye(attentions[0].shape[-1])
    for attention in attentions:
        mean = attention[0].mean(dim=0)
        residual = mean + torch.eye(mean.shape[-1])
        transition = residual / residual.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(transition.sum(-1), torch.ones(transition.shape[0]))
        joint = transition @ joint
    patches = joint[0, 1:].reshape(1, 1, 14, 14)
    heat = F.interpolate(patches, (224,224), mode='bilinear', align_corners=False)[0,0].numpy()
    return patches[0,0].numpy(), heat / heat.max()


def main():
    torch.set_num_threads(4)
    base = ROOT / 'outputs/reports/final_evaluation'
    out = base / 'attention_rollout'
    out.mkdir(exist_ok=True)
    run = ROOT / 'outputs/models/final_vit_seed123'
    selection = json.loads((base/'records/threshold_selection.json').read_text())
    digest = hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    assert digest == selection['checkpoint_sha256']
    config = ViTConfig(num_labels=1)
    config._attn_implementation = 'eager'
    model = ViTBinaryClassifier(ViTForImageClassification(config)).eval().requires_grad_(False)
    checkpoint = torch.load(run/'best.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    processor = ViTImageProcessor.from_pretrained(run, local_files_only=True)
    transform = ViTInputTransform(processor, True)
    cases = pd.read_csv(base/'diagnostics/selected_cases.csv')
    rows = []
    head_checked = False
    with torch.no_grad():
        for outcome in ['TP','FN','FP','TN']:
            fig, axes = plt.subplots(3,4,figsize=(13,12))
            for axrow, (_,case) in zip(axes,cases[cases.outcome == outcome].iterrows()):
                with Image.open(ROOT/'data/raw/images'/case['Image Index']) as image:
                    original = np.asarray(image.convert('RGB').resize((224,224)))/255
                    x = transform(image.convert('RGB')).unsqueeze(0)
                result = model.network(pixel_values=x, output_attentions=True)
                assert len(result.attentions) == 12
                score = float(result.logits.sigmoid().item())
                assert abs(score-case.score) < 1e-4
                patch_map, heat = rollout(result.attentions)
                assert np.isfinite(heat).all() and heat.max() > 0
                if not head_checked:
                    saved = {key:value.clone() for key,value in model.classifier.state_dict().items()}
                    model.classifier.weight.zero_(); model.classifier.bias.zero_()
                    changed = model.network(pixel_values=x,output_attentions=True)
                    for a,b in zip(result.attentions,changed.attentions):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                    model.classifier.load_state_dict(saved)
                    head_checked = True
                with np.load(base/'gradcam'/(case['Image Index']+'.npz')) as maps:
                    cam = maps['block12_target1']
                rho = float(spearmanr(cam.ravel(),heat.ravel()).statistic)
                k = int(np.ceil(heat.size*.2))
                top_cam = set(np.argsort(cam.ravel(),kind='stable')[-k:])
                top_rollout = set(np.argsort(heat.ravel(),kind='stable')[-k:])
                overlap = len(top_cam & top_rollout)/k
                axrow[0].imshow(original)
                axrow[0].set_title(f"{outcome} label={case.pneumonia} score={score:.3f}\n{case['Image Index']}",fontsize=9)
                for ax,h,title in zip(axrow[1:],[cam,heat,heat-cam],['Positive-logit Grad-CAM (block12)','Attention rollout (all 12 blocks)','Rollout minus CAM (normalized)']):
                    ax.imshow(original)
                    ax.imshow(h,cmap='coolwarm' if 'minus' in title else 'inferno',vmin=-1 if 'minus' in title else 0,vmax=1,alpha=.5)
                    ax.set_title(title,fontsize=9)
                for ax in axrow: ax.axis('off')
                np.savez_compressed(out/(case['Image Index']+'.npz'),patch_rollout=patch_map,display_rollout=heat)
                rows.append({**case.to_dict(),'cpu_eager_score':score,'score_absolute_difference':abs(score-case.score),'display_map_spearman':rho,'top20_percent_pixel_overlap':overlap})
                print(f"{case['Image Index']}: rho={rho:.3f} overlap={overlap:.3f}",flush=True)
            fig.suptitle('Fixed final ViT + CLAHE | rollout is class-agnostic; agreement is not lesion validation\nAll maps normalized separately; original image shown; model input uses CLAHE.',fontsize=11)
            fig.subplots_adjust(top=.90,bottom=.02,left=.01,right=.99,hspace=.30,wspace=.06)
            fig.savefig(out/f'{outcome}.png',dpi=150); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    (out/'method.json').write_text(json.dumps(dict(checkpoint_sha256=digest,head_invariance_checked=head_checked,attention_implementation='eager',head_fusion='mean of 12 heads',residual='add identity, then row-normalize',layer_composition='A12 @ ... @ A1',target='final CLS row to 196 input patch tokens; CLS column discarded after composition',normalization='divide each interpolated map by its own maximum; no attention pruning',comparison='Spearman on interpolated 224x224 maps, top20% pixel overlap (ties by fixed flattened order); descriptive only, no pass/fail criterion',interpretation='Frozen-backbone attention does not depend on the learned pneumonia classifier. Agreement does not validate lesion localization.'),indent=2),encoding='utf-8')


if __name__ == '__main__': main()
