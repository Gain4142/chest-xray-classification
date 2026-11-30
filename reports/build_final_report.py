"""Build the final evaluation PDF and its editable Markdown source from audited results.

Run with Python plus reportlab, pandas and Pillow. No inference or model fitting.
"""
import argparse
import html
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
    KeepTogether,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports'
BASE = ROOT/'outputs/reports/final_evaluation'
WIDTH = letter[0] - 96


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font-regular',type=Path,default=Path('C:/Windows/Fonts/malgun.ttf'))
    parser.add_argument('--font-bold',type=Path,default=Path('C:/Windows/Fonts/malgunbd.ttf'))
    parser.add_argument('--export-structure',type=Path,help='Export editable report blocks as JSON')
    parser.add_argument('--structure-only',action='store_true',help='Do not regenerate PDF/Markdown')
    args = parser.parse_args()
    final = json.loads((BASE/'metrics.json').read_text())
    diagnostic = json.loads((BASE/'diagnostics/diagnostics.json').read_text())
    cutoff = json.loads((BASE/'records/threshold_selection.json').read_text())
    summary = pd.read_csv(ROOT/'outputs/reports/portfolio/comparison_summary.csv')
    groups = pd.read_csv(BASE/'diagnostics/test_subgroups.csv')
    selected = pd.read_csv(BASE/'diagnostics/selected_cases.csv')
    fn = selected[selected.outcome.eq('FN')]
    rollout = pd.read_csv(BASE/'attention_rollout/comparison.csv')
    assert final['images'] == 16725 and final['positive_images'] == 194
    assert final['confusion_matrix'] == dict(tn=3287,fp=13244,fn=12,tp=182)
    assert len(summary) == 9 and summary['runs'].sum() == 27
    assert summary.iloc[0].setting == 'ViT frozen / CLAHE / pos_weight 3'
    metric = final['test_metrics']
    calibration = diagnostic['calibration']
    threshold = cutoff['threshold']
    pct = lambda n:f'{100*n:.2f}%'
    interval = lambda key, percent=False: (
        f"{100*metric[key]['ci95_low']:.2f}-{100*metric[key]['ci95_high']:.2f}%" if percent
        else f"{metric[key]['ci95_low']:.4f}-{metric[key]['ci95_high']:.4f}"
    )
    pages = []
    def page():
        p=[]; pages.append(p); return p
    def text(p, value): p.append(('text',value))
    def heading(p, value): p.append(('heading',value))
    def table(p, headers, rows, widths=None): p.append(('table',headers,rows,widths))
    def figure(p, path, caption, maxheight=None): p.append(('figure',path,caption,maxheight))
    def bullet(p, value): p.append(('bullet',value))

    p=page()
    p.append(('title','흉부 엑스레이 폐렴 라벨 분류 평가 보고서'))
    text(p,'NIH ChestX-ray14 내부 평가 / 최종 모델 Frozen ViT + CLAHE + pos_weight 3 / 2026년 11월 30일')
    heading(p,'평가 목적과 결론')
    text(p,'흉부 X-ray의 폐렴 라벨 분류 모델을 비교·개선하고, 선별 보조를 가정했을 때의 성능과 한계를 평가했다. 환자 단위 분할에서 DenseNet과 ViT 및 후속 학습 전략을 9개 설정·27회 실행으로 비교하고, 검증 AP 평균을 기준으로 최종 설정을 선택했다.')
    text(p,f"최종 테스트 AUROC는 {metric['auroc']['value']:.4f}, AP는 {metric['average_precision']['value']:.4f}였다. 검증에서 고정한 임계값을 적용했을 때 민감도는 {pct(metric['sensitivity']['value'])}였지만 특이도는 {pct(metric['specificity']['value'])}, PPV는 {pct(metric['ppv']['value'])}에 그쳤다. 전체 영상의 {pct(metric['positive_call_rate']['value'])}를 양성으로 분류해, 높은 민감도만으로 선별 업무의 효율성을 확보하지 못했다.")
    heading(p,'평가 항목과 수행 범위')
    coverage=[
        ['1','데이터 분할','완료','환자 단위 분할, 각 집합의 환자·영상 수와 양성 비율'],
        ['2','AUROC와 AUPRC','완료','환자 단위 1,000회 부트스트랩 95% 신뢰구간'],
        ['3','운영점 성능','완료','고정 임계값의 민감도·특이도·PPV·NPV와 혼동행렬'],
        ['4','임계값 선택 근거','완료','검증 민감도 95% 이상에서 가장 높은 임계값'],
        ['5','캘리브레이션','진단 완료','신뢰도 도표·ECE·Brier, 실제 보정은 미적용'],
        ['6','하위그룹','일부 완료','PA/AP·성별·연령 분석, 장비별 분석은 정보 부족'],
        ['7','외부 검증','미수행','다른 기관 데이터 평가 없음'],
        ['8','실패 사례','완료','위음성 사례·특징과 Grad-CAM·attention rollout'],
    ]
    table(p,['번호','평가 항목','상태','보고 범위'],coverage,[36,104,63,313])
    text(p,'이 모델은 Pneumonia 메타데이터 라벨을 예측한다. 음성 라벨이 정상 또는 폐렴 부재의 임상적 확진을 뜻하지 않으며, 이 결과로 임상 사용 적합성이나 타 기관 일반화 성능을 주장하지 않는다.')

    p=page(); heading(p,'1 데이터 분할')
    text(p,'NIH ChestX-ray14의 112,120장·30,805명 메타데이터를 바탕으로 Pneumonia 라벨 유무를 이진 타깃으로 정의했다. 환자의 양성 영상 보유 여부로 층화한 사용자 정의 약 70/15/15 환자 단위 분할(seed 42)을 사용했다. NIH 공식 분할과는 다르다.')
    table(p,['집합','환자 수','영상 수','양성 영상','양성 비율'],[
        ['학습','2,858','4,076','1,019','25.00%'],
        ['검증','4,621','16,872','218','1.29%'],
        ['테스트','4,621','16,725','194','1.16%'],
        ['합계','12,100','37,673','1,431','3.80%'],
    ],[80,100,110,110,116])
    text(p,'학습에서는 양성 1,019장을 모두 유지하고 음성 3,057장을 추출해 1:3 비율로 구성했다. 검증·테스트는 원래 분할의 전체 영상을 유지하되 학습 전 고정한 중복 제거 규칙을 적용했다. 따라서 학습 양성 비율은 평가 집단의 양성 비율과 다르다.')
    heading(p,'누출과 영상 품질 점검')
    bullet(p,'학습·검증·테스트 사이 환자 ID 교집합은 0명이다. 반복 촬영한 환자의 영상이 다른 집합으로 나뉘지 않게 했다.')
    bullet(p,'후보 원본 37,679개에 CRC와 이미지 디코드 검사를 수행했다. 파일 바이트 해시는 중복이 없었지만 디코드 픽셀 해시로 중복 6쌍을 발견했다.')
    bullet(p,'사전에 정한 test → val → train → 파일명 순서로 6개 항목을 제외했다. 원본 파일은 보존했으며, 사용 목록에서 남은 정확한 픽셀 중복은 0개였다.')
    bullet(p,'고정 목록의 SHA256, 영상 경로와 라벨 매칭, 실제 DataLoader 배치의 크기와 유한 값을 확인했다. 근접 중복 전체 검사는 수행하지 않았다.')
    heading(p,'최종 입력과 학습 조건')
    table(p,['항목','최종 설정'],[
        ['입력','RGB 변환, CLAHE 후 ViT ImageProcessor로 224×224 resize·정규화'],
        ['CLAHE','clip limit 2.0, tile grid 8×8, resize 전에 적용'],
        ['모델','Hugging Face google/vit-base-patch16-224, 본체 동결·분류층 학습'],
        ['학습','8에포크, batch 8, Adam, LR 0.001 고정, weight decay 0'],
        ['손실과 증강','BCEWithLogitsLoss(pos_weight=3), 증강 끔'],
    ],[100,416])

    p=page(); heading(p,'2 AUROC와 AUPRC 및 신뢰구간')
    text(p,'최종 체크포인트는 선택 레시피 안에서 검증 AP가 가장 높은 seed 123·epoch 8이다. 이 보고서의 AUPRC는 scikit-learn의 average_precision_score로 계산한 AP를 뜻하며, PR 곡선을 사다리꼴 적분한 면적과 구분한다. 평가는 영상 단위다.')
    table(p,['지표','테스트 값','환자 단위 95% CI','CI 폭'],[
        ['AUROC',f"{metric['auroc']['value']:.4f}",interval('auroc'),f"{metric['auroc']['ci95_high']-metric['auroc']['ci95_low']:.4f}"],
        ['AUPRC 즉 AP',f"{metric['average_precision']['value']:.4f}",interval('average_precision'),f"{metric['average_precision']['ci95_high']-metric['average_precision']['ci95_low']:.4f}"],
    ],[110,90,200,116])
    text(p,'테스트 환자 4,621명을 균일하게 복원 추출하고, 선택된 환자의 모든 영상을 함께 포함하는 부트스트랩을 1,000회 수행했다(seed 42). 각 지표의 2.5·97.5 백분위수를 95% CI로 사용했다. 동일 환자 내 영상의 상관을 고려하지만 학습·모델 선택·임계값 선택의 불확실성까지 포함하지는 않는다.')
    figure(p,'reports/assets/test_roc_pr.png','그림 1  테스트 ROC와 PR 곡선. PR 그림의 정밀도 축은 0-0.08로 확대했다. 점선은 테스트 양성 비율 1.16%다.',maxheight=230)
    text(p,'테스트 AP는 양성 비율보다 높지만 절대 성능과 정밀도는 낮다. 검증 AUROC 0.7325·AP 0.0344에 비해 테스트 AUROC 0.6734·AP 0.0230으로 감소했다. 내부 분할에서도 성능 차이가 나타났으며, 이를 외부 기관 성능으로 대체해 해석하지 않는다.')

    p=page(); heading(p,'3 고정 운영점의 성능')
    text(p,f'검증에서 선택한 임계값 {threshold:.10f}를 테스트에 고정 적용했다. 점수가 임계값 이상이면 양성으로 분류했다. 분모는 실제 임상 확진이 아닌 데이터셋 라벨 기준이다.')
    table(p,['실제 데이터 라벨','음성 예측','양성 예측'],[
        ['음성 16,531장','TN 3,287','FP 13,244'],['양성 194장','FN 12','TP 182'],
    ],[196,160,160])
    table(p,['운영점 지표','테스트 값','환자 단위 95% CI'],[
        ['민감도',pct(metric['sensitivity']['value']),interval('sensitivity',True)],
        ['특이도',pct(metric['specificity']['value']),interval('specificity',True)],
        ['PPV 양성 예측도',pct(metric['ppv']['value']),interval('ppv',True)],
        ['NPV 음성 예측도',pct(metric['npv']['value']),interval('npv',True)],
        ['양성 분류 비율',pct(metric['positive_call_rate']['value']),interval('positive_call_rate',True)],
    ],[196,120,200])
    text(p,'양성 영상 194장 중 182장을 찾았지만 음성 영상 16,531장 중 13,244장을 양성으로 분류했다. 전체 16,725장 중 13,426장에 재검토 신호가 생기는 운영점이다. NPV 99.64%에는 양성이 드문 집단이라는 점도 영향을 주므로, 이 수치만으로 임상적 배제 능력을 주장할 수 없다.')
    heading(p,'4 임계값 선택 근거')
    text(p,'선별 보조에서는 놓치는 양성을 줄이는 운영점을 살펴보기 위해 검증 민감도 95% 이상을 목표로 정했다. 이 조건을 만족하는 가장 높은 임계값을 택해, 목표 민감도를 유지하는 범위에서 거짓 양성을 줄이는 방향으로 선택했다. 95%는 이 프로젝트에서 정한 실험 목표이며 임상 지침이나 검증된 요구 수준이 아니다.')
    table(p,['검증 결과','값'],[
        ['임계값',f'{threshold:.10f}'],
        ['검증 혼동행렬','TP 208 / FN 10 / FP 13,147 / TN 3,507'],
        ['검증 민감도와 특이도','95.41% / 21.06%'],
    ],[150,366])
    text(p,'테스트 결과를 보고 임계값을 바꾸지 않았다. 검증 민감도 95% 목표가 테스트에서도 보장되는 것은 아니며, 실제 테스트 민감도는 93.81%였다.')

    p=page(); heading(p,'5 캘리브레이션과 확률 해석')
    text(p,'모델 점수를 10개 동일 너비 구간으로 나누고 각 구간의 평균 점수와 실제 양성 비율을 비교했다. ECE는 두 값의 절대 차이를 구간 표본 수로 가중 평균한 값이다. Brier score와 log loss도 계산했으며, 이 지표들은 보정뿐 아니라 구별 능력과 양성 비율의 영향도 받는다.')
    table(p,['항목','검증','테스트'],[
        ['실제 양성 비율',pct(calibration['val']['prevalence']),pct(calibration['test']['prevalence'])],
        ['평균 모델 점수',pct(calibration['val']['mean_score']),pct(calibration['test']['mean_score'])],
        ['ECE 10개 동일 너비 구간',f"{calibration['val']['ece_10_uniform']:.4f}",f"{calibration['test']['ece_10_uniform']:.4f}"],
        ['Brier score',f"{calibration['val']['brier']:.4f}",f"{calibration['test']['brier']:.4f}"],
        ['Log loss',f"{calibration['val']['log_loss']:.4f}",f"{calibration['test']['log_loss']:.4f}"],
    ],[236,140,140])
    figure(p,'reports/assets/calibration.png','그림 2  점수보다 실제 양성 비율이 전반적으로 낮다. 최고 점수 구간의 테스트 표본은 20장뿐이므로 구간 끝의 변동을 과도하게 해석하지 않는다.',maxheight=240)
    text(p,'현재 점수 0.7을 실제 폐렴 확률 70%로 읽으면 안 된다. 학습 양성 비율을 25%로 구성하고 양성 손실에 3배 가중치를 준 조건이 평가 집단 확률과의 불일치에 기여했을 수 있으나, 단독 원인으로 확정하지 않았다.')
    text(p,'Temperature scaling 등 실제 사후 보정은 적용하지 않았다. 단일 양수 온도 조절은 점수 순위를 보존하므로 AUROC·AP 개선 방법이 아니다. 향후 보정은 검증 데이터로만 추정하고 임계값도 일관되게 변환하거나 다시 정해야 한다. 이미 테스트 결과를 본 뒤의 추가 보정 비교는 사후 분석으로 구분한다.')

    p=page(); heading(p,'6 하위그룹 성능')
    text(p,'모든 그룹에 같은 체크포인트·전처리·임계값을 적용했다. 아래는 영상 단위 탐색적 점추정이다. 그룹별 신뢰구간이나 차이 검정을 수행하지 않았으므로 통계적으로 유의한 성능 차이 또는 공정성 결론을 내리지 않는다.')
    for attribute,title in [('View Position','촬영 자세'),('Patient Gender','성별'),('age_group','연령대')]:
        heading(p,title)
        values=[]
        subset = groups[groups.attribute.eq(attribute)].copy()
        if attribute == 'age_group':
            subset = subset.assign(order=subset['group'].map({'<40':0,'40-59':1,'60+':2}).fillna(3)).sort_values('order')
        for _,g in subset.iterrows():
            if g['group']=='Unknown/invalid': continue
            label={'F':'여성','M':'남성','<40':'40세 미만','40-59':'40-59세','60+':'60세 이상'}.get(g['group'],g['group'])
            values.append([label,f'{int(g.images):,}',str(int(g.positives)),f'{g.auroc:.4f}',pct(g.sensitivity),pct(g.specificity)])
        table(p,['그룹','영상 수','양성 수','AUROC','민감도','특이도'],values,[100,82,70,88,88,88])
    text(p,'관찰된 AUROC가 가장 낮은 그룹은 PA 0.6420이었다. 전체 위음성 12장 중 10장이 PA였다. AP는 양성 비율 1.57%, PA는 0.89%로 다르고 환자 구성도 달라, 촬영 자세가 차이의 원인이라고 단정할 수 없다. 같은 환자가 AP·PA 영상을 모두 가질 수 있어 그룹별 환자 수를 합산하지 않는다.')
    text(p,'60세 이상 민감도 100%는 해당 양성 영상 56장에서 놓친 사례가 없었다는 관찰이다. 다른 표본에서도 완벽하다는 뜻은 아니다. 나이 0-120세 범위를 벗어난 영상 1장은 미상·비정상 값 그룹으로 보존했고, 전체 성능 계산에서 제외하지 않았다.')
    heading(p,'장비별 분석의 범위')
    text(p,'사용 메타데이터에 제조사·기종·이동형 여부를 구분할 장비 식별 변수가 없어 장비별 성능은 계산하지 못했다. AP/PA는 촬영 자세이며 장비 정보의 대체값으로 취급하지 않았다. 하위그룹 항목은 촬영 자세·성별·연령 범위에서 수행한 것으로 보고한다.')

    p=page(); heading(p,'7 외부 검증')
    text(p,'다른 기관에서 수집한 데이터로 성능을 평가하지 않았다. 보고한 테스트 결과는 동일 NIH 데이터셋 내부의 환자 분리 평가다. 따라서 병원·촬영 장비·환자 구성·라벨 정의가 달라졌을 때 성능이 유지된다고 주장할 수 없다. 외부 검증 미수행은 이 보고서의 명시적 제한이다.')
    heading(p,'8 실패 사례와 위음성의 특징')
    text(p,'테스트 위음성 12장 중 낮은 점수 순으로 서로 다른 환자 3명을 골랐다. 다음 사례는 의도적으로 선택한 저점수 실패 사례이며, 전체 오류를 대표하는 무작위 표본이나 전문의가 확인한 병변 표본은 아니다.')
    table(p,['영상 ID','나이·성별','자세','라벨','모델 점수'],[
        [g['Image Index'],f"{int(g['Patient Age'])}세 {'남성' if g['Patient Gender']=='M' else '여성'}",g['View Position'],'양성',f'{g.score:.3f}'] for _,g in fn.iterrows()
    ],[174,110,62,62,108])
    figure(p,'reports/assets/fn_originals.png','그림 3  대표 위음성 원본. 세 사례 모두 PA이며 점수가 고정 임계값 0.2886보다 낮다.',maxheight=206)
    bullet(p,'00007992_006: 25세 남성, 점수 0.128. 마지막 블록 양성 Grad-CAM에서 어깨·상단 경계가 두드러지고 흉부 내부에도 일부 강조가 있었다.')
    bullet(p,'00011882_000: 16세 여성, 점수 0.151. 양쪽 어깨·측면과 일부 흉부 내부가 강조됐다. 히트맵만으로 놓친 병변 위치를 확인할 수는 없다.')
    bullet(p,'00022965_004: 54세 여성, 점수 0.210. 층에 따라 흉부 내부와 목·상부 경계 주변의 강조가 달랐다.')
    text(p,'여기서 확인한 특징은 촬영 자세·점수·라벨 및 설명 지도에서 보이는 강조 분포다. 임상적으로 폐렴이 보이지 않는다거나 특정 부위 때문에 오분류했다고 단정하지 않았다. 원래 보고서에서 추출한 라벨의 잡음과 실제 병변 위치는 추가 검토가 필요하다.')

    p=page(); heading(p,'실패 사례의 판단 영역 검토')
    text(p,'같은 위음성 3장의 마지막 블록 양성 Grad-CAM과 12층 attention rollout을 비교했다. Grad-CAM은 출력 점수와 관련된 기울기를, rollout은 여러 층을 거친 정보 전달을 근사한다. 원본 위에 표시했지만 실제 모델 입력에는 CLAHE를 적용했다.')
    figure(p,'reports/assets/fn_explanations.png','그림 4  왼쪽은 양성 Grad-CAM, 오른쪽은 attention rollout이다. 각 지도는 자체 최대값으로 정규화했다. 색 강도를 지도 사이의 절대 기여량으로 비교하지 않는다.',maxheight=414)
    text(p,f"TP/FN/FP/TN 각 3장, 총 12장에서 두 방법이 일관되게 일치하지 않았다. 보간 지도 간 Spearman 상관은 {rollout.display_map_spearman.min():.3f}-{rollout.display_map_spearman.max():.3f} 범위였다. 이 수치는 소수 선택 사례의 기술 통계로, 검정이나 병변 위치 일치의 기준이 아니다.")
    text(p,'한 사례에서 분류층을 0으로 바꿔도 12층 attention이 정확히 같은 것을 확인했다. 동결 ViT 본체의 일반 rollout은 학습된 폐렴 분류층을 반영하지 않는다. 분류층 무작위화에 대한 CAM 변화도 검토했지만, 병변 근거의 타당성이나 전체 본체 무작위화 검증을 완료했다는 뜻은 아니다.')

    p=page(); heading(p,'부록 A 모델 비교와 최종 선택')
    text(p,'본 비교는 8에포크·batch 8·Adam·증강 끔·seed 42/123/2026을 사용했다. 각 실행의 검증 AP Best를 고른 후 세 시드 평균으로 설정을 비교했다. 아래 SD는 시드 간 표본 표준편차이며 신뢰구간이 아니다. CPU·Colab 예비 실행은 27회에 포함하지 않았다.')
    names={
        'DenseNet frozen / constant':'DenseNet 동결 고정 LR',
        'ViT frozen / constant':'ViT 동결 고정 LR',
        'ViT last block / constant':'ViT 마지막 블록 고정 LR',
        'ViT frozen / warmup cosine':'ViT 동결 warmup/cosine',
        'ViT last block / warmup cosine':'ViT 마지막 블록 warmup/cosine',
        'ViT LLRD / constant':'ViT LLRD 고정 LR',
        'ViT LLRD / warmup cosine':'ViT LLRD warmup/cosine',
        'ViT frozen / CLAHE':'ViT 동결 CLAHE',
        'ViT frozen / CLAHE / pos_weight 3':'ViT 동결 CLAHE pos_weight 3',
    }
    table(p,['설정','평균 AP','AP SD','평균 AUROC'],[
        [names[g.setting],f'{g.ap_mean:.6f}',f'{g.ap_sd:.6f}',f'{g.auroc_mean:.6f}'] for _,g in summary.iterrows()
    ],[250,86,82,98])
    figure(p,'outputs/reports/portfolio/experiment_comparison.png','그림 5  설정별 평균 AP와 시드 변동. 각 점은 한 시드의 검증 AP Best다.',maxheight=252)
    text(p,'Frozen ViT+CLAHE+pos_weight 3의 평균 AP 0.033745가 가장 높았다. CLAHE만 적용한 결과 0.033490에 비해 평균 증가량은 0.000255로 작다. 더 복잡한 파인튜닝이 항상 나은 것은 아니었으며, 근소한 차이의 통계적 우월성이나 탐색하지 않은 조합에 대한 최적성은 주장하지 않는다.')

    p=page(); heading(p,'부록 B 재현 정보와 평가 범위')
    table(p,['항목','기록'],[
        ['최종 체크포인트','Frozen ViT + CLAHE + pos_weight 3 / seed 123 / epoch 8'],
        ['검증 지표','AUROC 0.732531 / AP 0.034445'],
        ['테스트 범위','16,725장 / 4,621명 / 양성 194장'],
        ['실제 학습 환경','RTX 5080 Laptop GPU, WSL2/Linux, Python 3.12.3'],
        ['주요 라이브러리','PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, transformers 4.57.6'],
        ['실행 기록','config.json, history.csv, completed.json, params.resolved.yaml'],
    ],[124,392])
    text(p,'최종 가중치 SHA256')
    p.append(('small',final['checkpoint_sha256']))
    text(p,'검증 예측·임계값의 해시, 테스트의 영상·환자·라벨 순서, 저장 점수의 0-1 범위와 지표 재계산을 확인했다. 설명 분석의 CPU 점수와 기존 GPU 점수의 최대 차이는 약 0.000000656이었다. 설정·scheduler·재개 등 코드 검사 14개가 통과했고, Git 기록만으로 27회 비교표가 동일하게 재생성됐다. 새 환경에서 전체 GPU 학습을 다시 완료한 것은 아니다.')
    heading(p,'해석 시 남겨야 할 제한')
    bullet(p,'단일 데이터셋 내부 평가이며 외부 기관·장비별 검증이 없다. 정확한 중복 제거를 수행했지만 근접 중복 전체 검사는 미완료다.')
    bullet(p,'학습 음성 축소, 세 시드, 반복된 검증셋 사용과 검증 AP로 시드까지 선택한 절차에는 선택 불확실성이 있다. 보고한 CI는 이 불확실성을 포함하지 않는다.')
    bullet(p,'과거 예비 모델이 같은 테스트 분할을 평가한 이력이 있다. 프로젝트 전체에서 처음 공개한 테스트셋이라고 주장하지 않는다. 최종 레시피와 임계값에는 검증 지표를 사용했고 최종 테스트로 추가 튜닝하지 않았다.')
    bullet(p,'증강 학습·Focal Loss·LLRD+CLAHE·실제 사후 보정·전문의 판독·병변 위치 정답 대조·전체 본체 순차 무작위화는 수행하지 않았다.')
    text(p,'후속 작업은 외부 검증과 위음성·위양성의 임상 검토, 검증 데이터 기반 보정 및 운영점의 효용 평가로 구분할 수 있다. 이 보고서는 현재까지 측정한 성능과 한계를 기록하며 후속 결과를 미리 가정하지 않는다.')
    heading(p,'코드와 근거 자료')
    p.append(('references',[
        [('프로젝트 코드와 최종 결과','https://github.com/Gain4142/chest-xray-classification'),('평가 방법과 실행 안내','https://github.com/Gain4142/chest-xray-classification/blob/main/docs/REPRODUCIBILITY.md')],
        [('ChestX-ray14 데이터 원 논문','https://arxiv.org/abs/1705.02315'),('Attention rollout 원 논문','https://aclanthology.org/2020.acl-main.385/')],
        [('확률 보정 지표 설명','https://scikit-learn.org/stable/modules/calibration.html'),('Temperature scaling 원 논문','https://proceedings.mlr.press/v70/guo17a.html')],
    ]))

    if args.export_structure:
        args.export_structure.parent.mkdir(parents=True,exist_ok=True)
        args.export_structure.write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.structure_only:
        return
    # Use Korean TrueType fonts to preserve rendering and text extraction.
    pdfmetrics.registerFont(TTFont('Malgun',str(args.font_regular)))
    pdfmetrics.registerFont(TTFont('MalgunBold',str(args.font_bold)))
    pdfmetrics.registerFontFamily('Malgun',normal='Malgun',bold='MalgunBold',italic='Malgun',boldItalic='MalgunBold')
    style={
        'text':ParagraphStyle('body',fontName='Malgun',fontSize=10.8,leading=16.4,spaceAfter=8,wordWrap='CJK',textColor=colors.black),
        'heading':ParagraphStyle('heading',fontName='MalgunBold',fontSize=14,leading=20,spaceBefore=9,spaceAfter=9,keepWithNext=True,wordWrap='CJK'),
        'title':ParagraphStyle('title',fontName='MalgunBold',fontSize=22,leading=31,spaceAfter=15,wordWrap='CJK'),
        'caption':ParagraphStyle('caption',fontName='Malgun',fontSize=9,leading=13,spaceAfter=9,wordWrap='CJK',textColor=colors.HexColor('#444444')),
        'table':ParagraphStyle('table',fontName='Malgun',fontSize=10,leading=14,wordWrap='CJK'),
        'thead':ParagraphStyle('thead',fontName='MalgunBold',fontSize=10,leading=14,wordWrap='CJK'),
        'small':ParagraphStyle('small',fontName='Malgun',fontSize=8.7,leading=13,spaceAfter=8,wordWrap='CJK'),
    }
    story=[]; markdown=[]
    for page_number,blocks in enumerate(pages,1):
        if page_number>1: story.append(PageBreak())
        for block in blocks:
            kind=block[0]
            if kind in ['text','heading','title','small']:
                story.append(Paragraph(html.escape(block[1]),style[kind]))
                markdown += [('## ' if kind=='heading' else '# ' if kind=='title' else '')+block[1],'']
            elif kind=='bullet':
                story.append(Paragraph('• '+html.escape(block[1]),style['text']))
                markdown += ['- '+block[1],'']
            elif kind=='table':
                _,headers,rows,widths=block
                data=[[Paragraph(html.escape(str(v)),style['thead']) for v in headers]]
                data += [[Paragraph(html.escape(str(v)),style['table']) for v in row] for row in rows]
                t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
                t.setStyle(TableStyle([
                    ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#EDF0F2')),
                    ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#6F7880')),
                    ('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#D7DCE0')),
                    ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
                    ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                    ('VALIGN',(0,0),(-1,-1),'TOP'),
                ]))
                story.extend([t,Spacer(1,9)])
                markdown += ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
                markdown += ['| '+' | '.join(str(v) for v in row)+' |' for row in rows]
                markdown += ['']
            elif kind=='figure':
                _,path,caption,maxheight=block
                with PILImage.open(ROOT/path) as im: w,h=im.size
                width=WIDTH;height=width*h/w
                if maxheight and height>maxheight: height=maxheight;width=height*w/h
                image=Image(str(ROOT/path),width=width,height=height)
                story.append(KeepTogether([image,Spacer(1,5),Paragraph(html.escape(caption),style['caption'])]))
                relative=Path('..')/path
                markdown += [f'![{caption}]({relative.as_posix()})','']
            elif kind=='references':
                lines=[]
                for row in block[1]:
                    lines.append(' / '.join(f'<a href="{html.escape(url,quote=True)}" color="#175D8F">{html.escape(label)}</a>' for label,url in row))
                    markdown += [f'- [{label}]({url})' for label,url in row]
                story.append(Paragraph('<br/>'.join(lines),style['small']))
                markdown += ['']
    def furniture(canvas,doc):
        canvas.saveState()
        canvas.setFont('Malgun',8)
        canvas.setFillColor(colors.HexColor('#5B6268'))
        canvas.drawString(48,letter[1]-26,'흉부 엑스레이 폐렴 라벨 분류  |  최종 평가')
        canvas.drawRightString(letter[0]-48,24,f'{doc.page}')
        canvas.drawString(48,24,'NIH ChestX-ray14 내부 평가  ·  2026년 11월 30일')
        canvas.restoreState()
    target=OUT/'CXR_Final_Evaluation_Report.pdf'
    doc=SimpleDocTemplate(str(target),pagesize=letter,rightMargin=48,leftMargin=48,topMargin=47,bottomMargin=42,
        title='흉부 엑스레이 폐렴 라벨 분류 평가 보고서',author='CXR Project',pageCompression=1)
    doc.build(story,onFirstPage=furniture,onLaterPages=furniture)
    (OUT/'final_report.md').write_text('\n'.join(markdown),encoding='utf-8')
    (OUT/'report_coverage.json').write_text(json.dumps({'required_items':coverage,'external_validation':False,'equipment_subgroups':False,'actual_calibration_applied':False,'source_checkpoint_sha256':final['checkpoint_sha256'],'planned_pages':len(pages),'content_source':'Audited local results; no new inference or model fitting'},ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)


if __name__=='__main__': main()
