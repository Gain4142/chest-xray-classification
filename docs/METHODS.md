# 데이터와 실험 방법

## 예측 대상과 분할

NIH ChestX-ray14 원본 메타데이터112,120장·30,805명 중 `Finding Labels`에 `Pneumonia`가 있으면1, 없으면0으로 정의했다. 보고서 기반 라벨의 유무를 예측하며 임상 확진 또는 정상 여부를 예측한다고 해석하지 않는다.

환자의 양성 영상 보유 여부로 층화한 사용자 정의 약70/15/15 환자 단위 분할(seed42)을 사용했다. 학습 양성1,019장은 모두 유지하고 음성3,057장을 추출했다. 검증16,872장·테스트16,725장은 분할 내 전체 영상을 사용했다. 학습·검증·테스트 환자는 서로 겹치지 않는다.

37,679개 후보 원본은 CRC·이미지 디코드 검사를 통과했다. 파일 해시는 중복이 없었지만 디코드 픽셀 해시로6쌍을 발견했다. 학습 전 고정한 `test → val → train → filename` 보존 순서로6개 항목을 제외해37,673장을 사용했다. 원본은 삭제하지 않았다. [상세 QC](dataset_selection_and_qc.md)

고정 분할은 `experiments/splits/`에 저장한다. 실행 시 `data/processed/reduced_train_full_eval_qc/`로 설치하고 SHA256을 대조한다.

| 분할 | SHA256 |
|---|---|
| train | `f4020ca425c70190afc548345f2de6804165a9553cae494ff5aaa15c05f147fe` |
| val | `cb6e843d9fc5abdf6591f342a4db7ae952c13786bca04e192a5a43b77c0552d2` |
| test | `5e3a5c67ba908f8cae9a56f2983d400b3fd5026885b36db36cde1dba935b2911` |

## 입력과 모델

DenseNet-121은 torchvision ImageNet 사전학습 가중치, ViT-B/16은 Hugging Face `google/vit-base-patch16-224`의 revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`을 사용했다. 모두 단일 로짓 분류층으로 바꿨다. 각 사전학습 모델의 정규화 설정을 유지했다.

ViT는 RGB 변환 후 저장된 ImageProcessor로224×224 resize·정규화한다. CLAHE는 resize 전에 clip limit2.0, tile grid8×8로 적용한다. 모든 정식 비교에서 증강은 껐다. 약한 증강 코드는 시각 검토용으로 구현했으나 본 학습 비교에는 사용하지 않았다. 실제 DataLoader 배치의 파일명·라벨·shape·유한 값·CLAHE 전후를 점검했다. [입력 점검](VIT_INPUT_REVIEW.txt)

학습 범위는 세 종류다.

- **Frozen:** 본체와 동결 계층의 상태를 고정하고 분류층만 학습한다. ViT 분류층은769개 파라미터다.
- **Last block:** ViT 마지막 Transformer 블록, 마지막 LayerNorm, 분류층을 학습한다.
- **LLRD:** ViT 전체를 학습하되 낮은 층에 작은 학습률을 준다. 최대LR3e-5, decay0.75다. embedding은 최대LR×0.75^13, 첫 블록은×0.75^12, 마지막 블록은×0.75, 마지막 LayerNorm·분류층은 최대LR이다.

## 비교 조건과 저장 규칙

정식 실험은 각8에포크·batch8·Adam·weight decay0·CPU threads4·seed42/123/2026이다. 동결 모델의 LR은0.001, 마지막 블록·LLRD의 최대LR은3e-5다. Scheduler는 고정 또는 optimizer step 기준 warmup10%+cosine이다. Frozen 대 파인튜닝에서는 학습률도 바뀌므로 학습 범위만의 순수 효과가 아닌 이 레시피들의 비교다.

각 실행의 Best는 **검증 AP 최대값, 동점이면 먼저 나온 에포크**다. 설정은 세 시드 Best의 평균AP로 비교했다. AP는 `sklearn.metrics.average_precision_score`다. AUROC는 같은 Best 에포크의 보조 지표다.

`best.pt`, 마지막 완료 에포크의 `last.pt`, `history.csv`, `completed.json`, 설정·환경·소스 지문을 저장한다. 재개 시 optimizer·scheduler·난수·배치 순서 상태를 복원한다. 학습 전 소량 점검은32개 학습 영상으로 실행하며 검증 성능으로 사용하지 않는다.

## 최종 선택과 평가

Frozen ViT+CLAHE+pos_weight3이 비교한9개 설정 중 평균 검증 AP가 가장 높아 최종 레시피로 선택됐다. `pos_weight=3`은 학습 음성/양성 비3,057/1,019에 근거한 비교값이다. Focal Loss·증강 학습·LLRD+CLAHE는 최종 비교 범위에 포함하지 않았다.

선택 레시피의 세 시드 중 검증 AP가 가장 높은 seed123·epoch8을 최종 체크포인트로 선택했다. 검증 민감도≥0.95를 만족하는 가장 높은 임계값0.28858962655067444를 저장했다. 분류 규칙은 `score >= threshold`다. 선별 보조를 가정한 운영점으로 임상적 최적 임계값을 의미하지 않는다.

테스트는 체크포인트·전처리·임계값을 고정해 평가했다. 이전 예비 모델에서 같은 테스트 분할을 평가한 이력이 있으므로 프로젝트 전체에서 처음 공개한 테스트셋이라고 주장하지 않는다. 최종 레시피 선택에는 검증 지표를 사용했고 최종 테스트 결과로 추가 튜닝하지 않았다.

최종 checkpoint SHA256: `38634d136f1cb469862d1d76048e4d0dd9a31248f0dd87cf76ba0a61a59cfcfe`.

환자 단위 부트스트랩은4,621명을 균일 복원 추출하고 선택된 환자의 모든 영상을 함께 포함하는1,000회(seed42) percentile 방식이다. 영상 단위 지표에 환자 내 상관을 반영하며 학습·모델 선택·임계값 선택 불확실성은 포함하지 않는다.

## 확률 보정과 설명 분석

확률 보정은 신뢰도 곡선,10개 동일 너비 구간 ECE, Brier score, log loss로 진단했다. Brier/log loss는 순수 보정만의 지표가 아니며 구별 능력과 양성 비율도 영향을 준다. 실제 보정은 하지 않았다. 이후 보정한다면 검증 데이터로만 추정하고 이미 테스트를 본 후의 사후 분석임을 명시해야 한다.

설명 사례는 TP/FN/FP/TN 각3장이다. 범주 안에서 환자를 중복하지 않고 TP/FP는 고점수, FN/TN은 저점수 순으로 선택했다. 전체 오류를 대표하는 무작위 표본이 아니다.

Grad-CAM은1·6·12블록의 `layernorm_before`를 사용했다. `(B,197,768)`에서 CLS를 제외하고196개 패치의 기울기 가중합을14×14로 복원한 뒤224×224로 보간했다. 양성 로짓과 음성 로짓(-z)을 구분하고 맵별 최대값으로 정규화했다. 분류층 무작위화만 점검했으며 전체 본체의 순차 무작위화 검증은 수행하지 않았다.

Attention rollout은12개 head 평균→identity 추가→행 정규화→12층 행렬 곱→최종 CLS에서 입력 패치로의 값을 사용했다. Head pruning은 하지 않았다. 동결 본체의 일반 rollout은 폐렴 분류층에 의존하지 않는다. 분류층을0으로 바꿔도 모든 attention이 정확히 동일함을 확인했다. Grad-CAM과의 일치는 병변 위치 타당성을 입증하지 않는다.

## 참고

- [데이터 원 논문](https://arxiv.org/abs/1705.02315)
- [ViT 원 논문](https://arxiv.org/abs/2010.11929)
- [ViT Grad-CAM 구현 설명](https://github.com/jacobgil/pytorch-grad-cam/blob/master/tutorials/vision_transformers.md)
- [Attention rollout 원 논문](https://aclanthology.org/2020.acl-main.385/)
- [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)
- [확률 보정과 지표](https://scikit-learn.org/stable/modules/calibration.html)
