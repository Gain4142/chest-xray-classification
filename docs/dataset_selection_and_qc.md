# 데이터 선택과 품질 점검

## 데이터와 예측 대상

NIH ChestX-ray14 메타데이터112,120장·30,805명에서 `Pneumonia` 라벨 유무를 이진 타깃으로 사용한다. 양성 라벨 영상은1,431장이다. 음성은 정상 또는 폐렴 부재의 임상적 확진을 뜻하지 않는다. 원본 라벨의 임상적 정확성을 별도 검증하지 않았다.

출처: [NIH 배포](https://nihcc.app.box.com/v/ChestXray-NIHCC), [사용한 배포본](https://www.kaggle.com/datasets/nih-chest-xrays/data), [데이터 원 논문](https://arxiv.org/abs/1705.02315).

## 환자 단위 분할과 학습 표본

환자의 양성 영상 보유 여부로 층화해 사용자 정의 약70/15/15 분할(seed42)을 만들었다. 학습 양성1,019장은 모두 유지하고 음성3,057장을 추출했다. 검증·테스트는 해당 분할 전체를 유지하되 정확한 픽셀 중복 항목을 제외했다.

| 분할 | 환자 수 | 영상 수 | 양성 영상 | 양성 비율 |
|---|---:|---:|---:|---:|
| 학습 | 2,858 | 4,076 | 1,019 | 25.00% |
| 검증 | 4,621 | 16,872 | 218 | 1.29% |
| 테스트 | 4,621 | 16,725 | 194 | 1.16% |

집합 사이 환자 교집합은0명이다. 고정 목록은 `experiments/splits/`에 버전 관리하고 실행 시 `data/processed/reduced_train_full_eval_qc/`에서 사용한다. 해시는 [METHODS](METHODS.md)에 기록했다.

## 영상 검사와 중복 제외

후보37,679개 원본에 파일 존재·CRC·전체 디코드·크기·색상 모드 검사를 수행했다. 원본은1024×1024이며 회색조 L37,514장과 RGBA165장이었다. 파일 바이트 해시에는 중복이 없었지만 디코드 픽셀 해시에서6쌍을 발견했다.

모델 성능과 무관하게 사전에 정한 `test → val → train → filename` 보존 규칙으로6개 항목을 모델링 목록에서 제외했다. 검증과 테스트에서 각각3개 항목이 제외돼 최종37,673장을 사용한다. 원본 이미지는 유지했으며, 활성 목록의 정확한 픽셀 중복은0개다. 근접 중복 전체 검사는 수행하지 않았다.

근거 파일은 `outputs/metrics/dataset_qc/`의 `image_inventory.csv`, `image_qc_summary.json`, `pixel_duplicate_images.csv`, `duplicate_exclusions.csv`, `active_dataset_summary.csv`, `active_dataset_plan.json`이다.

## 입력 확인과 재현 경로

원본은 `data/raw/images/`, 메타데이터는 `data/raw/Data_Entry_2017.csv`에 둔다. RGB 변환·resize·정규화와 CLAHE 전후의 배치·파일명·라벨 대응은 [ViT 입력 점검](VIT_INPUT_REVIEW.txt)에 기록했다.

데이터를 처음부터 재구성하는 도구는 다음 순서다. 기존 활성 분할이 있으면 새 분할로 덮어쓰지 않는다.

```bash
python scripts/inspect_dataset.py
python scripts/summarize_metadata.py
python scripts/make_patient_splits.py
python scripts/prepare_active_dataset.py
python scripts/download_selected_images.py
python scripts/finalize_image_qc.py
python scripts/deduplicate_manifests.py
```

이미 준비된 영상과 고정 목록을 사용하는 실행 안내는 [REPRODUCIBILITY](REPRODUCIBILITY.md)를 따른다. 원본 영상·가중치·전체 예측은 Git에서 제외하고 집계와 고정 분할을 보관한다.
