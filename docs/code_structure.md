# 코드와 폴더 구조

실험 설정은 저장소 루트의 `params.yaml`에서 관리한다. 실행별 `config.json`과 `params.resolved.yaml`은 실행 당시 설정을 보존한 기록이다.

## 폴더별 역할

| 폴더 | 내용 |
|---|---|
| `src/` | 데이터 로딩, 입력 변환, 모델, 최적화, 학습과 평가 |
| `scripts/` | 데이터 준비, 입력 점검, 반복 실행, 결과 집계와 해석 |
| `tests/` | 설정 검증, 고정 분할 설치, LLRD·scheduler·재개 검사 |
| `notebooks/` | 데이터 탐색 → 전처리 → 학습 실행 → 결과 확인 |
| `experiments/` | 고정 분할 목록과 해시 정보 |
| `outputs/` | 데이터 점검 근거, 27회 실험 기록과 최종 평가 결과 |
| `reports/` | 보고서, 원고, 그림과 생성 코드 |
| `docs/` | 방법, 결과, 재현 안내와 입력 점검 설명 |
| `data/` | 로컬 원본 영상·메타데이터와 작업용 분할 목록 |

## 주요 실행 파일

| 구분 | 파일과 역할 |
|---|---|
| 입력 | `src/dataset.py`, `src/preprocessing.py`: 영상·라벨 연결과 입력 변환 |
| 모델 | `src/model.py`, `src/vit_model.py`: DenseNet·ViT와 학습 대상 범위 |
| 학습 | `src/train.py`, `src/optimization.py`, `src/experiment_config.py`: 학습·Best 저장·재개, LLRD·scheduler, 설정 검증 |
| 실행 준비 | `scripts/prepare_gpu_data.py`, `scripts/check_gpu.py`: 고정 분할·영상 경로와 GPU 동작 확인 |
| 반복 실행 | `scripts/run_comparison.py`: `params.yaml`의 모델·시드 순차 실행 |
| 평가 | `src/evaluate.py`, `scripts/analyze_final_predictions.py`: 검증·테스트 예측과 환자 단위 부트스트랩 |
| 진단 | `scripts/analyze_final_diagnostics.py`: 확률 보정 상태·하위그룹·오류 사례 |
| 설명 시각화 | `scripts/visualize_final_vit.py`, `scripts/attention_rollout_final.py`: Grad-CAM·분류층 무작위화·rollout 비교 |
| 집계 | `scripts/summarize_portfolio.py`: 27회 기록 대조, 비교표와 학습 곡선 |
| 보고서 | `reports/build_final_report.py`, `reports/build_editable_report.py`: 저장된 결과로 PDF·Markdown·Word 생성 |

## 데이터 준비와 입력 점검

`inspect_dataset.py`, `summarize_metadata.py`, `make_patient_splits.py`, `prepare_active_dataset.py`, `download_selected_images.py`, `finalize_image_qc.py`, `deduplicate_manifests.py`는 데이터 준비 단계별 도구다. 실행 순서와 근거는 [데이터 QC](dataset_selection_and_qc.md)에 정리했다.

`preview_preprocessing.py`, `compare_preprocessing.py`, `preview_augmentation.py`, `preview_vit_batch.py`는 입력과 라벨 연결을 확인하는 도구다. 증강은 시각 점검까지만 수행했고 본 학습에는 적용하지 않았다.

## 파일 이름 규칙

코드와 보조 문서는 소문자 `snake_case`를 사용한다. 노트북은 읽는 순서를 나타내는 `01_`~`04_` 접두사를 사용한다. 주요 안내 문서는 `README.md`, `METHODS.md`, `RESULTS.md`, `REPRODUCIBILITY.md`로 구분하며, 이미 배포한 보고서의 링크가 유지되도록 이 이름은 보존한다. 의존성 목록은 일반적인 이름인 `requirements.txt`를 사용한다.

원본 데이터의 파일명, 모델 실행 ID, 결과 기록의 `params.resolved.yaml` 및 TP·FN·FP·TN 분류 표기는 출처·실행 규칙에 따라 유지한다. 과거 실행 기록의 경로와 해시는 당시 실행 근거이므로 현재 파일 이름에 맞춰 고치지 않는다.
