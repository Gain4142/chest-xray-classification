# 문서 안내

현재 최종 결과는 아래 순서로 읽는다.

제출용 결과물: [최종 평가 보고서 PDF](../reports/CXR_Final_Evaluation_Report.pdf), [보고서 원고](../reports/final_report.md).

1. [프로젝트 요약](../README.md): 목적,27회 비교,최종 테스트,핵심 한계
2. [METHODS](METHODS.md): 데이터·분할·입력·학습 범위·선택·평가 규칙
3. [RESULTS](RESULTS.md): 비교와 학습 곡선,최종 테스트,확률 보정·하위그룹·오류·설명 분석
4. [REPRODUCIBILITY](REPRODUCIBILITY.md): 환경과 재실행 순서,필요한 외부 입력
5. [결과 노트북](../notebooks/04_Results.ipynb): 저장된 표·그림을 읽는 결과 흐름

보조 문서: [데이터 QC](dataset_selection_and_qc.md), [GPU 설치](GPU_RUN.md), [ViT 입력 점검](VIT_INPUT_REVIEW.txt), [완료 체크리스트](PROJECT_ROADMAP.txt), [코드 역할](CODE_INVENTORY.txt).

다음 문서는 해당 시점의 개발·예비 실험 기록이다. 당시의 완료/미완료 표시와 모델 경로는 현재 상태가 아니며,본27회 비교표에는 CPU/Colab 예비 결과를 합치지 않았다.

- `baseline_cpu_benchmark.md`, `baseline_training.md`: CPU 시점의 준비·예비 실행
- `vit_clahe_10epochs.md`, `vit_error_analysis.md`, `gradcam_review.md`: 이전 후보의 실험·설명 기록
- `experiment_plan.md`, `week1_readiness.md`, `project_progress_audit.md`: 초기 계획·중간 진행 기록
- `clahe_comparison.md`, `augmentation_review.md`, `preprocessing_and_visual_qc.md`: 입력 전처리 구현·시각 검토 기록

과거 기록과 원본 백업은 보존하며 최종 문서에서 과거 지표를 현재 최종 결과로 인용하지 않는다.
