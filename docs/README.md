# 문서 안내

제출용 결과물: [PDF](../reports/CXR_Final_Evaluation_Report.pdf), [편집용 Word](../reports/CXR_Final_Evaluation_Report.docx), [보고서 원고](../reports/final_report.md).

1. [프로젝트 요약](../README.md): 목적, 27회 비교, 최종 테스트와 한계
2. [METHODS](METHODS.md): 데이터·분할·입력·학습·선택·평가 규칙
3. [RESULTS](RESULTS.md): 실험 비교와 곡선, 최종 평가와 설명 분석
4. [REPRODUCIBILITY](REPRODUCIBILITY.md): 환경, 데이터와 재실행 순서
5. [결과 노트북](../notebooks/04_Results.ipynb): 저장된 표·그림을 읽는 결과 흐름

보조 문서: [데이터 QC](dataset_selection_and_qc.md), [GPU 실행](GPU_RUN.md), [최종 ViT 입력 점검](VIT_INPUT_REVIEW.txt), [진행 체크리스트](PROJECT_ROADMAP.txt), [코드 역할](CODE_INVENTORY.txt).

입력 구현 근거는 [전처리 시각 점검](preprocessing_and_visual_qc.md), [CLAHE 입력 비교](clahe_comparison.md), [약한 증강 시각 점검](augmentation_review.md)에 남아 있다. 증강은 구현·시각 검토했지만 본27회 학습에는 사용하지 않았다.

과거 CPU·Colab 예비 학습 코드, 노트북, 예비 모델 가중치와 당시 결과는 정리했다. 현재 저장소의 본 실험 기록은 `outputs/reports/`의 9개 설정·27회 비교와 최종 평가다.
