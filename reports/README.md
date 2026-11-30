# 최종 평가 보고서

- [제출용 PDF](CXR_Final_Evaluation_Report.pdf): 데이터 분할부터 실패 사례까지8개 평가 항목과27회 실험 비교를 담은10쪽 보고서
- [수정 가능한 원고](final_report.md): PDF와 같은 내용을 Markdown으로 저장한 버전
- [항목별 수행 범위](report_coverage.json): 외부 검증·장비별 분석 등 미수행 범위 포함

보고서의 수치는 `outputs/reports/`의 저장된 결과에서 읽는다. 새 추론·모델 학습·보정은 수행하지 않는다. 그림은 `assets/` 및 기존 결과 폴더를 사용한다.

```bash
python -m pip install reportlab pandas Pillow
python reports/build_final_report.py
```

기본 글꼴은 Windows의 맑은 고딕이다. 다른 환경에서는 한글을 지원하는 TrueType 글꼴을 `--font-regular`, `--font-bold`로 지정한다. 보고서 내용·레이아웃의 재생성 원본은 `build_final_report.py`이며, 다시 실행하면 PDF와 Markdown을 함께 갱신한다. Markdown만 별도로 수정하면 PDF에 자동 반영되지는 않는다.

외부 기관 검증과 장비 식별 정보에 따른 분석은 수행하지 않았다. 캘리브레이션은 상태 진단까지이며 실제 사후 보정은 미적용이다.
