# 최종 평가 보고서

- [제출용 PDF](CXR_Final_Evaluation_Report.pdf): 데이터 분할부터 실패 사례까지8개 평가 항목과27회 실험 비교를 담은10쪽 보고서
- [편집용 Word](CXR_Final_Evaluation_Report.docx): 제목·본문·표를 직접 수정할 수 있는 문서. 그래프와 사례 그림은 이미지로 포함
- [수정 가능한 원고](final_report.md): PDF와 같은 내용을 Markdown으로 저장한 버전
- [항목별 수행 범위](report_coverage.json): 외부 검증·장비별 분석 등 미수행 범위 포함

보고서의 수치는 `outputs/reports/`의 저장된 결과에서 읽는다. 새 추론·모델 학습·보정은 수행하지 않는다. 그림은 `assets/` 및 기존 결과 폴더를 사용한다.

```bash
python -m pip install reportlab pandas Pillow
python reports/build_final_report.py
```

기본 글꼴은 Windows의 맑은 고딕이다. 다른 환경에서는 한글을 지원하는 TrueType 글꼴을 `--font-regular`, `--font-bold`로 지정한다. 보고서 내용·레이아웃의 재생성 원본은 `build_final_report.py`이며, 다시 실행하면 PDF와 Markdown을 함께 갱신한다. Markdown만 별도로 수정하면 PDF에 자동 반영되지는 않는다.

Word 버전 재생성에는 `python-docx`도 필요하며 `python reports/build_editable_report.py`를 실행한다. Word 파일에서 직접 수정한 내용은 PDF나 생성 코드에 자동 반영되지 않는다. 재생성 전에 직접 수정한 문서는 별도 이름으로 보관한다.

외부 기관 검증과 장비 식별 정보에 따른 분석은 수행하지 않았다. 캘리브레이션은 상태 진단까지이며 실제 사후 보정은 미적용이다.
