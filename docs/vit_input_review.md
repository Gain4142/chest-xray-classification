# ViT 입력 배치 점검

학습 목록에서 음성·양성 라벨 영상을 각각 4장씩 선택하고, 원본과 CLAHE 적용 전후의 실제 DataLoader 입력을 비교했다.

- 배치 크기 `(8, 3, 224, 224)`와 유한한 입력값을 확인했다.
- 파일명·라벨이 학습 목록과 일치하는지 확인했다.
- 점검 전후에 호출자의 CPU torch 난수 상태가 유지되는지 검사했다.
- 로컬 실행과 그림 확인을 완료했다. 별도 GPU 환경에서 이 그림까지 다시 확인했다는 기록은 없다.

라벨 0은 `Pneumonia` 라벨이 없다는 뜻이며, 의학적으로 정상이라는 확진을 의미하지 않는다. 이 8장은 입력 연결을 점검하는 표본으로, 전체 라벨의 임상적 정확성을 검증하지는 않는다.

[배치 그림](../outputs/figures/vit_input_review/batch.png) · [검사 결과](../outputs/figures/vit_input_review/checks.json)

```bash
python -m scripts.preview_vit_batch
```
