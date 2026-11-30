# 실행과 재현

## 결과만 읽거나 집계를 다시 만들기

원본 영상·가중치 없이도 저장소의 실행 기록으로27회 비교표와 학습 곡선을 재생성할 수 있다.

```bash
python -m pip install pandas numpy matplotlib
python -m scripts.summarize_portfolio
```

`notebooks/04_Results.ipynb`은 저장된 CSV·그림을 읽는 결과 노트북이다. 학습이나 모델 선택을 다시 수행하지 않는다. 최종 CI·하위그룹·설명 그림은 저장된 결과이며 전체 재계산에는 별도 입력이 필요하다.

## 학습 환경과 데이터

실제 본 실험: RTX5080 Laptop GPU(약16GB), WSL2/Linux, Python3.12.3, torch2.14.1+cu130, torchvision0.29.1+cu130, transformers4.57.6. 각 실행의 `runtime.json`과 `environment.txt`를 보존했다. Windows 네이티브 설치 도구도 제공하지만 실제27회가 실행된 환경과 구분한다. [Windows 설치 안내](GPU_RUN.md)

원본 영상과 메타데이터는 [NIH 배포](https://nihcc.app.box.com/v/ChestXray-NIHCC)에서 준비한다. 저장소는 원본 데이터·가중치를 재배포하지 않는다.

```text
data/raw/Data_Entry_2017.csv
data/raw/images/<Image Index>.png
experiments/splits/train.csv  # 고정 분할, Git 포함
experiments/splits/val.csv
experiments/splits/test.csv
```

원본 영상은 학습4,076장, 검증16,872장, 테스트16,725장에 해당하는 파일이 필요하다. 학습·검증만 전송한 ZIP에는 테스트 영상이 없을 수 있다.

```bash
python -m pip install -r requirements-gpu-common.txt
python -m scripts.check_gpu
python -m scripts.prepare_gpu_data
python -m scripts.preview_vit_batch
python -m scripts.run_comparison --smoke
python -m scripts.run_comparison
```

먼저 환경에 맞는 CUDA torch/torchvision을 설치해야 한다. 새 환경에서 전체 학습을 다시 실행한 검증은 아직 하지 않았다. `params.yaml`은 최종 레시피를 담는다. 새로운 결과 경로가 필요하면 `experiment_id`를 바꾼다. 설정·소스가 기존 실행과 다르면 runner가 해당 폴더에 이어 쓰지 않고 중단한다.

다른 실험은 `params.yaml`에서 모델·`vit_training`·`scheduler`·`lr`·`clahe`·`pos_weight`를 바꾼다. 실제 과거 설정은 `outputs/reports/*/records/`의 실행별 `config.json`·`params.resolved.yaml`에 남아 있다. 과거 기록은 입력 설정으로 수정하지 않는다.

## 고정 테스트 목록 설치

학습 준비 도구는 train/val만 설치한다. 테스트 평가 전에 원본 테스트 영상을 준비하고 아래 코드를 저장소 루트에서 실행한다. 다른 테스트 목록을 새로 만들지 않는다.

```python
from pathlib import Path
import hashlib, json, shutil
spec = json.loads(Path('experiments/test_split.json').read_text())
source, target = Path(spec['source']), Path(spec['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest() == spec['sha256']
if target.exists():
    assert hashlib.sha256(target.read_bytes()).hexdigest() == spec['sha256']
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
```

## 평가와 해석 재계산

최종 학습 실행 폴더의 `best.pt`, `preprocessor_config.json`, `completed.json`이 있어야 새 예측을 생성할 수 있다. 아래 `<run_dir>`은 해당 폴더로 바꾼다. 기존 평가 폴더가 있으면 덮어쓰지 않는다.

```bash
python -m src.evaluate <run_dir> --split val --device cuda
python -m src.evaluate <run_dir> --split test --device cuda
```

최종 분석은 이미 확정한 checkpoint SHA256·검증 예측 해시·임계값을 대조한다. 최종 평가 전송 ZIP의 구성은 다음과 같다.

```text
config.json, completed.json, history.csv, threshold_selection.json
val_evaluation/metrics.json, val_evaluation/predictions.csv
test_evaluation/metrics.json, test_evaluation/predictions.csv
```

전체 예측 CSV와 가중치 ZIP은 Git에 포함하지 않는다. 로컬에 보관한 전송 파일이 있을 때 다음 순서로 재계산한다. 아래 시각화는 소수 사례를 CPU에서 실행한다.

```bash
python -m scripts.analyze_final_predictions /path/to/final_vit_evaluation_results.zip
python -m scripts.analyze_final_diagnostics
python -m scripts.visualize_final_vit --backup /path/to/vit_clahe_posweight3_best_backup.zip
python -m scripts.attention_rollout_final
```

가중치 ZIP에서 최종 seed123만 로컬 `outputs/models/final_vit_seed123/`에 복원한다. 기존 테스트 점수와의 허용 오차1e-4 및 checkpoint SHA256을 대조한다. 기본 백업 경로는 사용자의 Downloads이며 `--backup`으로 다른 경로를 지정한다. 영상·메타데이터가 없으면 진단/시각화를 재실행할 수 없지만 저장된 결과는 읽을 수 있다.

실제 확률 보정은 수행하지 않았다. 향후 temperature scaling 등을 적용한다면 검증 데이터로만 추정하고 임계값 변환/재설정도 검증에서 결정한다. 기존 최종 테스트 결과는 보존하고 사후 분석과 구분한다.

## 코드 점검

```bash
python -m unittest discover -s tests
```

검사는 설정 오류 거부, 고정 데이터 준비, LLRD 파라미터 그룹·scheduler 및 재개 상태 등을 다룬다. 이 테스트가 전체 GPU 재학습 재현을 보장하지는 않는다.
