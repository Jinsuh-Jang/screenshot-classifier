# Screenshot Activity Classifier

Windows 화면을 주기적으로 캡처하고, 학습된 EfficientNet-B0 모델로 현재 작업 유형을 분류하는 GUI 애플리케이션입니다.

기본 분류 클래스:

- 코딩/문서
- 미디어 시청
- 게임
- 웹서핑
- 커뮤니케이션
- 시스템/파일
- 기타/판단 불가

저장소에는 `models/best_model.pt` 체크포인트 하나가 포함됩니다. 일반 사용자는 별도 데이터 수집이나 학습 없이 GUI 앱만 실행하면 됩니다.

## 1. 추론 앱

### 설치

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

일반 사용자가 별도 CUDA 환경 없이 실행할 수 있도록 `requirements.txt`는 CPU 전용 PyTorch를 사용합니다. 앱의 기본 추론 장치도 CPU입니다.

### 실행

```powershell
.\run_app.bat
```

또는:

```powershell
python app.py
```

앱 동작:

- 시작 후 10초 뒤 첫 캡처 및 추론
- 이후 10초 간격으로 계속 추론
- 최근 5회 softmax 평균으로 결과 안정화
- 2순위 클래스는 확률이 20% 이상일 때만 표시
- 확률 표시 여부 선택
- 캡처 이미지 저장 여부 선택
- 개별 추론 결과 로그 조회

캡처 이미지를 저장하지 않으면 추론 직후 이미지는 폐기하고 결과값만 `app_logs/`에 기록합니다.

주요 옵션:

```powershell
python app.py --checkpoint models\best_model.pt
python app.py --initial-delay 10 --interval 10
python app.py --smoothing-window 5
python app.py --second-threshold 0.20
python app.py --device cpu
python app.py --test-once
```

## 2. 데이터 수집

데이터 수집부터 학습까지의 과정은 기본 앱 실행에 필요하지 않습니다. 자신의 화면 데이터로 모델을 재학습하려는 경우에만 사용합니다.

```powershell
.\run_collector.bat
```

수집기 GUI 기본값:

- 저장 루트: `data/`
- 캡처 간격: 10초
- 수집 시간: 무제한
- 상세 링크 저장: 켬
- 이미지: `384x216` JPG

수집 중에는 설정이 잠기며, `종료` 버튼을 누르면 다시 변경할 수 있습니다.

저장 구조:

```text
data/
  2026-06-19/
    metadata.csv
    metadata.jsonl
    images/
      20260619_062412_887438.jpg
```

날짜가 바뀌면 새 날짜 폴더와 CSV가 자동 생성됩니다. 같은 날짜에는 기존 CSV 뒤에 계속 추가됩니다.

CLI 사용 예:

```powershell
python collector.py --no-gui --once
python collector.py --no-gui --interval 10
python collector.py --no-gui --duration 600
python collector.py --no-gui --redact-url
python collector.py --no-gui --out another_dataset
```

## 3. 데이터 전처리

```powershell
python scripts\prepare_dataset.py --overwrite
```

기본 입력은 수집기의 기본 저장 루트인 `data/`입니다. 기본 동작은 모든 전처리 결과를 `train.csv`에 넣고 validation을 자동 생성하지 않습니다.

전처리 내용:

- 같은 창이 3회 이상 연속 유지되면 첫 번째와 마지막 샘플 제거
- 17x9 dHash 기준 유사 화면 제거
- 거의 검은 화면 제거
- 앱 이름과 URL 도메인 기반 자동 라벨링
- `384x216` JPG 생성

자동 라벨 규칙은 [`configs/label_rules.toml`](configs/label_rules.toml)에 분리되어 있습니다. 코드를 수정하지 않고 앱, 실행 경로, 도메인 suffix 규칙을 추가할 수 있습니다. 수집기의 브라우저 URL 감지 목록도 이 파일의 `browser_processes`를 공유합니다.

라벨 결정 우선순위:

1. 프로세스 정확 일치
2. 프로세스명 부분 일치
3. 실행 파일 경로 부분 일치
4. URL 도메인 suffix 일치
5. 브라우저 기본값 `web_browsing`
6. 판단 불가 `idle_unknown`

웹 콘텐츠의 주제는 추측하지 않고 현재 도메인의 기본 성격을 따릅니다. 예를 들어 YouTube의 게임 영상은 `media`, FMKorea의 게임 영상과 OP.GG 전적 조회는 `web_browsing`입니다. 실제 게임 프로세스나 게임 런처만 `game`으로 분류합니다.

출력 구조:

```text
prepared_dataset/
  images/
    train/
    val/
  manifest.csv
  train.csv
  val.csv
  summary.json
```

`val.csv`는 기본적으로 헤더만 있는 빈 파일입니다. validation이 필요하면 전략을 명시적으로 선택합니다.

```powershell
# 클래스별 시간순 뒤쪽 20%를 validation으로 사용
python scripts\prepare_dataset.py --val-strategy stratified-tail --val-ratio 0.2 --overwrite

# 특정 수집 루트를 validation으로 사용
python scripts\prepare_dataset.py --sources data another_dataset `
  --val-strategy source --val-sources another_dataset --overwrite

# 여러 수집 루트를 모두 train으로 통합
python scripts\prepare_dataset.py --sources data another_dataset `
  --val-strategy none --overwrite
```

주요 전처리 옵션:

```powershell
python scripts\prepare_dataset.py --image-width 448 --image-height 252 --overwrite
python scripts\prepare_dataset.py --duplicate-threshold -1 --overwrite
python scripts\prepare_dataset.py --stable-window-min-run 0 --overwrite
python scripts\prepare_dataset.py --max-same-url 20 --overwrite
python scripts\prepare_dataset.py --label-rules configs\label_rules.toml --overwrite
```

원본 수집 데이터는 수정하지 않습니다. 자동 라벨은 `active_process`, `process_path`, `url`을 기준으로 생성하며 창 제목의 내용은 라벨 결정에 사용하지 않습니다.

## 4. 모델 학습

validation을 사용할 경우 전처리 단계에서 먼저 명시적으로 생성해야 합니다.

```powershell
python scripts\prepare_dataset.py --val-strategy stratified-tail --val-ratio 0.2 --overwrite
python scripts\train.py --config configs\train.toml
```

학습 하이퍼파라미터는 [`configs/train.toml`](configs/train.toml)에 버전 관리합니다. `train.py`의 CLI 기본값을 문서에서 복제하지 않고 이 설정 파일을 단일 기준으로 사용합니다.

```powershell
python scripts\train.py --config configs\train.toml
```

기본 학습 설정:

- ImageNet pretrained EfficientNet-B0
- 입력 크기 `384x216`
- 30 epochs
- batch size 16
- class-weighted cross entropy
- class-balanced sampler
- epoch 1~5: classifier 학습
- epoch 6부터: 마지막 feature block 2개 fine-tuning
- classifier learning rate `3e-4`
- backbone learning rate `3e-5`
- 학습 환경에 CUDA PyTorch가 설치되어 있으면 CUDA 자동 사용
- validation macro F1 기준 `best_model.pt` 저장

특정 실험에서만 값을 바꾸려면 TOML을 복사해 새 설정 파일을 만들거나 CLI로 일부 값만 덮어쓸 수 있습니다.

```powershell
python scripts\train.py --config configs\train.toml --batch-size 32
```

학습 결과:

```text
runs/
  exp_YYYYMMDD_HHMMSS/
    best_model.pt
    train_config.toml
    config.json
    label_map.json
    history.csv
    classification_report.json
    confusion_matrix.json
    predictions_val.csv
```

validation 없이 학습하면 train macro F1 기준으로 체크포인트를 저장하므로 실제 일반화 성능 판단에는 적합하지 않습니다.

## 5. 개인정보 주의

- 스크린샷에는 개인 메시지, 문서, 결제 정보 등이 포함될 수 있습니다.
- 원본 데이터와 앱 로그는 외부에 업로드하지 않는 것을 권장합니다.
- 브라우저 URL은 토큰이나 검색어를 포함할 수 있습니다. 필요하면 `--redact-url`을 사용하세요.
