# ko-en-transformer

2026-2학기 국립군산대학교 딥러닝(김정훈 교수님) 텀프로젝트
AIHub 한-영 말뭉치를 이용한 Transformer 기반 한→영 기계번역

- 작성자: 한건희 (Gunhee Han)
- 데이터: [nayohan/025_daily_translation](https://huggingface.co/datasets/nayohan/025_daily_translation) — AIHub 일상생활 및 구어체 한-영 번역 병렬 말뭉치 (수업 지정 [통합본](https://huggingface.co/datasets/nayohan/aihub-en-ko-translation-12m)의 하위 데이터셋, 통합본은 접근이 막혀 사용하지 못함)
- 평가 지표: BLEU (sacrebleu)

## 환경 설정 (컴퓨터마다 한 번)
GPU용 PyTorch는 CUDA 버전에 맞춰 따로 설치합니다. 정확한 명령은 https://pytorch.org/get-started/locally/ 에서 확인.

**Windows (개인 PC, RTX 3080)** — PowerShell
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Linux (연구실 서버, RTX 5090)**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

**데이터 준비 (양쪽 공통)**
```bash
python prepare_data.py
```

## 파일 구성
| 파일 | 역할 | 보고서 항목 |
|---|---|---|
| `prepare_data.py` | 정제 → 길이 필터 → 분할 → 사전 (모든 실험 공통) | (2) 데이터 전처리 |
| `model.py` | Encoder–Decoder Transformer | (3) 모델 설계 |
| `train.py` | 학습, loss 기록 | (4) 학습 설정, (5) 학습 결과 |
| `evaluate.py` | BLEU, 번역 예시, Attention Map | (6) 평가 및 분석 |
| `configs/` | 실험별 설정 | (7) 튜닝 |
| `results/` | 그래프, 수치, 번역 예시 | (5)~(7) 근거 |
| `decision_log.md` | 결정과 근거 기록 | 전 항목 |

## 실험 기록
| 태그 | 변경점 | BLEU | 비고 |
|---|---|---|---|
| exp1-baseline | | | |
