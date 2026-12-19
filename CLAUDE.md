# CLAUDE.md — ko-en-transformer 인수인계

군산대 딥러닝(김정훈 교수님) 기말 텀프로젝트. 작성자: 한건희 (Gunhee Han), GitHub `hgh1122/ko-en-transformer`.
이 파일은 claude.ai 세션(12/16~12/19)에서 진행한 내용을 Claude Code로 이어가기 위한 요약이다.
**결정과 근거의 원본은 `decision_log.md`**. 이 파일과 다르면 decision_log를 따른다.

## 과제 조건
- Practice 9 데이터셋 중 택1 → **기계번역(한→영)** 선택
- 제출: (1) 파이썬 소스코드, (2) 보고서. **이메일 제출 마감 12/20(일) 23:59** (eClass 마감 12/17은 지남)
- 보고서 7개 항목: (1) 데이터·작업 개요 (2) 전처리 (3) 모델 설계 (4) 학습 설정 (5) 학습 결과(loss 그래프) (6) 평가·분석(관측된 문제점 포함) (7) 튜닝·재학습·재평가
- 교수님 강조: 구현 자체보다 **"왜 이런 방향으로 개발했고 어떻게 유도했는지"** 설명이 중요

## 작업 방식 (사용자가 정한 규칙 — 반드시 지킬 것)
1. **결정은 사용자가 한다.** 결정할 게 생기면 선택지별 장단점·보고서 관점·강의 근거를 먼저 보여주고, 정해지면 코드를 쓴다. 완성본을 먼저 들이밀지 말 것.
2. **강의자료 근거를 과장하지 않는다.** 근거를 댈 때 비중을 표시: **중점**(여러 장 다룸) / **언급만**(한 줄·하위 항목) / **실습**(Practice) / **자료 밖**. "언급만"을 핵심 근거로 내세우지 말 것.
3. 수업에서 안 다룬 것(자료 밖)에는 시간을 쓰지 않는다. 필요한 건 기본값으로 처리하고 넘어간다.
4. 원칙: **Practice 7 TinyTransformer를 출발점으로, 실험 변수(헤드 수) 외에는 최소한만 바꾸고 바꿀 때마다 이유를 decision_log에 남긴다.**
5. 파일 수정은 Claude가 한다. **`git add`/`commit`/`push`는 사용자가 직접**(작성자 기록 때문). Claude는 커밋 메시지 예시만 제안: `[영역] 무엇 — 왜` 형식.
6. 코드 설명: 실제 코드 블록 + 각 블록의 역할 + 변수/텐서 모양 변화(B, S, T, D). 사용자는 C에 능숙하고 파이썬 문법은 익히는 중 → 파이썬 특유 문법은 C와 비교해 짧게.
7. 답은 한국어. 거듭제곱은 `e^x`처럼 `^`로 (HTML `<sup>` 금지).
8. 확인하지 않은 내용은 "확인 필요"로 표시하고, 실행 결과로 확인되면 decision_log를 갱신한다.
9. 선택지를 비교할 때는 **"보고서 쓸 때 어느 쪽이 쉬운가 / 의도가 잘 드러나는가"** 관점을 같이 보여준다. 사용자는 의도가 드러나는 선택을 선호한다. 정한 것도 마음에 안 들면 나중에 바꿀 수 있다.
10. **직접 확인할 수 있는 건 직접 확인한다.** 파일·결과(stats.json, 그래프, 로그)를 사용자에게 붙여 달라고 하지 말고 직접 열어 본다. 사용자에게 다시 시키는 일을 최소화한다.
11. 가상환경·패키지·설치처럼 **실행 전에 필요한 준비는 먼저 챙긴다** (이전 세션에서 가상환경 안내를 빠뜨려 지적받음).
12. 너무 앞서가지 않는다. 사용자가 지금 무엇을 하는지 이해하면서 진행하는 게 우선이다. 단계마다 무엇을 왜 하는지 짧게 알린다.
13. "진행률"을 물으면 과제 전체 진행률(보고서 7개 항목 기준)로 답한다.
14. 긴 학습(수십 분 이상)을 실행하기 전에는 어디서(PC/서버) 돌릴지 사용자에게 확인한다.

## 환경
- 개인 PC: Windows, RTX 3080, `D:\Deeplearning\ko-en-transformer`. git은 MSYS2 UCRT64 터미널, 파이썬은 **PowerShell + `.venv`**(Windows Python 3.11.9, torch 2.11.0+cu128)
- 연구실 서버: Linux, RTX 5090 (2장 추정, `nvidia-smi`로 확인 필요), cu128 PyTorch 필요. 아직 세팅 안 함 → README "환경 설정" 참고
- HuggingFace CLI는 `hf` (huggingface_hub 2.x). `.gitattributes`로 LF 통일
- 진행 막대(tqdm)는 터미널에서만 표시, nohup 로그에는 epoch 요약 줄만

## 지금까지 결정 (요약)
- **데이터**: 수업 지정 `nayohan/aihub-en-ko-translation-12m`이 gated로 막혀 → 같은 출처 하위셋 `nayohan/025_daily_translation`(일상·구어체 270만 쌍). 행마다 원문 언어(source)가 en/ko 섞임 → (ko, en)으로 맞춤, 번역문은 사람 번역 `target_text` 사용
- **전처리**(실행 완료): 40만 무작위 추출(seed 42) → 기본 정제(NFC, 1글자 이하·언어 섞임·중복; 중복 16,109개≈4%) → 언어별 p95 길이 제한(ko 53자, en 110자) → train 30만 / val 5천 / test 5천. 문자 단위 Tokenizer(Practice 7 방식) 고정, 사전 ko 1,853 / en 134 (train만으로 생성)
- **제외한 것**: 데이터 양 비교(10/20/30만)·Tokenizer 비교 — 자료 밖이라 제외
- **모델** (`model.py`, 검증 완료): Practice 7 구조 기반, 3층, Sinusoidal 위치 정보(Lecture 6 15~16쪽; en p95 110 > Practice 7 위치 표 64), d_model 256, FFN 512, dropout 0, 헤드 수 = 실험 변수. 헤드 1/4/8 파라미터 수 동일 확인(Lecture 6 41쪽). cross-attention 헤드별 가중치 `[B, h, T, S]` 반환
- **학습** (`train.py`): Practice 7 학습 루프 그대로(Teacher forcing, CE ignore PAD, AdamW, clip 1.0). 배치 128(3080: 300 step 17초, 1.16GB), epoch 30, valid loss 최저 epoch 저장
- **학습률 0.003 → 0.001**: 0.003은 loss가 3.15에서 정체 = 영어 글자 빈도만 맞힐 때 loss(3.142)와 같음 → 300 step 비교(0.001: 1.76, 0.0005: 1.92) 후 0.001 채택. `results/lrcheck_compare.png`. 전체 학습에서 불안정하면 0.0005 재검토
- **실험**: `exp1_baseline`(헤드 4) → `exp2_heads1`, `exp2_heads8` (config는 heads만 다름)

## 강의자료 근거 (페이지는 슬라이드 하단 번호)
- Lecture 6 Transformer: seq2seq+attention 복습 6~8, 구조 12~13("보통 6층" 13쪽=언급만), 위치 인코딩 14~16(중점), Encoder 18 / Decoder 19, Self-attention 24~33(중점), Masked 34~37(중점), Multi-head 38~41(중점, 41쪽: 헤드 수와 무관하게 파라미터 동일, 헤드별 역할 분화), FFN 43, Residual 44, LayerNorm 45~46, 요약 47
- Practice 7 Transformer(QA, 문자 단위): NFC·특수토큰 15, 학습 데이터로만 사전 16~17, Padding 20, Teacher forcing 23, 구조 24(d_model 96, 4 heads, FFN 192), 위치(학습형) 26, Padding/Causal mask 28, CE ignore_index 29, 학습 루프 30, train/valid loss 해석 32, argmax 생성·EOS 종료 33, Attention Map(4 head 평균, "인과적 설명의 증거는 아님") 36, 작은 실험 43(②head별 Map 비교, ③epoch 10 vs 200), Source Code 06~22
- Practice 5: GRU+attention 번역(seq2seq) — "왜 RNN이 아니라 Transformer인가" 근거
- Lecture 3: 경사하강법 학습률 α — 학습률 변경 근거
- **강의 PDF는 `lectures/` 폴더에 있음** (`.gitignore`로 GitHub 제외). 목록은 `lectures/README.md`. 근거를 댈 때는 추측하지 말고 해당 PDF를 직접 열어 확인할 것. 폴더가 없으면(새 컴퓨터 등) 사용자에게 `ko-en-transformer-lectures.zip`을 저장소 루트에 풀어 달라고 요청

## 현재 상태 (12/19 02시 기준, 전체 약 50%)
- 완료: GitHub 구성, 환경, 전처리 실행, model.py, train.py, 학습률 확인. 보고서 (1)~(4) 재료는 decision_log에 있음
- **다음 1**: 본 학습 3개 실행 (서버 2장 동시 또는 PC에서 baseline 먼저). 3080 기준 1 epoch ≈ 2분+, 30 epoch ≈ 1시간+
- **다음 2**: `evaluate.py` — 아직 뼈대만. 정할 것: 생성 방식(Practice 7 33쪽 argmax, 최대 길이 = en 110 + 여유), BLEU(sacrebleu corpus BLEU, test 5천), 번역 예시(잘된/틀린), 헤드별 cross-attention Map(Practice 7 36쪽·43쪽② 확장; 층·헤드 선택), 결과 저장 `results/<실험>/`
- 다음 3: 분석 → (6)장 관측된 문제점 → (7)장 헤드 1/4/8 비교(BLEU, loss, Attention Map)
- 다음 4: 보고서 작성(형식 미정 — 사용자에게 확인), README 실험 표 채우기, 이메일 제출
