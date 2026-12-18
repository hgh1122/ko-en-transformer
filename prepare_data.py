"""
prepare_data.py - 공통 전처리 (모든 실험에서 한 번만 실행)
보고서: (2) 데이터 전처리

할 일
  1. 데이터셋 불러오기 (전체에서 일부 무작위 추출)
  2. 정제 (정규화, 짧은 문장·언어 섞인 문장·중복 제거)
  3. 길이 분포 기록 -> 길이 제한 결정 -> 필터
  4. train / val / test 분할 후 저장
  5. train 데이터로만 문자 사전 만들기

출력
  data/      : train.tsv, val.tsv, test.tsv, vocab_ko.json, vocab_en.json
  results/data/ : 길이 히스토그램, 통계(stats.json)
"""
