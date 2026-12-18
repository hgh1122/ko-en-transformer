"""
model.py - Encoder-Decoder Transformer
보고서: (3) 모델 설계

할 일
  1. Token embedding + Positional encoding
  2. Encoder: Multi-head self-attention + FFN (+ residual, layer norm)
  3. Decoder: Masked self-attention + Cross-attention + FFN
  4. 출력: Linear -> 영어 문자 사전 크기만큼 logits
"""
