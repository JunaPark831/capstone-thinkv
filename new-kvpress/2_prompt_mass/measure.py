"""방법 2 · 문제 본문 비중: 지금 토큰이 '문제 글'을 얼마나 다시 보는가.
값 = 프롬프트 토큰(위치 1..input_len-1)이 받은 어텐션 합 ÷ 첫 토큰을 뺀 전체. 레이어마다 따로 잰다.
sink = 첫 토큰이 혼자 받은 몫(나누기 전 값을 되살릴 때 쓴다).
"""
import torch

KIND = "attn"
CHANNELS = ["prompt", "sink"]


def measure(row, g, input_len):
    """row (T, n): 헤드 평균 어텐션, 한 줄 = 토큰 하나. 반환 (채널, T)."""
    sink = row[:, 0]
    total = (row.sum(-1) - sink).clamp_min(1e-9)
    return torch.stack([row[:, 1:input_len].sum(-1) / total, sink])
