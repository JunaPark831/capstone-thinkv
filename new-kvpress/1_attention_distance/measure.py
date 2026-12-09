"""방법 1 · 어텐션 거리: 지금 토큰이 '방금 쓴 글'을 얼마나 보는가.
값 = 최근 K토큰(자기 자신 포함)이 받은 어텐션 합 ÷ 첫 토큰을 뺀 전체. K = 16, 64, 256. 레이어마다 따로 잰다.
첫 토큰(문장 시작 표시)은 레이어에 따라 어텐션의 10~80%를 혼자 가져가므로 빼고 나눈다(안 빼면 그 변동이 값을 덮는다).
"""
import torch

KIND = "attn"
WINDOWS = [16, 64, 256]
CHANNELS = [f"recent{k}" for k in WINDOWS]


def measure(row, g, input_len):
    """row (T, n): 헤드 평균 어텐션, 한 줄 = 토큰 하나. g (T,): 각 줄의 토큰 위치. 반환 (채널, T)."""
    cs = row.cumsum(-1)
    upto = cs.gather(1, g[:, None])[:, 0]                              # 위치 0..g 의 합
    total = (upto - row[:, 0]).clamp_min(1e-9)                         # 위치 1..g (첫 토큰 제외)
    return torch.stack([(upto - cs.gather(1, (g - k).clamp_min(0)[:, None])[:, 0]) / total for k in WINDOWS])
