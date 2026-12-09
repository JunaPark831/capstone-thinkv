"""여러 층 판정 (2026-12-05, COMBOS 참고): 층마다 따로 판정해서 과반 라벨, 없으면 R.
  thinkv_max_30_top5_7    : 7번(상위 5개) + 30번(최댓값) → 둘 다 T 일 때만 T
  thinkv_vote8            : usable_layers.py 의 쓸만한 층 9개(256칸 5 + 512칸 4)에서 512칸 최댓값 23번을 뺀 8개, 최다 득표, 동률 규칙은 combine
  thinkv_spread8u         : 골 위치 흩어짐이 작은 순으로, 혼자 써도 되는 층 8개 (주 층 256칸 상위 5개 7번)
  thinkv_strong_perlayer_each_decoding_buffer8 : 같은 8개 층 묶음에서 토큰마다 라벨을 매겨 유형별 버퍼에 모으고, 128개 차면 구간으로 닫는다 (BufferPress)
  thinkv_strong_perlayer8 : vote8 의 8개 층을 투표하지 않고 층마다 라벨을 따로 단다 (BandPress)
  …_buffer8_vote31        : 버퍼 방식에서 31번 층만 여덟 측정 층 투표. --t-floor 4 와 같이 쓴다
  …_buffer8_vote31_freq   : 위와 같고, 구간을 줄일 때 K-평균 대신 '자주 본 토큰'을 남긴다 (2026-12-06, real_buffer 머리말). --real4 에서만. --fade 0.8 --score rate|count
  …_vote31_freq_chunk4    : 같은 점수로, 들어온 순서 4토큰 조각을 조각 점수로 통째로 남긴다 (2026-12-06 오후, real_buffer 머리말의 '묶어서 고르기')
  …_vote31_freq_clus32    : 같은 점수로, 구간을 처음 줄일 때 K-평균 32무리로 한 번 묶고 무리마다 점수 높은 토큰부터 남긴다
새 캘리브레이션(상위 5개 평균의 1%, 7번 층, 문턱 0.339·0.443)으로 ThinKV 를 돌린다. thinkv/ 는 고치지 않고 run_e4.py 를 감싼다.
설정 4개: thinkv_24 (기존: 최댓값, 24번 층, 0.2955·0.4932), thinkv_new_7 (새것), periodic, random.
예산·보존 단계는 run_e4.py 옵션 그대로 (--budget 3000 --retain 91,64,45,32,23,16,11,8).
  python new-eviction-method/sparsity-ref/run_calib.py --settings thinkv_new_7,random,thinkv_24,periodic --budget 3000 --retain ... --ids ... --out ...
  python new-eviction-method/sparsity-ref/run_calib.py --check     (모델 없이: 희소도 함수가 측정 때와 같은지)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "thinkv/eval")]

import copy                                    # noqa: E402
import torch                                   # noqa: E402
from dataclasses import fields                 # noqa: E402
from transformers import AttentionInterface    # noqa: E402

import run_e4                                  # noqa: E402  (thinkv.press 를 import 하며 eager_sparsity 를 등록)
import thinkv.press as tp                      # noqa: E402

PHI_MAX = tp.phi_win256_mid
run_e4.SETTINGS["thinkv_24"] = run_e4.SETTINGS["thinkv"]
run_e4.SETTINGS["thinkv_new_7"] = dict(run_e4.SETTINGS["thinkv"], layer=7, theta=(0.339, 0.443))


def phi_top5(q, k, scaling):
    """tp.phi_win256_mid 와 같고, 기준만 최댓값 → 상위 5개 평균 (collect_phi_layers.py 의 top5 와 같은 정의)."""
    H, Hkv, n = q.shape[1], k.shape[1], k.shape[2]
    g = n - 1
    lo, hi = max(4, g - 255), g - 8
    if hi - lo + 1 < 16:                       # 측정 때처럼 창 안 칸이 16 미만이면 NaN (→ press 가 R 로 둔다)
        return torch.full((), float("nan"), device=q.device)
    s = (q[0, :, 0].view(Hkv, H // Hkv, -1) @ k[0, :, lo:hi + 1].transpose(-1, -2)) * scaling
    row = s.float().amax(1).softmax(-1).mean(0)
    return (row < 0.01 * row.topk(5).values.mean()).float().mean()


# 여러 층 판정 (2026-12-05). 주 층은 press 가 원래대로 재고, 나머지 층은 attn_combo 가 따로 쌓는다.
# 판정: 최다 득표 라벨. 동률이면 E=T 는 E, 나머지(R=T, R=E, R=E=T)는 R. 2개 층이면 여전히 '둘 다 T 일 때만 T'.
COMBOS = {
    # 이름: (주 층, 주 층 기준, 주 층 문턱, [(다른 층, 기준, 문턱, 창), ...]). 주 층 창은 256.
    "thinkv_max_30_top5_7": (7, "top5", (0.339, 0.443), [(30, "max", (0.2549, 0.4685), 256)]),
    # usable_layers.py 의 쓸만한 층 9개(3봉 7~9/9, R·E·T 모두 10% 이상)에서 T 를 가장 많이 줄이는 512칸 최댓값 23번(0.4247/0.6084)을 뺀 8개.
    # 9개 전부(vote9, s1K 28/32/40)는 2026-12-05 사용자 지시로 뺐다. s1K R/E/T 30/33/37, 동률(→R) 12%
    "thinkv_vote8": (18, "top5", (0.2983, 0.4323), [
        (13, "top5", (0.3563, 0.4874), 256), (30, "max", (0.2549, 0.4685), 256), (14, "top5", (0.3767, 0.4936), 256),
        (9, "max", (0.2981, 0.4577), 256), (3, "top5", (0.3394, 0.4790), 512), (19, "top5", (0.3631, 0.5506), 512),
        (24, "max", (0.4883, 0.6740), 512)]),
}
# 3봉 6/9 이상 층을 골 위치 흩어짐(문제마다 골 위치 차이)이 작은 순으로 세워, 혼자 써도 되는(R·E·T 모두 10% 이상) 상위 8개.
# 순위 그대로(혼자는 못 쓰는 256칸 최댓값 0번·512칸 최댓값 15번 포함)인 spread8 은 2026-12-05 사용자 지시로 뺐다.
COMBOS["thinkv_spread8u"] = (7, "top5", (0.3477, 0.4492), [
    (19, "top5", (0.3631, 0.5506), 512), (8, "top5", (0.2880, 0.4012), 256), (14, "top5", (0.3767, 0.4936), 256),
    (23, "top5", (0.3210, 0.4805), 512), (3, "top5", (0.3394, 0.4790), 512), (24, "top5", (0.3323, 0.4552), 512),
    (21, "max", (0.2430, 0.4330), 256)])
COMBOS["thinkv_strong_perlayer8"] = COMBOS["thinkv_vote8"]   # 같은 8개 층. 투표 대신 층마다 라벨 (BandPress)
PERLAYER = {"thinkv_strong_perlayer8"}
COMBOS["thinkv_strong_perlayer_each_decoding_buffer8"] = COMBOS["thinkv_vote8"]     # 같은 8개 층 묶음. 스텝마다 라벨 + 유형별 버퍼 (BufferPress)
BUFFER = {"thinkv_strong_perlayer_each_decoding_buffer8"}
# 31번 층만 다르게: 다음 스텝 3번 층 라벨 대신, 같은 토큰이 여덟 측정 층에서 받은 라벨을 투표(combine)한다 (2026-12-05 사용자 제안)
COMBOS["thinkv_strong_perlayer_each_decoding_buffer8_vote31"] = COMBOS["thinkv_vote8"]
BUFFER.add("thinkv_strong_perlayer_each_decoding_buffer8_vote31")
# 위와 같은 라벨·구간 규칙에서 남길 토큰만 다르게: K-평균 대신 그 층이 자주 본 토큰 (2026-12-06 사용자 결정. real_buffer.BufLayer.pick_freq)
COMBOS["thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq"] = COMBOS["thinkv_vote8"]
BUFFER.add("thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq")
# 같은 점수에서 구간 안의 누구를 남길지만 묶음 단위로 (2026-12-06 오후 사용자: "두가지 방법 모두 해보자". real_buffer.order_chunk · order_clus)
GROUPS = ("chunk4", "clus32")
for _g in GROUPS:
    COMBOS[f"thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq_{_g}"] = COMBOS["thinkv_vote8"]
    BUFFER.add(f"thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq_{_g}")
for _n, (_L, _ref, _th, _) in COMBOS.items():
    run_e4.SETTINGS[_n] = dict(run_e4.SETTINGS["thinkv"], layer=_L, theta=_th)
def phi_win(win, ref):
    """phi_win256_mid·phi_top5 와 같은 정의에서 창 길이만 win 으로 (위치 max(4, g-win+1) … g-8)."""
    def f(q, k, scaling):
        H, Hkv, g = q.shape[1], k.shape[1], k.shape[2] - 1
        lo, hi = max(4, g - (win - 1)), g - 8
        if hi - lo + 1 < 16:
            return torch.full((), float("nan"), device=q.device)
        s = (q[0, :, 0].view(Hkv, H // Hkv, -1) @ k[0, :, lo:hi + 1].transpose(-1, -2)) * scaling
        row = s.float().amax(1).softmax(-1).mean(0)
        return (row < 0.01 * (row.topk(5).values.mean() if ref == "top5" else row.amax())).float().mean()
    return f


FN = {("max", 256): PHI_MAX, ("top5", 256): phi_top5, ("max", 512): phi_win(512, "max"), ("top5", 512): phi_win(512, "top5")}
XPHI = {}                                      # 다른 층 -> 스텝마다 희소도 (COMBO 일 때만 쌓는다)
STATE = {"extras": []}


def attn_combo(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    if attention_mask is not None and attention_mask.shape[-1] != key.shape[2]:
        # BandPress: 층마다 캐시 길이가 다른데 마스크 폭은 0번 층 길이로 만들어진다. 디코드 한 칸은 가릴 것이 없으니 뺀다
        # (마스크가 전부 0 인지는 Mac 실제 생성으로 한 번 확인했다. 매 층 .any() 로 확인하면 GPU 를 기다리게 되어 뺐다)
        assert query.shape[2] == 1
        attention_mask = None
    out = tp.attn(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
    if query.shape[2] == 1:
        for L, ref, _, win in STATE["extras"]:
            if module.layer_idx == L:
                XPHI.setdefault(L, []).append(FN[ref, win](query, key, scaling))
    return out


AttentionInterface.register("eager_sparsity", attn_combo)   # 모델이 매 forward 마다 이름으로 찾는다. COMBO 가 아니면 tp.attn 과 같다


def combine(*labs):
    """최다 득표 라벨. 동률이면 T 는 지고, E=T 는 E, R=T·R=E·R=E=T 는 R (2026-12-05 사용자 결정)."""
    n = {x: labs.count(x) for x in "RET"}
    top = [x for x in "RET" if n[x] == max(n.values())]
    return top[0] if len(top) == 1 else "E" if top == ["E", "T"] else "R"


def classify(phi, th):
    return "R" if phi != phi else "E" if phi < th[0] else "R" if phi < th[1] else "T"


class ComboPress(tp.ThinKVPress):
    def reset(self):
        super().reset()
        XPHI.clear()

    def _label(self, m):
        main = super()._label(m)                   # 주 층 판정 (로그에 들어간 값을 아래서 덮어쓴다)
        if m == 1:
            return main
        i = (m - 2) * self.tau + self.tau - 1
        labs = [main] + [classify(XPHI[L][i].item(), th) for L, _, th, _ in STATE["extras"]]
        lab = combine(*labs)
        self.log["labels"][-1] = lab
        self.log.setdefault("labels_each", []).append("".join(labs))
        return lab


class BandPress(ComboPress):
    """층마다 라벨을 따로 단다 (2026-12-05 사용자 제안). 층 l 은 l 이하에서 가장 가까운 측정 층의 라벨을 쓰고, 가장 얕은 측정 층보다
    아래 층은 그 측정 층을 따른다. 측정 층부터 다음 측정 층 전까지(대)가 구간 상태·퇴출 계획·예산을 따로 가져서 층마다 캐시 길이가 다르다.
    로그: labels = 투표 라벨(참고용, 적용 안 함), labels_each = 실제로 쓴 층별 라벨, cache_len = 32개 층 평균."""
    def forward_hook(self, module, inp, kwargs, out):
        cache, l = kwargs["past_key_values"], module.layer_idx
        q_len = kwargs["hidden_states"].shape[1]
        if tp.is_prefilling(kwargs["cache_position"], q_len):
            if l == 0:
                self.reset()
                self.prompt_len = q_len
                order = [self.layer] + [L for L, *_ in STATE["extras"]]          # labels_each 의 글자 순서
                each = self.log["labels_each"] = []
                self.band = [max((L for L in order if L <= i), default=min(order)) for i in range(len(cache.layers))]
                self.subs = {}
                for L in sorted(order):                                          # 대마다 계획자: 구간·로그만 따로인 얕은 복사
                    s = self.subs[L] = copy.copy(self)
                    s.segments, s.log = [], {"labels": [], "phi_block": [], "cache_len": []}
                    s._label = lambda m, s=s, c=order.index(L): s.log["labels"].append("R" if m == 1 else each[m - 2][c]) or s.log["labels"][-1]
                self.log["bands"] = {L: (self.band.count(L), s.log) for L, s in self.subs.items()}
            return out
        self.step[l] += 1
        t = self.step[l]
        if l == 0 and (t - 1) % self.tau == 0:
            ComboPress._label(self, (t - 1) // self.tau + 1)                     # 이 구간의 층별 라벨을 labels_each 에
        s = self.subs[self.band[l]]
        if l == self.band.index(self.band[l]):                                   # 대의 첫 층에서 그 대의 계획을 세운다
            s.acts = s.plan_step(t, cache.layers[l].keys.shape[2])
        self.apply_step(cache.layers[l], s.acts)
        assert sum(x["len"] for x in s.segments) == cache.layers[l].keys.shape[2] - self.prompt_len
        if l == len(cache.layers) - 1:                                           # 32 로 나눈 값은 부동소수로 정확하다
            self.log["cache_len"].append(sum(n * g["cache_len"][-1] for n, g in self.log["bands"].values()) / len(cache.layers))
        return out


class BufferPress(ComboPress):
    last = "next3"                              # 31번 층(묶음 -1)의 라벨: "next3" 다음 스텝의 3번 층, "vote" 같은 토큰의 여덟 측정 층 투표
    tfloor = None                               # T 구간이 닫힐 때 줄여도 되는 최소 보존 수 (--t-floor). None 이면 보존 단계 끝까지
    """스텝마다 라벨 + 유형별 버퍼 (2026-12-05 사용자 제안). 층 l 은 l 이상에서 가장 가까운 측정 층의 라벨을 쓴다 (0~3번 ← 3번, 4~9번 ← 9번, …,
    25~30번 ← 30번). 마지막 측정 층보다 위 층(31번)은 다음 스텝의 첫 측정 층(3번) 라벨을 쓴다 (묶음 이름 -1). 묶음(대)마다 토큰 하나하나를 그 측정 층의
    희소도로 R/E/T 로 나눠 유형별 버퍼에 넣고, 버퍼에 tau(128)개가 차면 그 토큰들을 한 구간으로 닫는다 (구간 = 같은 유형의, 연속이 아닌 토큰들).
    T 구간이 닫히는 순간에만 그 대에서 먼저 닫힌 구간들을 한 단계씩 줄인다. 예산 규칙은 닫힌 구간에만, T→E→R, 먼저 닫힌 순.
    토큰의 라벨은 그 토큰이 들어온 스텝의 희소도라 한 스텝 뒤에 정해진다 (그동안은 어느 버퍼에도 없는 칸).
    로그: per_step, bands = {측정 층: (층 수, {labels: 스텝마다 라벨, types: 닫힌 구간의 유형 순서, cache_len})}, cache_len = 32개 층 평균."""
    def start(self, n_layers, prompt_len):      # 프롬프트가 들어올 때 한 번. 진짜 저장 엔진(real_buffer.BufEngine)도 이것과 plan_band 를 부른다
        self.reset()
        self.prompt_len = prompt_len
        self.spec = {self.layer: self.theta, **{L: th for L, _, th, _ in STATE["extras"]}}       # 측정 층 -> 문턱
        self.band = [min((L for L in self.spec if L >= i), default=-1) for i in range(n_layers)]   # -1: 다음 스텝의 첫 측정 층
        self.st = {L: {"segs": [], "open": {}, "closed": [], "labels": [], "types": [], "cache_len": []} for L in sorted(set(self.band))}
        self.log.update(per_step=True, bands={L: (self.band.count(L), s) for L, s in self.st.items()})

    def forward_hook(self, module, inp, kwargs, out):
        cache, l = kwargs["past_key_values"], module.layer_idx
        q_len = kwargs["hidden_states"].shape[1]
        if tp.is_prefilling(kwargs["cache_position"], q_len):
            if l == 0:
                self.start(len(cache.layers), q_len)
                self.seg = {}                              # 층 -> 캐시 칸마다 구간 번호 (프롬프트 -2, 라벨 전 -1). 고른 칸이 층마다 달라 층마다 둔다
            return out
        self.step[l] += 1
        t = self.step[l]
        layer, b = cache.layers[l], self.band[l]
        s = self.st[b]
        if l == 0 and t > 1:                               # 직전 스텝 토큰의 라벨 (그 스텝의 희소도). 여덟 값을 한 번에 꺼낸다
            v = torch.stack([(tp.PHI if L == self.layer else XPHI[L])[t - 2] for L in self.spec]).tolist()
            self.cur = {L: classify(x, self.spec[L]) for L, x in zip(self.spec, v)}
        seg = self.seg[l] if l in self.seg else torch.full((self.prompt_len,), -2, device=layer.keys.device)
        self.seg[l] = torch.cat([seg, seg.new_full((1,), -1)])                   # 이번 스텝 토큰: 아직 라벨 없음
        if l == self.band.index(b):                        # 대의 첫 층에서 그 대의 계획을 세운다
            if b < 0 and t > 1:                            # 31번 층: 직전 토큰의 라벨 (label31)
                f = min(self.spec)
                self.cur[b] = self.label31(self.cur, lambda: classify((tp.PHI if f == self.layer else XPHI[f])[t - 1].item(), self.spec[f]))
            s["acts"] = self.plan_band(s, self.cur[b] if t > 1 else None, layer.keys.shape[2])
        self.apply_band(l, layer, s["acts"])
        assert self.seg[l].shape[0] == layer.keys.shape[2] == s["cache_len"][-1]
        if l == len(cache.layers) - 1:
            self.log["cache_len"].append(sum(n * g["cache_len"][-1] for n, g in self.log["bands"].values()) / len(cache.layers))
        return out

    def pick(self, s, fl):
        """예산을 넘었을 때 한 칸 줄일 구간. closed 는 닫힌 순서라 같은 조건이면 먼저 닫힌 것.
        --t-floor 를 주면 (2026-12-05 사용자: "transition이 일어났으면 줄일수있는것의 최소는 4", "생각의 흐름이 바뀌었다고 기억이 아예
        삭제되는것은 아니잖아. 뇌 용량이 다 차면 까먹은거는 그럴수있는거고"): ① 바닥(tfloor) 아래 단계를 얕은 것부터 — 4→2 를 모두 한 뒤에야
        2→1 (T → R → E) ② 그래도 넘으면 바닥 위 구간을 한 칸 (원래 예산 규칙, T → E → R) ③ 마지막으로 통째로 빼기 (→0, T → R → E).
        --t-floor 가 없으면 ② 만 있어 원래 규칙과 같다."""
        segs, R, n = s["segs"], self.retain, len(self.retain)
        lv = lambda i: segs[i]["level"]
        first = lambda c, order: next((i for y in order for i in c if segs[i]["type"] == y), None)
        c = [i for i in s["closed"] if fl <= lv(i) < n and R[lv(i)] > 0]
        if c:
            low = min(lv(i) for i in c)
            return first([i for i in c if lv(i) == low], "TRE")
        c = [i for i in s["closed"] if lv(i) < fl]
        if c:
            return first(c, "TER")
        return first([i for i in s["closed"] if lv(i) < n and segs[i]["len"]], "TRE")

    def label31(self, cur, now):   # cur: 측정 층 -> 직전 토큰의 라벨. now(): 이번 스텝에 첫 측정 층(3번)에서 방금 잰 값의 라벨. 진짜 저장 엔진도 이것을 부른다
        return combine(*(cur[L] for L in self.spec)) if self.last == "vote" else now()

    def plan_band(self, s, x, cache_len):   # x: 직전 스텝 토큰의 라벨 (첫 스텝은 None). cache_len: 이번 토큰까지 붙은, 퇴출 전 길이
        segs, acts, before = s["segs"], [], {}

        n = len(self.retain)
        fl = n if self.tfloor is None else self.retain.index(self.tfloor) + 1    # T 규칙은 이 단계(보존 수 tfloor)에서 멈춘다

        def bump(i):                             # 보존 단계 한 칸 아래로. 줄어든 토큰 수
            before.setdefault(i, segs[i]["len"])
            g = segs[i]
            g["level"] += 1
            new = min(g["len"], self.retain[g["level"] - 1])
            d, g["len"] = g["len"] - new, new
            return d
        if x:
            s["labels"].append(x)
            if x not in s["open"]:
                s["open"][x] = len(segs)
                segs.append({"type": x, "level": 0, "len": 0})
            i = s["open"][x]
            segs[i]["len"] += 1
            acts.append(("assign", i))
            if self.quant and segs[i]["len"] % self.group == 0:
                acts.append(("quant", self._kind(x), i, self.group))
            if segs[i]["len"] == self.tau:                                       # 버퍼가 찼다 → 구간으로 닫는다
                del s["open"][x]
                if x == "T" and self.budget is not None:                         # T 구간이 닫힐 때만: 먼저 닫힌 구간을 한 단계씩
                    for j in s["closed"]:
                        if segs[j]["level"] < fl:
                            bump(j)
                s["closed"].append(i)
                s["types"].append(x)
        total = cache_len - sum(n - segs[i]["len"] for i, n in before.items())
        if self.budget is not None:
            while total > self.budget:
                i = self.pick(s, fl)
                if i is None:
                    break
                total -= bump(i)
        acts += [("evict", i, segs[i]["len"]) for i, n in before.items() if segs[i]["len"] < n]
        s["cache_len"].append(total)
        return acts

    def apply_band(self, l, layer, acts):
        K, V, seg, keep = layer.keys, layer.values, self.seg[l], None
        for a in acts:
            if a[0] == "assign":
                seg[-2] = a[1]                                                   # 직전 스텝 토큰은 끝에서 둘째 칸 (라벨 전 칸은 퇴출되지 않는다)
            elif a[0] == "quant":
                idx = (seg == a[2]).nonzero().squeeze(1)[-a[3]:]                 # 이 버퍼에서 방금 찬 마지막 16칸
                K[..., idx, :] = tp.FQ[a[1]](K[..., idx, :], -2)
                V[..., idx, :] = tp.FQ[a[1]](V[..., idx, :], -1)
            else:
                idx = (seg == a[1]).nonzero().squeeze(1)
                keep = torch.ones_like(seg, dtype=torch.bool) if keep is None else keep
                keep[idx] = False
                if a[2]:                                                         # 보존 단계가 0 이면 구간을 통째로 뺀다
                    keep[idx[tp.select_representative_tokens(K[0, :, idx], a[2])]] = True
        if keep is not None:
            layer.keys, layer.values, self.seg[l] = K[:, :, keep], V[:, :, keep], seg[keep]


_make = run_e4.make_press


def make_press(name, *a, **kw):                # 설정마다 희소도 함수를 바꿔 끼운다 (attn 이 실행 때 모듈 전역에서 찾는다)
    c = COMBOS.get(name)
    tp.phi_win256_mid = phi_top5 if name == "thinkv_new_7" or (c and c[1] == "top5") else PHI_MAX
    STATE["extras"] = c[3] if c else []
    real4 = a[3] if len(a) > 3 else kw.get("real4", 0)          # run_e4: make_press(name, seed, budget, retain, real4). real4 = 최대 생성 길이
    if c and real4:
        assert name in BUFFER, "여러 층 판정 가운데 진짜 2·4비트 저장(--real4)은 버퍼 설정만 된다"
        a, kw = a[:3], {k: v for k, v in kw.items() if k != "real4"}
    p = _make(name, *a, **kw)
    if c:
        p = (BandPress if name in PERLAYER else BufferPress if name in BUFFER else ComboPress)(**{f.name: getattr(p, f.name) for f in fields(p)})
        if "_vote31" in name:
            p.last = "vote"
        if isinstance(p, BufferPress) and STATE.get("tfloor") is not None:
            assert STATE["tfloor"] in p.retain, "--t-floor 는 --retain 안의 값이어야 한다"
            p.tfloor = STATE["tfloor"]
        group = next((g for g in GROUPS if name.endswith("_freq_" + g)), None)
        freq = dict(norm=STATE.get("score", "rate"), fade=STATE.get("fade", 0.8), group=group) if name.endswith("_freq") or group else None
        assert not freq or real4, "자주 본 토큰 남기기(_freq)는 진짜 저장(--real4)에서만 된다: 어텐션 커널이 '봤는지'를 같이 낸다"
        assert not freq or (freq["norm"] in ("rate", "count") and 0 < freq["fade"] <= 1), freq
        if real4:                              # 같은 계획(BufferPress)을 진짜 저장 엔진이 부른다
            from real_buffer import RealBuffer
            p = RealBuffer(real4, p, {c[0]: (c[1], 256), **{L: (ref, win) for L, ref, _, win in c[3]}}, classify, freq=freq)
    if torch.cuda.is_available():              # 이 생성 동안 GPU 에 더 잡힌 최대 메모리 (log_summary 가 읽는다)
        torch.cuda.reset_peak_memory_stats()
        STATE["mem0"] = torch.cuda.memory_allocated()
    return p


run_e4.make_press = make_press
_summary = run_e4.log_summary


def select_name(freq):                         # 결과 줄의 select: kmeans, freq, freq_chunk4, freq_clus32
    return "kmeans" if not freq else "freq" + ("_" + freq["group"] if freq.get("group") else "")


def log_summary(press):                        # 여러 층 판정이면 층마다 낸 라벨도 결과에 남긴다 (구간마다 '주 층 + 나머지 층 순서' 문자열)
    d = _summary(press)
    if torch.cuda.is_available():
        d["cuda_peak_mib"] = (torch.cuda.max_memory_allocated() - STATE["mem0"]) / 2 ** 20
    lg = getattr(press, "last_log", None)
    bp = getattr(press, "p", press)            # 진짜 저장(RealBuffer)이면 계획은 .p (BufferPress)
    if isinstance(bp, BufferPress):
        d.update(t_floor=bp.tfloor, label31=bp.last, select=select_name(getattr(press, "freq", None)))
    if lg and "labels_each" in lg:
        d["labels_each"] = lg["labels_each"]
    if lg and "bands" in lg:                   # 층마다 라벨: 비트·끝 캐시를 층 수로 가중해 다시 내고 대별 값도 남긴다
        cl, bit, nL = lg["cache_len"], run_e4.BITS[press.quant], sum(n for n, _ in lg["bands"].values())
        toks = [min(press.tau, len(cl) - i * press.tau) for i in range(len(lg["labels"]))]
        if lg.get("per_step"):                 # BufferPress: 라벨이 토큰마다 (마지막 토큰은 라벨 전)
            toks = [1] * (len(cl) - 1)
            d.update(labels_step={L: "".join(g["labels"]) for L, (_, g) in lg["bands"].items()},
                     closed_types={L: "".join(g["types"]) for L, (_, g) in lg["bands"].items()})
        d["avg_bits"] = sum(n * bit[x] * k for n, g in lg["bands"].values() for x, k in zip(g["labels"], toks)) / max(nL * sum(toks), 1)
        d.update(cache_len=round(cl[-1]), cache_len_avg=cl[-1], band_layers={L: n for L, (n, _) in lg["bands"].items()},
                 cache_len_bands={L: g["cache_len"][-1] for L, (_, g) in lg["bands"].items()},
                 mean_cache_bands={L: sum(g["cache_len"]) / len(g["cache_len"]) for L, (_, g) in lg["bands"].items()})
    return d


run_e4.log_summary = log_summary


def check():
    """측정 코드(collect_rows.window_rows + collect_phi_layers.phis)와 같은 값을 내는지, 무작위 q·k 로."""
    sys.path.insert(0, str(Path(__file__).parent))
    from collect_phi_layers import phis
    from collect_rows import window_rows
    torch.manual_seed(0)
    for n in (40, 300, 1000):
        q, k = torch.randn(1, 32, 1, 128), torch.randn(1, 8, n, 128)
        m1, t5 = phis(window_rows(q, k, 128 ** -0.5))
        a, b = PHI_MAX(q, k, 128 ** -0.5), phi_top5(q, k, 128 ** -0.5)
        assert torch.allclose(a, m1[0]) and torch.allclose(b, t5[0]), (n, a, m1, b, t5)
        assert b >= a
    print("check ok: 최댓값·상위 5개 평균 희소도가 측정 코드와 같다")
    assert [combine(*xy) for xy in ("TT", "TR", "RT", "TE", "EE", "RR", "ER", "RE")] == list("TRREERRR")
    assert [combine(*xyz) for xyz in ("TTE", "TER", "EER", "RTR", "TTT")] == list("TRERT")
    assert [combine(*x) for x in ("TTTEEERRE", "TTTTEEERR", "TTEERRRET")] == list("ETR")     # 9표: 최다, 동률은 R
    q, k = torch.randn(1, 32, 1, 128), torch.randn(1, 8, 900, 128)
    assert phi_win(256, "max")(q, k, 0.1) == PHI_MAX(q, k, 0.1) and phi_win(256, "top5")(q, k, 0.1) == phi_top5(q, k, 0.1)
    s = (q[0, :, 0].view(8, 4, -1) @ k[0, :, 899 - 511:899 - 8 + 1].transpose(-1, -2)) * 0.1
    row = s.amax(1).softmax(-1).mean(0)
    assert phi_win(512, "max")(q, k, 0.1) == (row < 0.01 * row.amax()).float().mean()
    assert phi_win(512, "top5")(q, k, 0.1) == (row < 0.01 * row.topk(5).values.mean()).float().mean()
    R8 = (91, 64, 45, 32, 23, 16, 11, 8)
    p = make_press("thinkv_max_30_top5_7", 0, budget=3000, retain=R8)
    assert type(p) is ComboPress and p.layer == 7 and p.theta == (0.339, 0.443) and p.budget == 3000 and p.retain[0] == 91
    assert tp.phi_win256_mid is phi_top5 and [L for L, *_ in STATE["extras"]] == [30]
    XPHI[30] = [torch.tensor(0.5)] * 128 + [torch.tensor(0.1)] * 128          # 30번 층: 구간 2 T, 구간 3 E
    tp.PHI[:] = [torch.tensor(0.5)] * 128 + [torch.tensor(0.40)] * 128       # 7번 층: 구간 2 T, 구간 3 R
    assert [p._label(m) for m in (1, 2, 3)] == ["R", "T", "R"] and p.log["labels_each"] == ["TT", "RE"]
    assert "thinkv_max30_top5_13_18" not in COMBOS and "thinkv_max30_top5_13_18" not in run_e4.SETTINGS
    assert "thinkv_vote9" not in COMBOS and "thinkv_vote9" not in run_e4.SETTINGS
    p = make_press("thinkv_vote8", 0, budget=3000, retain=R8)
    assert not XPHI and type(p) is ComboPress and p.layer == 18 and 23 not in [L for L, *_ in STATE["extras"]] and len(STATE["extras"]) == 7
    tp.PHI[:] = [torch.tensor(0.5)] * 256                                       # 18번: T
    for L, ref, th, win in STATE["extras"]:                                    # 나머지: 4개 층 T, 3개 층 E → T 5표
        XPHI[L] = [torch.tensor(0.9 if L in (13, 30, 14, 9) else 0.0)] * 256
    assert [p._label(m) for m in (1, 2)] == ["R", "T"] and p.log["labels_each"] == ["TTTTTEEE"]
    p.last_log, p.log["cache_len"] = p.log, [0] * 256
    assert log_summary(p)["labels_each"] == ["TTTTTEEE"]
    assert "thinkv_spread8" not in COMBOS
    p = make_press("thinkv_spread8u", 0, budget=3000, retain=R8)
    assert p.layer == 7 and len(STATE["extras"]) == 7 and not {0, 15} & {L for L, *_ in STATE["extras"]}
    assert "thinkv_max_30" not in run_e4.SETTINGS
    assert make_press("thinkv_24", 0).__class__ is tp.ThinKVPress and tp.phi_win256_mid is PHI_MAX and not STATE["extras"]
    print("check ok: 합친 판정")
    check_perlayer()
    check_buffer()
    check_kernel()


from types import SimpleNamespace as NS    # noqa: E402


def _fake_run(p, phi, nL, steps=400, prompt=5):      # phi: {층: 스텝마다 희소도}. 주 층은 tp.PHI, 나머지는 XPHI 로 넣는다
    cache = NS(layers=[NS(keys=torch.randn(1, 2, prompt, 16), values=torch.randn(1, 2, prompt, 16)) for _ in range(nL)])
    kw = dict(past_key_values=cache, hidden_states=torch.zeros(1, prompt, 16), cache_position=torch.arange(prompt))
    for l in range(nL):
        p.forward_hook(NS(layer_idx=l), None, kw, None)
    tp.PHI[:] = phi[p.layer]
    XPHI.update({L: v for L, v in phi.items() if L != p.layer})
    kw = dict(kw, hidden_states=torch.zeros(1, 1, 16))
    for t in range(steps):
        kw["cache_position"] = torch.tensor([prompt + t])
        for l, c in enumerate(cache.layers):
            c.keys, c.values = torch.cat([c.keys, torch.randn(1, 2, 1, 16)], 2), torch.cat([c.values, torch.randn(1, 2, 1, 16)], 2)
            p.forward_hook(NS(layer_idx=l), None, kw, None)
    return cache


def check_perlayer():
    """층마다 라벨(BandPress): 가짜 캐시로 돌려, 대마다 캐시 길이가 '그 층 하나로만 판정한 ThinKV' 와 스텝마다 같은지."""
    torch.manual_seed(0)
    small = dict(tau=16, budget=150, retain=(8, 4, 2))     # 400스텝 = 25구간. T 규칙과 예산 규칙이 둘 다 걸리는 크기
    p = make_press("thinkv_strong_perlayer8", 0)
    assert type(p) is BandPress and p.layer == 18 and make_press("thinkv_vote8", 0).__class__ is ComboPress
    p = make_press("thinkv_strong_perlayer8", 0)                                  # STATE 를 이 설정으로 되돌린다
    for k, v in small.items():
        setattr(p, k, v)
    th = {p.layer: p.theta, **{L: t for L, _, t, _ in STATE["extras"]}}
    phi = {L: list(torch.rand(400)) for L in th}
    extras = STATE["extras"]
    cache = _fake_run(p, phi, 32)
    lg = p.log
    assert p.band == [3] * 9 + [9] * 4 + [13] + [14] * 4 + [18] + [19] * 5 + [24] * 6 + [30] * 2
    assert all(c.keys.shape[2] == lg["bands"][p.band[l]][1]["cache_len"][-1] for l, c in enumerate(cache.layers))
    ends = {L: g["cache_len"][-1] for L, (_, g) in lg["bands"].items()}
    assert len(set(ends.values())) > 1 and max(max(g["cache_len"]) for _, g in lg["bands"].values()) == 150, ends   # 대마다 길이가 다르고 예산에도 닿았다
    assert lg["cache_len"][-1] == sum(c.keys.shape[2] for c in cache.layers) / 32
    order = [p.layer] + [L for L, *_ in extras]
    for L, (n, g) in lg["bands"].items():                                       # 대의 라벨 = 그 층의 labels_each 열
        assert g["labels"] == ["R"] + [e[order.index(L)] for e in lg["labels_each"]]
        STATE["extras"] = []
        q = tp.ThinKVPress(layer=L, theta=th[L], **small)                       # 그 층 하나로만 판정하는 ThinKV
        _fake_run(q, {L: phi[L]}, 1)
        assert q.log["labels"] == g["labels"] and q.log["cache_len"] == g["cache_len"], L
    p.last_log = lg
    d = log_summary(p)
    assert d["cache_len"] == round(lg["cache_len"][-1]) and d["band_layers"] == {3: 9, 9: 4, 13: 1, 14: 4, 18: 1, 19: 5, 24: 6, 30: 2}
    assert 2 <= d["avg_bits"] <= 4 and len(d["mean_cache_bands"]) == 8
    print("check ok: 층마다 라벨 (대마다 캐시 길이가 그 층 하나로 판정한 ThinKV 와 같다). 끝 길이", ends)


def check_buffer():
    """스텝마다 라벨 + 유형별 버퍼(BufferPress): 가짜 캐시로 돌려, 층마다 칸 → 구간 표가 구간 길이와 맞는지,
    대마다 캐시 길이가 개수만 따로 센 값과 스텝마다 같은지."""
    def count(labs, steps, prompt, tau, budget, retain, tfloor=None):   # 구현과 따로 쓴 계산: 닫힌 구간을 [유형, 단계] 로만 둔다
        size = lambda lv: tau if lv == 0 else min(tau, retain[lv - 1])
        top = len(retain) if tfloor is None else retain.index(tfloor) + 1      # T 규칙이 멈추는 단계
        closed, opened, out = [], {}, []
        for t in range(1, steps + 1):
            if t > 1:
                x = labs[t - 2]
                opened[x] = opened.get(x, 0) + 1
                if opened[x] == tau:
                    opened[x] = 0
                    if x == "T":
                        for c in closed:
                            c[1] += c[1] < top
                    closed.append([x, 0])
            total = lambda: prompt + 1 + sum(opened.values()) + sum(size(lv) for _, lv in closed)
            while total() > budget:
                under = [c for c in closed if top <= c[1] < len(retain) and retain[c[1]] > 0]     # 바닥 아래, 얕은 단계부터 (T → R → E)
                over = [c for c in closed if c[1] < top]                                            # 바닥 위 (T → E → R)
                last = [c for c in closed if c[1] < len(retain) and size(c[1])]                     # 통째로 (T → R → E)
                if under:
                    under = [c for c in under if c[1] == min(x[1] for x in under)]
                c = next((c for grp, order in ((under, "TRE"), (over, "TER"), (last, "TRE")) if grp
                          for y in order for c in grp if c[0] == y), None)
                if c is None:
                    break
                c[1] += 1
            out.append(total())
        return out

    torch.manual_seed(1)
    p = make_press("thinkv_strong_perlayer_each_decoding_buffer8", 0)
    assert type(p) is BufferPress and p.layer == 18 and len(STATE["extras"]) == 7
    th = {p.layer: p.theta, **{L: t for L, _, t, _ in STATE["extras"]}}
    steps, prompt = 2000, 5
    # 보존 단계가 0 까지 내려가는 경우 (2026-12-05 사용자 제안 "8 6 4 2 1 0"): 오래된 구간이 통째로 빠져 길게 생성해도 예산을 넘지 않는다
    zero = dict(tau=32, budget=180, retain=(16, 8, 6, 4, 2, 1, 0))
    for k, v in zero.items():
        setattr(p, k, v)
    phi = {L: list(torch.rand(steps)) for L in th}
    cache = _fake_run(p, phi, 32, steps, prompt)
    for L, (n, g) in p.log["bands"].items():
        assert g["cache_len"] == count(g["labels"], steps, prompt, **zero), L
        assert max(g["cache_len"]) <= zero["budget"] and sum(x["len"] == 0 for x in g["segs"]) > 20, L     # 예산이 진짜 상한이고, 통째로 빠진 구간이 많다
    for l, c in enumerate(cache.layers):
        assert p.seg[l].shape[0] == c.keys.shape[2] == p.log["bands"][p.band[l]][1]["cache_len"][-1]
        assert all((p.seg[l] == i).sum() == x["len"] for i, x in enumerate(p.log["bands"][p.band[l]][1]["segs"]))
    floors = {}
    for tf, budget in ((4, 180), (4, 150), (8, 180)):      # T 규칙은 tf 에서 멈추고, 그 아래(2, 1, 0)는 예산을 넘을 때만
        cfg = dict(zero, retain=(16, 8, 4, 2, 1, 0) if tf == 4 else (16, 8, 0), budget=budget)
        for k, v in cfg.items():
            setattr(p, k, v)
        p.tfloor = tf
        cache = _fake_run(p, phi, 32, steps, prompt)
        for L, (n, g) in p.log["bands"].items():
            assert g["cache_len"] == count(g["labels"], steps, prompt, **cfg, tfloor=tf), (tf, budget, L)
            assert max(g["cache_len"]) <= budget, (tf, budget, L)
        for l, c in enumerate(cache.layers):
            assert all((p.seg[l] == i).sum() == x["len"] for i, x in enumerate(p.log["bands"][p.band[l]][1]["segs"]))
        g = p.log["bands"][18][1]
        lens = [x["len"] for x in g["segs"] if x["len"] <= tf and x["type"] in "RET" and x["level"] > 0]
        floors[(tf, budget)] = {k: lens.count(k) for k in sorted(set(lens), reverse=True)}
        p.tfloor = None
    print("check ok: 보존 단계가 0 까지 (예산 180 을 한 번도 넘지 않는다). --t-floor: T 규칙은 바닥에서 멈추고 그 아래는 예산을 넘을 때만,"
          " 예산을 한 번도 넘지 않는다 (18번 층 묶음 끝에서 바닥 이하 구간의 보존 수: 개수)", floors)

    small = dict(tau=32, budget=180, retain=(16, 8, 4))    # 예산 없이는 220 ~ 260칸까지 차는 크기라 모든 대에서 예산 규칙이 걸린다
    for k, v in small.items():
        setattr(p, k, v)
    steps, prompt = 700, 5
    phi = {L: list(torch.rand(steps)) for L in th}
    cache = _fake_run(p, phi, 32, steps, prompt)
    lg = p.log
    assert p.band == [3] * 4 + [9] * 6 + [13] * 4 + [14] + [18] * 4 + [19] + [24] * 5 + [30] * 6 + [-1]   # 측정 층까지가 한 묶음, 31번은 다음 스텝의 3번
    for L, (n, g) in lg["bands"].items():
        want = [classify(v.item(), th[L]) for v in phi[L][:steps - 1]] if L >= 0 else [classify(v.item(), th[3]) for v in phi[3][1:steps]]
        assert g["labels"] == want, L           # 토큰의 라벨 = 그 토큰 스텝에 측정 층에서 잰 희소도. 31번 층(-1)은 다음 스텝의 3번 층
        assert g["cache_len"] == count(g["labels"], steps, prompt, **small), L
        assert max(g["cache_len"]) <= small["budget"], L
    for l, c in enumerate(cache.layers):                           # 층마다: 칸 → 구간 표가 구간 길이와 맞다
        seg, g = p.seg[l], lg["bands"][p.band[l]][1]
        assert seg.shape[0] == c.keys.shape[2] == g["cache_len"][-1]
        assert (seg == -2).sum() == prompt and (seg == -1).sum() == 1 and seg[-1] == -1
        assert all((seg == i).sum() == x["len"] for i, x in enumerate(g["segs"]))
    assert len({g["cache_len"][-1] for _, g in lg["bands"].values()}) > 1
    assert all("T" in g["types"] and max(g["cache_len"]) == small["budget"] for _, g in lg["bands"].values())   # 모든 대에서 T 구간이 닫혔고 예산에도 닿았다
    p.last_log = lg
    d = log_summary(p)
    assert set(d["labels_step"]) == set(th) | {-1} and len(d["labels_step"][18]) == steps - 1 and 2 <= d["avg_bits"] <= 4
    assert d["band_layers"] == {-1: 1, 3: 4, 9: 6, 13: 4, 14: 1, 18: 4, 19: 1, 24: 5, 30: 6}
    assert d["cache_len"] == round(lg["cache_len"][-1]) and lg["cache_len"][-1] == sum(c.keys.shape[2] for c in cache.layers) / 32
    v = make_press("thinkv_strong_perlayer_each_decoding_buffer8_vote31", 0)          # 31번 층만 투표: 같은 토큰의 여덟 라벨을 combine
    assert type(v) is BufferPress and v.last == "vote" and p.last == "next3"
    for k, x in small.items():
        setattr(v, k, x)
    _fake_run(v, phi, 32, steps, prompt)
    for L, (n, g) in v.log["bands"].items():
        want = ([combine(*(classify(phi[M][i].item(), th[M]) for M in th)) for i in range(steps - 1)] if L < 0
                else lg["bands"][L][1]["labels"])
        assert g["labels"] == want and g["cache_len"] == count(g["labels"], steps, prompt, **small), L
    same = sum(a == b for a, b in zip(v.log["bands"][-1][1]["labels"], lg["bands"][-1][1]["labels"])) / (steps - 1)
    print(f"check ok: 31번 층 투표 설정 (_vote31). 다른 묶음은 그대로, 31번 층 라벨이 다음 스텝 3번 층과 같은 비율 {same:.0%}")
    print("check ok: 스텝마다 라벨 + 유형별 버퍼. 대별 끝 길이", {L: g["cache_len"][-1] for L, (_, g) in lg["bands"].items()},
          "닫힌 구간", {L: "".join(g["types"]) for L, (_, g) in lg["bands"].items()}[18])


def check_kernel():
    """진짜 저장 층(real_buffer.BufLayer)에 유형이 섞인 토큰을 넣고 일부를 퇴출한 뒤, 커널의 어텐션이 '전부 풀어서 PyTorch 로 계산한 값'과 같은지. 모델 없음.
    GPU 가 있으면 Triton 커널을, 없으면 CPU 용 C++ 융합 커널을 본다 (C++ 커널은 ARM 전용이라 서버에서는 만들 수 없다)."""
    from ondevice.ventuno_cache import eager
    from real_buffer import G, BufLayer, fused_rows
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        from gpu4bit.triton_attn import attend as kernel
    else:
        kernel = fused_rows
    torch.manual_seed(0)
    hkv, d, f = 8, 128, dict(dtype=torch.bfloat16, device=dev)
    L = BufLayer(hkv, d, torch.bfloat16, 4096, dev)
    L.pk, L.pv = torch.randn(hkv, 100, d, **f), torch.randn(hkv, 100, d, **f)
    t = 0
    for seg in range(24):                                  # 유형 셋을 돌려 가며 16개씩 (구간 번호가 풀 안에서 번갈아 온다)
        x = "RET"[seg % 3]
        for _ in range(G):
            t += 1
            L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
            L.rt[-1] = x
        L.quant("ternary" if x == "T" else "nvfp4", seg % 6, x)      # 구간 6개가 4조각씩
    for seg, new in [(0, 8), (2, 4), (3, 0), (0, 3), (5, 1)]:       # 줄인 구간을 또 줄이는 것, 통째로 빼는 것 포함
        L.evict(seg, new)
    for x in "RTE" * 5 + "R":
        t += 1
        L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
        L.rt[-1] = x
    assert len(L) == 100 + 24 * G - (64 - 3) - (64 - 4) - 64 - (64 - 1) + 16 and [len([y for p in L.segs[i][1] for y in p.slots]) for i in range(6)] == [3, 64, 4, 0, 64, 1]
    worst = 0.0
    for _ in range(5):
        q = torch.randn(32, d, **f)
        K, V = L.tail(L.nq + L.nb, torch.float32)
        ref = eager(q.float(), torch.cat([L.pk.float(), K], 1), torch.cat([L.pv.float(), V], 1), d ** -0.5)
        worst = max(worst, ((kernel(L, q, d ** -0.5).float() - ref).abs().max() / ref.abs().max()).item())
    assert worst < 1e-4, worst
    tm = torch.cat([torch.tensor(L.rtm)] + [L.born[k][:p.k.shape[0]].cpu()[torch.from_numpy(p.bt.live_mask.reshape(-1)[:p.k.shape[0]]).bool()] for k, p in L.pools.items()])
    assert tm.numel() == len(L) - 100 and tm.unique().numel() == tm.numel()     # 살아 있는 토큰마다 들어온 스텝이 하나씩
    print(f"check ok: 진짜 저장 층 + {'Triton 커널 (GPU)' if dev == 'cuda' else 'C++ 융합 커널 (CPU)'}. 살아 있는 토큰 {len(L)}개, 풀어서 계산한 값과 최대 상대 오차 {worst:.1e}")


def bench_gpu(n=1536, reps=200):
    """모델 없이, 진짜 저장 층 하나로 '토큰 하나가 층 하나에서 하는 일'의 시간을 잰다 (GPU 메모리 1GB 미만).
    돌고 있는 실험 옆에서 돌리면 GPU 를 나눠 쓸 때의 값, 그 실험들을 잠깐 멈추고 돌리면 혼자 쓸 때의 값이 나온다."""
    from time import perf_counter
    from real_buffer import G, BufLayer, fused_rows, phi
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        from gpu4bit.triton_attn import attend as kernel
        wait = torch.cuda.synchronize
    else:
        kernel, wait = fused_rows, (lambda: None)

    def ms(fn, k, each=False):                             # fn 을 k 번 한 평균 (ms). each: 한 번 할 때마다 GPU 가 끝내기를 기다린다
        wait()
        t0 = perf_counter()
        for _ in range(k):
            fn()
            if each:
                wait()
        wait()
        return (perf_counter() - t0) / k * 1e3

    torch.manual_seed(0)
    hkv, d, f = 8, 128, dict(dtype=torch.bfloat16, device=dev)
    L = BufLayer(hkv, d, torch.bfloat16, 8192, dev)
    L.pk, L.pv = torch.randn(hkv, 100, d, **f), torch.randn(hkv, 100, d, **f)
    t = 0
    for g in range(n // G):                                # 16개씩, 유형을 돌려 가며. 구간 하나 = 같은 유형 128개 (16개짜리 8조각)
        x = "RET"[g % 3]
        for _ in range(G):
            t += 1
            L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
            L.rt[-1] = x
        L.quant("ternary" if x == "T" else "nvfp4", (g // 24) * 3 + g % 3, x)
    evict = [ms(lambda: L.evict(seg, new), 1) for seg, new in [(0, 91), (1, 64), (2, 45), (3, 32), (4, 16), (5, 8)]]
    for x in "RTE" * 6:                                    # 대기 줄 18줄
        t += 1
        L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
        L.rt[-1] = x
    q, sc, small = torch.randn(32, d, **f), d ** -0.5, torch.zeros(8, device=dev)
    kernel(L, q, sc), phi(q, L, sc, "top5", 512)           # 첫 호출(커널 컴파일 등)은 빼고 잰다
    r = dict(tiny=ms(lambda: small.add_(1), reps, True), down=ms(lambda: small.tolist(), reps),
             up=ms(lambda: [torch.from_numpy(p.bt.live_mask.reshape(-1)[:p.k.shape[0]]).to(dev) for p in L.pools.values()], reps),
             att=ms(lambda: kernel(L, q, sc), reps), att_w=ms(lambda: kernel(L, q, sc), reps, True),
             phi256=ms(lambda: phi(q, L, sc, "top5", 256), 40, True), phi512=ms(lambda: phi(q, L, sc, "top5", 512), 40, True),
             evict=sum(evict) / len(evict))
    name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print(f"bench ({name}, 살아 있는 토큰 {len(L)}개) 한 번에 걸리는 시간 ms: 작은 연산+기다리기 {r['tiny']:.3f} | 값 하나 내려받기 {r['down']:.3f} | 살아 있는 칸 표 올리기(풀 2개) {r['up']:.3f}"
          f" | 어텐션 {r['att']:.2f} (기다리며 {r['att_w']:.2f}) | 희소도 재기 256칸 {r['phi256']:.2f}, 512칸 {r['phi512']:.2f} | 퇴출(K-평균) {r['evict']:.1f}")
    print(f"bench 토큰 하나(32개 층)로 환산 ms: 어텐션 {32 * r['att_w']:.0f} | 희소도 재기 {5 * r['phi256'] + 3 * r['phi512']:.0f} | 시간 재느라 기다린 160번 {160 * r['tiny']:.0f}")
    return r


def check_real(n=800, device=None, new=False):
    """가짜 양자화 BufferPress 와 진짜 2·4비트 저장(real_buffer)이 같은 생성 글·라벨·묶음별 캐시 길이를 내는지 본다. 모델을 올린다.
    Mac 에서는 --device cpu 로 돌린다. GPU 가 아니면 진짜 저장 쪽 어텐션도 풀어서 PyTorch 로 계산하므로 비트까지 같아야 한다. GPU(Triton)에서는 더하는 순서가 달라 글이 갈릴 수 있어
    같은 토큰이 이어진 길이만 알린다. 퇴출이 자주 일어나게 버퍼 16개, 보존 8 → 4 로 줄여서 돌린다. 예산은 프롬프트 + 64 + n/2 로 둔다:
    닫힌 구간이 16 → 8 → 4 로 나뉘어 줄어들 만큼은 남기되(한 번 줄인 구간을 또 줄이는 경로) 예산 규칙도 걸리는 크기다."""
    from dataclasses import replace
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from real_buffer import RealBuffer
    name = "thinkv_strong_perlayer_each_decoding_buffer8" + ("_vote31" if new else "")
    c = COMBOS[name]       # new: 31번 투표 + --t-floor (보존 8 → 4 까지는 T 규칙, 그 아래 2·1·0 은 예산을 넘을 때만. 예산을 작게 둬 그 아래 단계까지 가게 한다)
    device = device or run_e4.get_device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device, attn_implementation="eager_sparsity")
    item = next(x for x in run_e4.problems() if x["unique_id"] == "aime2024/71")
    msg = [{"role": "user", "content": item["question"] + "\nPlease reason step by step."}]
    plen = tok(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True), return_tensors="pt").input_ids.shape[1]   # baseline 과 같은 방식
    res = []
    for real in (False, True):
        p = replace(make_press(name, 0), tau=16, retain=(8, 4, 2, 1, 0) if new else (8, 4), budget=plen + (60 if new else 64 + n // 2))
        p.last, p.tfloor = ("vote", 4) if new else ("next3", None)      # replace 는 필드만 옮긴다
        if real:
            p = RealBuffer(n, p, {c[0]: (c[1], 256), **{L: (ref, win) for L, ref, _, win in c[3]}}, classify, None if device == "cuda" else "torch")
        r = run_e4.baseline(item, tok, model, device, n, 0, press=p, press_name=name)
        r.update(log_summary(p))
        if real:
            r.update(p.stats())
        res.append(r)
        assert r["input_len"] == plen
        print("진짜 저장" if real else "가짜 양자화", f"프롬프트 {plen} + {r['gen_len']}토큰 {r['seconds']:.0f}초, 묶음별 끝 캐시", r["cache_len_bands"], "닫힌 구간", r["closed_types"], flush=True)
    a, b = res
    same = next((i for i, (x, y) in enumerate(zip(a["output"], b["output"])) if x != y), min(len(a["output"]), len(b["output"])))
    if device == "cuda":
        print(f"GPU(Triton): 생성 글이 앞에서부터 {same}/{len(a['output'])}자 같다. 라벨이 같은 스텝 수",
              {L: sum(x == y for x, y in zip(a["labels_step"][L], b["labels_step"][L])) for L in a["labels_step"]})
    else:
        assert a["output"] == b["output"], f"생성 글이 {same}자에서 갈린다"
        assert a["labels_step"] == b["labels_step"] and a["closed_types"] == b["closed_types"]
        assert a["cache_len_bands"] == b["cache_len_bands"] and a["mean_cache_bands"] == b["mean_cache_bands"]
    assert a["cache_len_avg"] < plen + n, "퇴출이 일어나야 한다"
    assert any("T" in v for v in a["closed_types"].values()), "T 버퍼가 닫히는 경우가 한 번은 나와야 한다 (안 나오면 n 을 늘린다)"
    lv = [x["level"] for _, g in p.last_log["bands"].values() for x in g["segs"]]
    assert {0, 1, 2} <= set(lv), "닫힌 구간이 세 단계(16·8·4개)에 고루 있어야 한 번 줄인 구간을 또 줄이는 경로까지 본 것이다"
    print("구간 단계별 개수 (모든 묶음)", {k: lv.count(k) for k in sorted(set(lv))})
    if new:
        L8 = [L for L in a["labels_step"] if L != -1]
        assert a["labels_step"][-1] == "".join(combine(*(a["labels_step"][L][i] for L in L8)) for i in range(len(a["labels_step"][-1])))
        ln = [x["len"] for _, g in p.last_log["bands"].values() for x in g["segs"] if x["level"] > 0]
        assert {2, 1} & set(ln), "예산 단계(4 → 2 → 1)까지 가야 한다"
        print("31번 층 = 여덟 층 투표, 바닥 아래 단계까지 감. 줄어든 구간의 보존 수별 개수", {k: ln.count(k) for k in sorted(set(ln), reverse=True)})
    print("check ok: 진짜 2·4비트 저장이 가짜 양자화와 같은 글·라벨·캐시 길이를 낸다" if device != "cuda" else "GPU 확인 끝",
          {k: b[k] for k in ("kv_bytes_live", "kv_bytes_alloc", "kv_bytes_fullkv_same_len", "kv_bytes_waiting", "waiting_rows_mean", "waiting_rows_max")},
          f"속도 가짜 {a['tok_per_s']:.1f} / 진짜 {b['tok_per_s']:.1f} 토큰/초")


def check_freq(steps=500):
    """자주 본 토큰 남기기(_freq)를 모델 없이 본다. 셋으로 나눠 본다.
    ① 커널: freq_attn.cpp 의 어텐션 출력이 원본 C++ 커널과 비트까지 같고, 행이 풀어서 PyTorch 로 계산한 값과 같다
    ② 기록: 진짜 저장 엔진(BufEngine)을 무작위 q·k·v 로 직접 돌리며, 세 층에서 토큰마다(들어온 스텝으로 구별) 따로 적은 장부와
       슬롯마다 적은 S·E 가 같은지, 줄일 때마다 남은 토큰이 장부로 고른 것과 같은지 (슬롯 재사용·열 어긋남·흐리기 순서를 잡는다)
    ③ 두 길: C++ 커널로 돌린 엔진과 풀어서 PyTorch 로 돌린 엔진이 모든 층에서 같은 토큰을 남기는지
    구간 길이 32, 보존 23 → … → 4 (T 규칙), 그 아래 2·1·0 은 예산을 넘을 때만."""
    import random
    from dataclasses import replace
    from types import SimpleNamespace
    import real_buffer as rb
    from freq_attn import freq_rows, torch_row

    # ① 커널
    for dtype in (torch.bfloat16, torch.float32):
        torch.manual_seed(0)
        hkv, d, f = 8, 128, dict(dtype=dtype, device="cpu")
        L = rb.BufLayer(hkv, d, dtype, 4096, "cpu")
        L.pk, L.pv = torch.randn(hkv, 100, d, **f), torch.randn(hkv, 100, d, **f)
        t = 0
        for seg in range(24):
            x = "RET"[seg % 3]
            for _ in range(rb.G):
                t += 1
                L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
                L.rt[-1] = x
            L.quant("ternary" if x == "T" else "nvfp4", seg % 6, x)
        for seg, new in [(0, 8), (2, 4), (3, 0), (0, 3), (5, 1)]:
            L.evict(seg, new)
        for x in "RTE" * 5 + "R":
            t += 1
            L.add(torch.randn(hkv, d, **f), torch.randn(hkv, d, **f), t)
            L.rt[-1] = x
        L.fq = dict(norm="rate", fade=0.8)                   # elig 만 쓴다
        worst = 0.0
        for _ in range(5):
            q = 3 * torch.randn(32, d, **f)
            el = L.elig(t)
            ref = rb.fused_rows(L, q, d ** -0.5)
            out, row = freq_rows(L, q, d ** -0.5, el)
            assert torch.equal(out, ref) and torch.equal(freq_rows(L, q, d ** -0.5)[0], ref), "어텐션 출력이 원본 커널과 달라졌다"
            tr = torch_row(L, q, d ** -0.5, el)
            worst = max(worst, ((row - tr).abs().max() / tr.max()).item())
            assert (row[~el] == 0).all() and abs(row.sum().item() - 1) < 1e-4 and el.sum() == len(L) - 4 - 8 and not el[:4].any()
        assert worst < 1e-4, worst
    print(f"check ok: 새 커널의 어텐션 출력이 원본 C++ 커널과 비트까지 같고, 행은 PyTorch 로 푼 값과 같다 (최대 상대 오차 {worst:.1e})")

    # ②③ 엔진
    name = "thinkv_strong_perlayer_each_decoding_buffer8_vote31"
    c = COMBOS[name]
    fns = {c[0]: (c[1], 256), **{L: (ref, win) for L, ref, _, win in c[3]}}
    cfg = SimpleNamespace(head_dim=64, num_attention_heads=8, num_key_value_heads=2, num_hidden_layers=32)
    P, hq, hkv, d = 40, 8, 2, 64
    g = torch.Generator().manual_seed(1)
    rn = lambda *sh: torch.randn(*sh, generator=g).to(torch.bfloat16)
    pre = [(rn(hkv, P, d), rn(hkv, P, d)) for _ in range(32)]
    data = [[(3 * rn(hq, d), rn(hkv, d), rn(hkv, d)) for _ in range(32)] for _ in range(steps)]    # q 를 키워 어텐션이 뾰족하게 (안 그러면 전부 '봤다')

    def engine(attn, norm, books=()):
        p = replace(make_press(name, 0), tau=32, retain=(23, 16, 11, 8, 6, 4, 2, 1, 0), budget=P + 150)
        p.last, p.tfloor = "vote", 4
        rng = random.Random(0)
        E = rb.BufEngine(cfg, torch.bfloat16, steps + 64, p, fns, lambda x, th: rng.choices("RET", weights=(40, 25, 35))[0], attn, "cpu", dict(norm=norm, fade=0.8))
        E.fades = [[] for _ in E.layers]                     # 층마다 흐린 (스텝, 값). 장부와 따로 적어, 흐리기가 제때 일어났는지를 라벨에서 다시 센 것과 견준다
        for i, L in enumerate(E.layers):
            L.fade = lambda f, i=i, fade=L.fade: (E.fades[i].append((E.t, f)), fade(f))[1]
        for l in books:                                      # 장부: 들어온 스텝 -> [S, E]. 슬롯 번호를 쓰지 않고 따로 적는다
            _book(E, E.layers[l], norm)
        for l, (k, v) in enumerate(pre):
            E.prefill(l, k, v)
        for row in data:
            for l, (q, k, v) in enumerate(row):
                E.attend(l, q, k, v, d ** -0.5)
        return E, p

    def _book(E, L, norm):
        import numpy as np
        f32, one = np.float32, np.float32(1)
        book, stat = {}, {"evict": 0, "tie": 0, "reuse": 0, "el": 0, "seen": 0, "cut": 0}            # 장부도 엔진처럼 32비트 실수로 (64비트면 점수가 거의 같은 두 토큰의 순서가 반올림으로 갈린다)
        L.book, L.stat = book, stat
        alive = lambda kind: {int(b): s for s, b in enumerate(L.born[kind][:L.pools[kind].k.shape[0]].tolist()) if L.pools[kind].bt.live_mask.reshape(-1)[s]}
        see, fade, quant, evict = L.see, L.fade, L.quant, L.evict

        def see2(row):
            off, thr = L.pk.shape[1] + L.nb, (0.01 * row.max()).item()
            assert row[:4].sum() == 0 and off == P + len(L.rtm)
            for kind, pool in L.pools.items():
                for b, s in alive(kind).items():
                    if b <= E.t - 8:
                        book[b][1] += one
                        book[b][0] += f32(row[off + s].item() >= thr)
                        stat["el"], stat["seen"] = stat["el"] + 1, stat["seen"] + (row[off + s].item() >= thr)
                    else:
                        assert row[off + s] == 0
                off += pool.k.shape[0]
            see(row)

        def fade2(f):
            for x in book.values():
                x[0], x[1] = x[0] * f32(f), x[1] * f32(f)
            fade(f)

        def quant2(kind, seg, x):
            new = [L.rtm[i] for i, y in enumerate(L.rt) if y == x]
            used = set(range(L.pools[kind].k.shape[0])) - set(alive(kind).values())      # 지금 죽어 있는 슬롯
            quant(kind, seg, x)
            a = alive(kind)
            stat["reuse"] += len(used & {a[b] for b in new})
            for b in new:
                book[b] = [f32(0), f32(0)]

        def evict2(seg, new):
            kind = L.segs[seg][0]
            a = alive(kind)
            inv = {s: b for b, s in a.items()}
            toks = [inv[s] for p in L.segs[seg][1] for s in p.slots]
            sc = {b: float((book[b][0] + one) / (book[b][1] + one) if norm == "rate" else book[b][0]) for b in toks}
            ranked = sorted(toks, key=lambda b: (-sc[b], -b))
            want = set(ranked[:new])
            stat["cut"] += 0 < new < len(toks) and sc[ranked[new - 1]] == sc[ranked[new]]
            evict(seg, new)
            a = alive(kind)
            got = {b for b in toks if b in a}
            assert got == want, (seg, new, sorted(got ^ want))
            stat["evict"] += 1
            stat["tie"] += len(set(sc.values())) < len(toks)
            for b in set(toks) - got:
                del book[b]
        L.see, L.fade, L.quant, L.evict = see2, fade2, quant2, evict2

    surv = lambda E: [sorted(L.rtm + [x for k, p in L.pools.items() for x in L.born[k][:p.k.shape[0]][torch.from_numpy(p.bt.live_mask.reshape(-1)[:p.k.shape[0]]) != 0].tolist()]) for L in E.layers]
    for norm in ("rate", "count"):
        A, p = engine("fused", norm, books=(0, 5, 31))
        n_ev = n_tie = n_re = 0
        for l in (0, 5, 31):
            L = A.layers[l]
            for kind, pool in L.pools.items():               # 끝까지 남은 토큰: 슬롯마다 적은 S·E 가 장부와 같다
                S = pool.k.shape[0]
                for s in range(S):
                    if pool.bt.live_mask.reshape(-1)[s]:
                        b = int(L.born[kind][s])
                        assert abs(L.S[kind][s].item() - L.book[b][0]) < 1e-3 and abs(L.E[kind][s].item() - L.book[b][1]) < 1e-3, (l, kind, s, b)
                assert (L.S[kind][:S] <= L.E[kind][:S] + 1e-4).all()
            assert [sum(L.tot[k][j] for k in L.tot) for j in (0, 1)] == [L.stat["el"], L.stat["seen"]] and 0 < L.stat["seen"] < L.stat["el"], (l, L.tot, L.stat)
            assert L.sel[6] == L.stat["cut"], (l, L.sel, L.stat)
            n_ev, n_tie, n_re = n_ev + L.stat["evict"], n_tie + L.stat["tie"], n_re + L.stat["reuse"]
        assert n_ev > 100 and n_tie > 10 and n_re > 100, (n_ev, n_tie, n_re)      # 줄이기·동점·슬롯 재사용이 실제로 일어났어야 본 것이다
        lv = [x["level"] for _, s in p.log["bands"].values() for x in s["segs"]]
        assert max(lv) >= 7, "T 규칙(→4)과 예산 단계(→2)까지 가야 한다"
        n_fade = 0
        for l, L in enumerate(A.layers):                     # 흐리기: 그 층 묶음의 라벨에서 다시 센 'T 구간이 닫힌 스텝'에, 그때만, 0.8 로 (라벨 i 는 스텝 i + 2 에 붙는다)
            lab, n, want = p.st[p.band[l]]["labels"], 0, []
            for i, x in enumerate(lab):
                n += x == "T"
                if x == "T" and n % p.tau == 0:
                    want.append((i + 2, 0.8))
            assert A.fades[l] == want and want, (l, A.fades[l], want)
            n_fade += len(want)
        assert len({tuple(f) for f in A.fades}) > 1, "층 묶음마다 닫히는 때가 달라야 묶음을 제대로 본 것이다"
        st = RealBufferStats(rb, A, p, fns, steps)
        assert st["freq"]["norm"] == norm and st["freq"]["picks"] > 0 and 0 <= st["freq"]["dropped_age_rank"] <= 1
        assert len(st["freq"]["layers"]) == 32 and all(len(x) == 11 for x in st["freq"]["layers"]) and st["freq"]["ties"] == sum(x[6] for x in st["freq"]["layers"])
        assert st["attn_kernel"] == "freq_attn" and 0 < st["freq"]["seen_share"] < 1
        assert st["freq"]["score_bytes_live"] == 8 * sum(int(q.bt.live_mask.sum()) for L in A.layers for q in L.pools.values())
        assert all(len(v) == len(A.layers[l]) - P for l, v in st["survivors"].items()) and sorted(st["survivors"]) == [3, 9, 13, 14, 18, 19, 24, 30, 31]
        assert len(A.clock[0]) == 5 and "score" in st["tpot_parts_ms"]
        B, _ = engine("torch", norm)
        a, b = surv(A), surv(B)
        same = sum(len(set(x) & set(y)) for x, y in zip(a, b)) / sum(map(len, a))
        assert a == b, f"C++ 커널로 돌린 엔진과 PyTorch 로 돌린 엔진이 남긴 토큰이 다르다 (같은 비율 {same:.4f})"
        print(f"check ok: 점수 {norm}. 세 층의 장부와 같다 (줄이기 {n_ev}번, 그중 동점 있는 것 {n_tie}번, 다시 쓴 슬롯 {n_re}개). 32개 층이 자기 묶음의 T 구간이 닫힌 스텝에만 흐렸다 ({n_fade}번). 두 길이 32개 층 모두 같은 토큰을 남긴다. "
              f"버린 토큰의 나이 순위 평균 {st['freq']['dropped_age_rank']:.2f} (0.5 = 나이와 무관), 남긴/버린 점수 {st['freq']['kept_score']:.2f}/{st['freq']['dropped_score']:.2f}")
    K, pk = _kmeans_engine(rb, cfg, fns, name, pre, data, P, d, steps)
    assert len(K.clock[0]) == 4 and all(L.S[k].numel() == 0 for L in K.layers for k in L.S), "K-평균 설정은 점수를 적지 않는다"
    assert RealBufferStats(rb, K, pk, fns, steps)["attn_kernel"] == "ventuno_attn"
    print("check ok: K-평균 설정은 그대로 (점수 기록 없음, 시간 칸 4개)")


def check_group():
    """묶어서 고르는 두 순서 함수와 무리 나누기를 따로 본다 (엔진 없이)."""
    import random
    from real_buffer import kmeans_assign, order_chunk, order_clus
    rng = random.Random(0)
    for trial in range(200):
        n = rng.choice((128, 91, 64, 23, 9, 4))
        grp = sorted(rng.randrange(max(n // 4, 1)) for _ in range(n))                 # 묶음 크기가 고르지 않게 (일부가 빠진 뒤의 모양)
        sc, born = [rng.choice((0.1, 0.25, 0.5, 1.0)) * rng.random() for _ in range(n)], rng.sample(range(10 * n), n)
        mem = {}
        for j, g in enumerate(grp):
            mem.setdefault(g, []).append(j)
        best = lambda m: min(m, key=lambda j: (-sc[j], -born[j]))
        for new in {1, 2, max(n // 3, 1), max(n - 1, 1)}:
            oc, ol = order_chunk(sc, born, grp), order_clus(sc, born, grp)
            assert sorted(oc) == sorted(ol) == list(range(n))
            keep = set(oc[:new])                                                       # 이웃 조각: 통째로 남은 조각들 + 경계 조각 하나의 점수 높은 쪽
            part = [g for g, m in mem.items() if 0 < len(keep & set(m)) < len(m)]
            assert len(part) <= 1
            tot = lambda g: sum(sc[j] for j in mem[g])
            kept, gone = [g for g, m in mem.items() if set(m) <= keep], [g for g, m in mem.items() if not keep & set(m)]
            assert not kept or not gone or min(map(tot, kept)) >= max(map(tot, gone))
            if part:
                m = mem[part[0]]
                assert (not kept or tot(part[0]) <= min(map(tot, kept))) and (not gone or tot(part[0]) >= max(map(tot, gone)))
                assert min(sc[j] for j in m if j in keep) >= max(sc[j] for j in m if j not in keep)
            keep = set(ol[:new])                                                       # 닮은 무리: 무리 수 이상이면 모든 무리의 1등이 남고, 무리 안에서는 점수 높은 것부터
            if new >= len(mem):
                assert all(best(m) in keep for m in mem.values())
            else:
                assert all(len(keep & set(m)) <= 1 for m in mem.values()) and keep <= {best(m) for m in mem.values()}
                assert min(sc[j] for j in keep) >= max((sc[best(m)] for m in mem.values() if best(m) not in keep), default=0)
            for m in mem.values():
                k = [j for j in m if j in keep]
                assert not k or len(k) == len(m) or min(sc[j] for j in k) >= max(sc[j] for j in m if j not in keep)
            cnt = sorted(len(keep & set(m)) for m in mem.values() if len(m) > max(len(keep & set(x)) for x in mem.values()) - 1)
            assert not cnt or cnt[-1] - cnt[0] <= 1, "아직 남길 토큰이 있는 무리끼리는 남긴 수가 1 넘게 차이 나지 않는다"
    torch.manual_seed(0)
    keys = torch.randn(8, 128, 16)
    keys[:, 64:] = keys[:, :64] + 0.01 * torch.randn(8, 64, 16)                       # 뒤 64개는 앞 64개와 거의 같다: 짝끼리 같은 무리여야 한다
    a = kmeans_assign(keys, 32)
    assert a.shape == (128,) and 0 <= int(a.min()) and int(a.max()) < 32 and (a[:64] == a[64:]).float().mean() > 0.95
    assert (kmeans_assign(keys, 32) == a).all()
    from thinkv.kmeans import select_representative_tokens                             # 같은 묶기라면 K-평균 대표들은 서로 다른 무리에서 나온다 (빈 무리를 채운 것만 예외)
    rep = select_representative_tokens(keys, 32)
    assert len(set(a[rep].tolist())) >= int(torch.bincount(a, minlength=32).gt(0).sum()) - 0 and len(set(a[rep].tolist())) == len(set(a.tolist()))
    print("check ok: 이웃 조각(통째로, 경계 조각만 일부)·닮은 무리(무리마다 점수 높은 것부터)의 순서와 무리 나누기")


def check_freq_e2e(n=700, device="cpu"):
    """작은 무작위 Llama(32층, 가중치 무작위)로 실제 실행 길을 그대로 지나가 본다: make_press → baseline(generate) → log_summary → stats → json.
    8B 모델은 올리지 않는다 (토크나이저만 읽는다). device="mps" 면 모델은 Mac GPU, KV·어텐션은 CPU 인 실제 Mac 실행과 같은 나눔을 본다.
    라벨은 무작위(R 40 · E 25 · T 35%)로 준다: 무작위 가중치의 희소도로는 유형이 섞이지 않는다."""
    import json
    import random
    from dataclasses import replace
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from real_buffer import RealBuffer
    name = "thinkv_strong_perlayer_each_decoding_buffer8_vote31_freq"
    c = COMBOS[name]
    fns = {c[0]: (c[1], 256), **{L: (ref, win) for L, ref, _, win in c[3]}}
    tok = AutoTokenizer.from_pretrained(MODEL)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=32, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=8192, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).to(device).eval()
    for m in model.modules():                                # 어텐션이 뾰족해지게 쿼리 쪽 가중치를 키운다 (안 그러면 모든 칸이 '봤다'가 된다)
        if hasattr(m, "q_proj"):
            m.q_proj.weight.data *= 40
    model.set_attn_implementation("eager_sparsity")
    item = {"unique_id": "tiny/0", "answer": "1", "question": "What is 1 + 0?"}
    plen = tok(tok.apply_chat_template([{"role": "user", "content": item["question"] + "\nPlease reason step by step."}], tokenize=False, add_generation_prompt=True), return_tensors="pt").input_ids.shape[1]

    old = dict(STATE)
    STATE.update(tfloor=4, fade=0.8, score="rate")
    w = make_press(name, 0, plen + 150, (91, 64, 45, 32, 23, 16, 11, 8, 6, 4, 2, 1, 0), n)      # 실제 실행이 부르는 모양 그대로
    assert isinstance(w, RealBuffer) and w.freq == {"norm": "rate", "fade": 0.8, "group": None} and w.p.last == "vote" and w.p.tfloor == 4 and w.budget == plen + 150
    STATE.clear()
    STATE.update(old)

    for g in GROUPS:                                          # 묶어서 고르는 두 설정도 같은 길로 만들어진다
        STATE.update(tfloor=4)
        w = make_press(name + "_" + g, 0, plen + 150, (91, 64, 45, 32, 23, 16, 11, 8, 6, 4, 2, 1, 0), n)
        assert isinstance(w, RealBuffer) and w.freq == {"norm": "rate", "fade": 0.8, "group": g} and w.p.last == "vote" and w.p.tfloor == 4
        STATE.clear()
        STATE.update(old)
    check_group()

    out = {}
    for sel in ("freq", "freq_chunk4", "freq_clus32", "kmeans"):
        p0 = replace(make_press(name[:-5], 0), tau=32, retain=(23, 16, 11, 8, 6, 4, 2, 1, 0), budget=plen + 150)
        p0.last, p0.tfloor = "vote", 4
        rng = random.Random(0)
        p = RealBuffer(n, p0, fns, lambda x, th: rng.choices("RET", weights=(40, 25, 35))[0], None, {"norm": "rate", "fade": 0.8, "group": sel[5:] or None} if sel != "kmeans" else None)
        r = run_e4.baseline(item, tok, model, device, n, 0, press=p, press_name=name)
        r.update(setting=name, budget=p.budget, retain=p.retain, correct=bool(r["correct"]), **log_summary(p))
        r.update(real4=True, **p.stats())
        r = json.loads(json.dumps(r))                        # 결과 한 줄이 그대로 파일에 써지는지
        E = p.engine
        assert r["gen_len"] == n and r["kv_device"] == "cpu" and r["attn"] == "fused" and r["select"] == sel, (r["gen_len"], r["kv_device"], r["attn"], r["select"])
        assert r["model_device"].startswith(device) and len(r["code"]) == 12 and r["attn_kernel"] == ("freq_attn" if sel != "kmeans" else "ventuno_attn"), (r["model_device"], r["code"], r["attn_kernel"])
        assert max(p.last_log["cache_len"]) <= plen + 150 + 1e-6, "예산을 넘었다"
        assert all(len(v) == len(E.layers[int(l)]) - plen for l, v in r["survivors"].items()) and len(r["survivors"]) == 9
        lv = [x["level"] for _, g in p.last_log["bands"].values() for x in g["segs"]]
        assert max(lv) >= 7, "T 규칙(→4)과 예산 단계까지 가야 한다"
        if sel != "kmeans":
            f = r["freq"]
            assert f["picks"] > 300 and 0 < f["dropped_age_rank"] < 1 and "score" in r["tpot_parts_ms"] and f["group"] == (sel[5:] or None)
            assert sel != "freq" or f["kept_score"] >= f["dropped_score"]          # 묶음 단위로 고르면 남긴 쪽 점수가 꼭 높지는 않다
            assert (r["kmeans"]["calls"] > 0) == (sel == "freq_clus32"), "K-평균은 닮은 무리 설정에서만, 구간마다 한 번 돈다"
            live = lambda L, k, q: L.grp[k][:q.k.shape[0]][torch.from_numpy(q.bt.live_mask.reshape(-1)[:q.k.shape[0]]) != 0].tolist()
            if sel == "freq_clus32":                              # 한 번 묶은 무리를 끝까지 쓴다: 층마다 K-평균 횟수 = 그 층 묶음에서 줄인 적 있는 구간 수
                assert all(L.km[0] == sum(x["level"] > 0 for x in E.p.st[E.p.band[l]]["segs"]) for l, L in enumerate(E.layers))
                assert all(-1 <= x < p0.tau // 4 for L in E.layers for k, q in L.pools.items() for x in live(L, k, q))
            if sel == "freq_chunk4":                              # 조각 번호는 구간에 들어온 순서 ÷ 4
                assert all(0 <= x < p0.tau // 4 for L in E.layers for k, q in L.pools.items() for x in live(L, k, q))
            seen = [(L.S[k][:q.k.shape[0]].sum().item(), L.E[k][:q.k.shape[0]].sum().item()) for L in E.layers for k, q in L.pools.items()]
            assert all(0 <= a <= b for a, b in seen) and sum(a for a, _ in seen) > 0 and sum(a for a, _ in seen) < 0.98 * sum(b for _, b in seen), "'봤다'가 전부이거나 전무하면 본 것이 아니다"
        else:
            assert "freq" not in r and "score" not in r["tpot_parts_ms"] and r["kmeans"]["calls"] > 300
        out[sel] = r
    f, t = out["freq"]["freq"], out["freq"]["tpot_parts_ms"]
    print(f"check ok: 작은 무작위 모델({device})로 실제 실행 길을 끝까지 ({n}토큰, 예산 {plen + 150}). 고르기 {f['picks']}번, 버린 토큰의 나이 순위 평균 {f['dropped_age_rank']:.2f}, "
          f"남긴/버린 점수 {f['kept_score']:.2f}/{f['dropped_score']:.2f} | 토큰당 ms: 어텐션 {t['attention']:.1f}, 점수 기록 {t['score']:.1f}, 희소도 재기 {t['measure']:.1f}, 관리 {t['manage']:.1f} "
          f"(K-평균일 때 어텐션 {out['kmeans']['tpot_parts_ms']['attention']:.1f}, 관리 {out['kmeans']['tpot_parts_ms']['manage']:.1f}) | 고르는 시간 합 {out['freq']['select_s'] * 1e3:.0f}ms 대 K-평균 {out['kmeans']['select_s'] * 1e3:.0f}ms")


def RealBufferStats(rb, E, p, fns, steps):
    """엔진을 직접 돌린 뒤 RealBuffer.stats() 를 부른다 (모델 없이)."""
    r = rb.RealBuffer(steps + 64, p, fns, classify, E.attn, E.fq)
    r.engine = E
    return r.stats()


def _kmeans_engine(rb, cfg, fns, name, pre, data, P, d, steps, n=120):
    import random
    from dataclasses import replace
    p = replace(make_press(name, 0), tau=32, retain=(23, 16, 11, 8, 6, 4, 2, 1, 0), budget=P + 150)
    p.last, p.tfloor = "vote", 4
    rng = random.Random(0)
    E = rb.BufEngine(cfg, torch.bfloat16, steps + 64, p, fns, lambda x, th: rng.choices("RET", weights=(40, 25, 35))[0], "fused", "cpu")
    for l, (k, v) in enumerate(pre):
        E.prefill(l, k, v)
    for row in data[:n]:
        for l, (q, k, v) in enumerate(row):
            E.attend(l, q, k, v, d ** -0.5)
    return E, p


MODEL = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--model"), "deepseek-ai/DeepSeek-R1-Distill-Llama-8B")

if __name__ == "__main__":
    if "--no-decode-mask" in sys.argv:     # Mac GPU(mps) 누수 막기: 생성 스텝(쿼리 1개)에는 어텐션 마스크를 만들지 않는다 (2026-12-06)
        # 생성 스텝의 마스크는 전부 0 이라 더해도 값이 같다. 만들면 길이가 스텝마다 달라 mps 가 모양마다 그래프를 쌓는다 (토큰당 약 0.75MB,
        # 무압축은 길이가 계속 늘어 32,768토큰에 25GB). ondevice.ventuno_cache.attach 의 수정과 같은 것을 HF 캐시 길(eager_sparsity)에 건다. thinkv/ 는 고치지 않는다.
        sys.argv.remove("--no-decode-mask")
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import eager_mask
        AttentionMaskInterface.register("eager_sparsity", lambda cache_position, **kw: None if cache_position.shape[0] == 1 else eager_mask(cache_position=cache_position, **kw))
    if "--t-floor" in sys.argv:            # run_e4 는 모르는 옵션이라 여기서 꺼낸다: T 구간이 닫힐 때 줄여도 되는 최소 보존 수
        i = sys.argv.index("--t-floor")
        STATE["tfloor"] = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    for opt, key, cast in (("--fade", "fade", float), ("--score", "score", str)):   # _freq 설정: 전환 때 흔적에 곱하는 값(기본 0.8), 점수 rate(기본)|count
        if opt in sys.argv:
            i = sys.argv.index(opt)
            STATE[key] = cast(sys.argv[i + 1])
            del sys.argv[i:i + 2]
    if "--real4" in sys.argv and not torch.cuda.is_available():
        # Mac: 모델(가중치 곱)은 GPU(mps), KV 저장·어텐션은 CPU (real_buffer 가 층마다 q·k·v 만 옮긴다). 1바이트 스케일(float8)이 mps 에 없어서다.
        # 2026-12-05 22:05 전의 Mac 실행은 모델까지 CPU 였다. 그렇게 돌리려면 KV_MODEL_DEVICE=cpu
        run_e4.get_device = lambda: os.environ.get("KV_MODEL_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    if "--check-real" in sys.argv:         # Mac 은 --device cpu 로 (진짜 저장의 스케일 형식 float8 이 MPS 에 없다)
        check_real(n=int(next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--n"), 800)),
                   device=next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--device"), None), new="--new" in sys.argv)
    elif "--bench-gpu" in sys.argv:       # 서버에서 모델 없이 층 하나의 시간만 잰다 (돌고 있는 실험 옆에서 돌려도 된다)
        bench_gpu()
    elif "--check-kernel" in sys.argv:    # 서버(GPU)에서 진짜 저장 + Triton 커널만 본다. 모델 없음
        check_kernel()
    elif "--check-freq-e2e" in sys.argv:  # 작은 무작위 모델로 실제 실행 길을 끝까지 (8B 모델은 올리지 않는다). --device mps 면 Mac 실행과 같은 나눔
        check_freq_e2e(device=next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--device"), "cpu"))
    elif "--check-freq" in sys.argv:      # Mac 에서 모델 없이: 자주 본 토큰 남기기 (커널·점수 기록·선택)
        check_freq()
    elif "--check" in sys.argv:
        check()
    else:
        run_e4.main()
