"""새 방법 코드 검사. 진짜 모델은 올리지 않는다(무작위 가중치의 아주 작은 Llama를 CPU에서 씀, 몇 초).
사용: HF_HUB_OFFLINE=1 .venv-kvpress/bin/python -m pytest new-kvpress/test_new_kvpress.py -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

M1, M2, M3, M4 = (common.method(n) for n in common.METHODS)


def load(rel):
    return common.load_py(HERE / rel)


@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512)
    return LlamaForCausalLM._from_config(cfg, attn_implementation=common.ATTN).eval()


# ---- 재생(저장된 풀이를 모델에 다시 통과) ----
def test_replay_gives_one_value_per_generated_token_and_chunking_does_not_change_it(tiny):
    torch.manual_seed(1)
    input_len, n_gen = 9, 41
    seq = torch.randint(0, 50, (input_len + n_gen - 1,))          # 프롬프트 + 생성 토큰(마지막 제외)
    whole = common.replay(tiny, seq, input_len, [M1, M2, M3, M4], chunk=1000)
    parts = common.replay(tiny, seq, input_len, [M1, M2, M3, M4], chunk=7)
    steps = n_gen - 1
    assert whole[M1.NAME].shape == (len(M1.CHANNELS), 3, steps)   # (채널, 레이어, 스텝)
    assert whole[M2.NAME].shape == (len(M2.CHANNELS), 3, steps)
    assert whole[M3.NAME].shape == (len(M3.CHANNELS), steps)      # (채널, 스텝)
    assert whole[M4.NAME].shape[1:] == (steps, 32)                # (고른 레이어, 스텝, 차원)
    for k in whole:
        assert torch.allclose(whole[k].float(), parts[k].float(), atol=2e-3), k


def test_replay_attention_row_is_the_models_head_averaged_attention(tiny):
    torch.manual_seed(2)
    seq = torch.randint(0, 50, (20,))
    ref = tiny(seq.view(1, -1), output_attentions=True).attentions            # 레이어마다 (1, 헤드, 20, 20)
    got = common.replay(tiny, seq, 5, [M2], chunk=6)[M2.NAME]                 # 채널: prompt, sink
    for layer in range(3):
        row = ref[layer][0].mean(0)[5:]                                        # 생성 토큰 위치의 행
        assert torch.allclose(got[M2.CHANNELS.index("sink"), layer], row[:, 0], atol=1e-4)
        want = row[:, 1:5].sum(-1) / (1 - row[:, 0])
        assert torch.allclose(got[M2.CHANNELS.index("prompt"), layer], want, atol=1e-4)


# ---- 방법 1·2: 어텐션 한 줄에서 재는 값 ----
def uniform_row(g, sink=0.5):
    row = torch.full((1, g + 1), (1 - sink) / g)
    row[0, 0] = sink
    return row, torch.tensor([g])


def test_attention_distance_is_share_of_recent_tokens_excluding_first_token():
    row, g = uniform_row(300)
    got = dict(zip(M1.CHANNELS, M1.measure(row, g, 31)[:, 0].tolist()))
    assert got == pytest.approx({"recent16": 16 / 300, "recent64": 64 / 300, "recent256": 256 / 300}, abs=1e-5)


def test_attention_distance_window_longer_than_context_gives_one():
    row, g = uniform_row(10)
    assert M1.measure(row, g, 4)[:, 0].tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)


def test_prompt_mass_is_share_on_prompt_tokens_excluding_first_token():
    row, g = uniform_row(300, sink=0.8)
    got = dict(zip(M2.CHANNELS, M2.measure(row, g, 31)[:, 0].tolist()))
    assert got == pytest.approx({"prompt": 30 / 300, "sink": 0.8}, abs=1e-5)


# ---- 방법 3: 다음 토큰 엔트로피 ----
def test_entropy_is_log_vocab_for_uniform_and_zero_for_certain():
    logits = torch.zeros(2, 1000)
    logits[1, 3] = 100.0
    got = dict(zip(M3.CHANNELS, M3.measure(logits).tolist()))
    assert got["entropy"] == pytest.approx([math.log(1000), 0.0], abs=1e-4)
    assert got["top1"] == pytest.approx([1 / 1000, 1.0], abs=1e-4)


# ---- 키워드 라벨(검증용 정답) ----
def test_keyword_labels_follow_the_token_that_contains_the_keyword():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    ids = tok("Compute 2 + 2 first. Wait, that is wrong. I think so. Now add them. Done here.", add_special_tokens=False,
              return_tensors="pt").input_ids[0]
    lab, dist = common.keyword_labels(tok, ids, W=3)
    words = [tok.decode([int(i)]).strip().lower() for i in ids[:-1]]
    assert lab[words.index("wait")] == 2 and lab[words.index("think")] == 1 and lab[words.index("now")] == 0
    assert lab[0] == -1 and dist[0] == -1                                      # 키워드 앞은 미라벨
    w = words.index("wait")
    assert list(dist[w:w + 3]) == [0, 1, 2] and lab[w + 3] == -1               # 키워드에서 W토큰까지만


# ---- 방법 1~3 판정용 지표 ----
def test_summary_auc_is_high_for_a_signal_that_tracks_labels_and_half_for_noise():
    rng = np.random.default_rng(0)
    labs = [np.repeat(rng.integers(-1, 3, 60), 50) for _ in range(3)]          # 50토큰씩 같은 라벨
    good = [np.where(l == 2, 1.0, 0.0) + rng.normal(0, 0.3, len(l)) for l in labs]
    noise = [rng.normal(0, 1, len(l)) for l in labs]
    s_good, s_noise = common.summarize(good, labs), common.summarize(noise, labs)
    assert s_good["TvsE"]["pooled"] > 0.95 and s_good["TvsE"]["per_problem_median"] > 0.95
    assert abs(s_noise["TvsE"]["pooled"] - 0.5) < 0.05
    assert s_noise["flip_rate"] == pytest.approx(2 / 3, abs=0.03)              # 무작위면 3등급 중 다른 등급으로 갈 확률
    assert common.verdict(s_good) is True and common.verdict(s_noise) is False


def test_summary_flip_rate_is_low_for_a_signal_that_stays_put():
    labs = [np.zeros(3000, int)]
    steady = [np.repeat(np.array([0.1, 0.5, 0.9] * 10), 100)]                  # 100토큰마다만 바뀜
    assert common.summarize(steady, labs)["flip_rate"] < 0.02


# ---- 방법 4: 은닉 상태 탐침 ----
@pytest.mark.parametrize("mlp", [False, True])
def test_probe_scores_high_on_held_out_problem_when_types_are_separable_and_chance_when_not(mlp):
    probe = load("4_hidden_probe/probe.py")
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 3, (3, 16))
    ys = [rng.integers(0, 3, 400) for _ in range(4)]
    Xs = [(centers[y] + rng.normal(0, 1, (400, 16))).astype(np.float32) for y in ys]
    noise = [rng.normal(0, 1, (400, 16)).astype(np.float32) for _ in ys]
    assert probe.balanced_acc(np.concatenate(probe.leave_one_out(Xs, ys, mlp)), np.concatenate(ys)) > 0.95
    assert probe.balanced_acc(np.concatenate(probe.leave_one_out(noise, ys, mlp)), np.concatenate(ys)) < 0.45


def test_balanced_acc_is_mean_recall_so_majority_guess_scores_one_third():
    probe = load("4_hidden_probe/probe.py")
    y = np.array([0] * 90 + [1] * 5 + [2] * 5)
    assert probe.balanced_acc(np.zeros(100, int), y) == pytest.approx(1 / 3)


def test_sparsity_labels_threshold_each_layer_and_vote_with_the_calibration_tie_rule():
    ps = load("4_hidden_probe/probe_sparsity.py")
    nan = np.nan
    phi = {"max1": np.zeros((32, 6)), "top5": np.zeros((32, 6))}
    phi["max1"][24] = [0.1, 0.2955, 0.4, 0.4932, 0.9, nan]
    # 한 층: 첫 문턱 미만 실행(0), 두 문턱 사이 추론(1), 둘째 문턱 이상 전환(2) — thinkv/press.py 와 같은 경계. 값이 없으면 -1
    assert ps.sparsity_labels(phi, [("max1", 24, (0.2955, 0.4932))]).tolist() == [0, 1, 1, 2, 2, -1]
    # 두 층: 둘 다 전환일 때만 전환, 실행=전환 동률은 실행, 그 밖의 동률은 추론. 한 층이라도 값이 없으면 -1
    phi["top5"][7] = [0.9, 0.9, 0.4, 0.1, 0.1, 0.9]         # 전환 전환 추론 실행 실행 전환
    phi["max1"][30] = [0.9, 0.3, 0.9, 0.9, 0.1, nan]        # 전환 추론 전환 전환 실행 없음
    assert ps.sparsity_labels(phi, [("top5", 7, (0.339, 0.443)), ("max1", 30, (0.2549, 0.4685))]).tolist() == [2, 1, 1, 0, 0, -1]


def test_vote_is_plurality_and_ties_follow_run_calib_combine():
    ps = load("4_hidden_probe/probe_sparsity.py")
    code = {"E": 0, "R": 1, "T": 2}
    cols = ["TTE", "TER", "EER", "RTR", "TTT", "TE", "RE"]                    # run_calib.check 의 예와 같은 답: T R E R T E R
    for col, want in zip(cols, "TRERTER"):
        assert ps.vote(np.array([[code[c]] for c in col])).tolist() == [code[want]], col


# ---- 방법 5 A: 모델이 스스로 유형 단어를 쓴다 ----
def test_parse_reads_type_word_at_start_of_each_thinking_paragraph():
    a = load("5_type_words/method_a.py")
    text = "Reasoning: plan it.\n\nExecution: 2 + 2 = 4.\n\njust a paragraph\n\nTransition: wait, no.\n</think>\n\nReasoning: not thinking any more"
    segs = a.parse(text)
    assert [t for t, _ in segs] == ["R", "E", None, "T"]                       # </think> 뒤는 세지 않는다
    c = a.compliance(segs)
    assert c["paragraphs"] == 4 and c["labelled_share"] == pytest.approx(3 / 4) and c["counts"] == {"R": 1, "E": 1, "T": 1}


# ---- 방법 5 B: 우리가 유형 단어를 끼워 넣는다 ----
def test_method_b_inserts_word_only_when_type_changes_at_a_paragraph_break(tiny):
    b = load("5_type_words/method_b.py")
    BREAK, WORDS = 5, {0: [40, 41], 1: [42, 43], 2: [44, 45]}
    script = iter([7, BREAK, 8, BREAK, 9, BREAK, 10, 11])                      # 모델이 낼 토큰(검사용으로 고정)
    types = iter([0, 0, 2, 2])                                                 # 시작, 그리고 문단이 끝날 때마다 분류기가 말할 유형
    seen = []

    def pick(logits):
        seen.append(logits)
        return next(script)

    prompt = torch.tensor([[1, 2, 3]])
    out, marks = b.generate_with_words(tiny, prompt, classify=lambda hs: next(types), word_ids=WORDS,
                                       is_break=lambda t: t == BREAK, pick=pick, max_new=8)
    assert out == [40, 41, 7, BREAK, 8, BREAK, 44, 45, 9, BREAK, 10, 11]       # 0 → (0 그대로) → 2 → (2 그대로)
    assert marks == [(0, 0), (6, 2)]
    full = tiny(torch.cat([prompt, torch.tensor([out[:-1]])], 1)).logits[0, -1]
    assert torch.allclose(seen[-1], full, atol=1e-4)                           # 끼워 넣은 단어까지 모델이 실제로 읽었다


def test_method_b_stops_inserting_after_thinking_ends(tiny):
    b = load("5_type_words/method_b.py")
    script = iter([7, 5, 30, 5, 8])                                            # 30 = </think> 역할
    types = iter([0, 1, 2])
    out, marks = b.generate_with_words(tiny, torch.tensor([[1, 2, 3]]), classify=lambda hs: next(types),
                                       word_ids={0: [40], 1: [42], 2: [44]}, is_break=lambda t: t == 5,
                                       pick=lambda logits: next(script), max_new=5, think_end=30)
    assert out == [40, 7, 5, 42, 30, 5, 8] and marks == [(0, 0), (3, 1)]


def test_sampler_never_picks_candidates_beyond_top_p():
    b = load("5_type_words/method_b.py")
    torch.manual_seed(0)
    logits = torch.log(torch.tensor([0.04, 0.9, 0.06]))                       # 0.9 + 0.06 에서 0.95를 넘으므로 0.04짜리는 버려진다
    picks = {b.sample(logits, temperature=1.0, top_p=0.95) for _ in range(300)}
    assert picks == {1, 2}


def test_stored_solutions_rebuild_to_the_recorded_prompt_length():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    files = sorted(common.SRC.glob("*.pt"))
    assert len(files) == 9
    for f in files:
        r = torch.load(f, weights_only=True)
        seq = common.sequence(tok, r)                                          # 프롬프트 길이가 저장값과 다르면 여기서 멈춘다
        assert len(seq) == r["input_len"] + len(r["token_ids"]) - 1


# ---- run.py analyze ----
def test_analyze_without_recorded_data_says_so_instead_of_crashing(tmp_path):
    assert load("run.py").analyze("3_next_token_entropy", tmp_path / "data", tmp_path, tok=None) is None


def test_analyze_reads_saved_records_and_writes_result_and_figure(tmp_path):
    import json
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODEL)
    ids = tok("Okay, think about it. " * 30 + "Wait, no. " * 30, add_special_tokens=False, return_tensors="pt").input_ids[0]
    lab = common.keyword_labels(tok, ids)[0]
    (tmp_path / "data").mkdir()
    for i in range(3):                                                         # 문제 3개, record 가 저장하는 형식 그대로 (채널, 스텝)
        g = torch.Generator().manual_seed(i)
        good = torch.tensor(lab == 2).float() + 0.2 * torch.randn(len(lab), generator=g)
        torch.save({"values": torch.stack([good, torch.randn(len(lab), generator=g)]).half(), "channels": ["good", "noise"],
                    "token_ids": ids}, tmp_path / "data" / f"{i:04d}.pt")
    res = load("run.py").analyze("made_up", tmp_path / "data", tmp_path / "out", tok)
    assert res["good"][0]["TvsR"]["pooled"] > 0.95 and res["good"][0]["signal"] is True
    assert res["noise"][0]["signal"] is False
    assert json.loads((tmp_path / "out/result.json").read_text()).keys() == {"good", "noise"}
    assert (tmp_path / "out/fig_auc.png").stat().st_size > 1000


# ---- press.py: 새 방법의 라벨로 압축 ----
@pytest.fixture(scope="module")
def tiny_press_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    load("press.py")                                                           # thinkv.press 가 eager_sparsity 를 등록한다
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=1024)       # 양자화가 헤드 차원 16칸 묶음을 전제한다
    return LlamaForCausalLM._from_config(cfg, attn_implementation="eager_sparsity").eval()


def run_press(model, press, n=300, **kw):
    torch.manual_seed(0)
    ids = torch.randint(3, 50, (1, 12))
    with torch.no_grad(), press(model):
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n, do_sample=True,
                             pad_token_id=0, **kw)
    return out[0, 12:].tolist()


def test_scalar_label_is_majority_of_per_token_thirds_against_this_runs_history():
    P = load("press.py")
    lo, mid, hi = np.linspace(0.0, 0.1, 128), np.linspace(0.4, 0.6, 128), np.linspace(0.9, 1.0, 128)
    for second, want in ((lo, "R"), (hi, "E")):                                # order="RTE": 낮으면 R, 높으면 E
        press = P.NewPress(source="entropy", order="RTE")
        press.sig = list(mid) + list(second)
        assert press._label(3) == want                                         # 구간 3의 라벨 = 직전 구간(토큰 129~256)의 다수결


def test_type_label_is_majority_of_previous_block_tokens():
    P = load("press.py")
    press = P.NewPress(source="probe")
    press.types = ["E"] * 128 + ["T"] * 70 + ["R"] * 58
    assert [press._label(1), press._label(2), press._label(3)] == ["R", "E", "T"]


@pytest.mark.parametrize("cfg", [dict(source="attention_distance", layer=1), dict(source="prompt_mass", layer=0), dict(source="entropy")])
def test_press_records_one_value_per_token_and_labels_every_block(tiny_press_model, cfg):
    P = load("press.py")
    press = P.NewPress(budget=150, **cfg)
    run_press(tiny_press_model, press)
    log = press.last_log
    assert len(log["labels"]) == 3 and log["labels"][0] == "R" and set(log["labels"]) <= set("ERT")
    assert all(v == v for v in log["phi_block"][1:])                           # 구간 2, 3은 실제로 잰 값이 있다
    assert max(log["cache_len"]) <= 12 + 150 + 128                             # 예산대로 퇴출이 돌았다


def test_press_probe_source_classifies_the_same_vector_as_recorded_hidden_states(tiny_press_model):
    P = load("press.py")
    for layer in (1, 3):                                                       # 3 = 마지막 레이어 출력
        seen = []
        press = P.NewPress(source="probe", hidden_layer=layer, budget=None, quant=None, classify=lambda h: seen.append(h.clone()) or "T")
        gen = run_press(tiny_press_model, press, n=140)
        assert press.last_log["labels"] == ["R", "T"]
        torch.manual_seed(0)
        prompt = torch.randint(3, 50, (1, 12))
        ref = tiny_press_model(torch.cat([prompt, torch.tensor([gen])], 1), output_hidden_states=True).hidden_states[layer][0]
        assert torch.allclose(seen[0], ref[11], atol=1e-4) and torch.allclose(seen[-1], ref[-2], atol=1e-4)


def test_press_words_source_follows_type_words_in_the_text(tiny_press_model):
    P = load("press.py")
    press = P.NewPress(source="words", decode=lambda t: "Execution:")          # 모든 토큰이 'Execution:' 로 읽히면 전부 실행
    run_press(tiny_press_model, press)
    assert press.last_log["labels"] == ["R", "E", "E"]
    press = P.NewPress(source="words", decode=lambda t: "x")
    for t, text in enumerate(["Trans", "ition", ":", " so", "\n\n", "Reasoning", ":"]):
        press.decode = lambda _, text=text: text
        press._on_token(None, (torch.tensor([[t]]),))
    assert press.types == ["R", "R", "T", "T", "T", "T", "R"]                  # 단어가 여러 토큰에 걸쳐도 끝난 순간부터 그 유형


def test_inserter_forces_the_type_word_at_start_and_when_the_classifier_changes(tiny_press_model):
    from transformers import LogitsProcessorList
    P = load("press.py")
    calls = []
    press = P.NewPress(source="words", decode=lambda t: {40: "Transit", 41: "ion:", 42: "Execution:"}.get(t, "x"), hidden_layer=3,
                       classify=lambda h: calls.append(1) or ("T" if len(calls) <= 5 else "E"))
    ins = P.Inserter(press, {"T": [40, 41], "E": [42], "R": [43]}, is_break=lambda t: True)
    gen = run_press(tiny_press_model, press, n=140, logits_processor=LogitsProcessorList([ins]))
    assert gen[:2] == [40, 41] and gen[5] == 42 and ins.marks == 2             # 처음에 T, 분류기가 E로 바뀐 직후 E
    assert press.last_log["labels"] == ["R", "E"]                              # 넣은 단어가 구간 라벨이 된다
