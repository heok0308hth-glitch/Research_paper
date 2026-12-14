"""make_bundle_v9.py -- one markdown file with every raw row the paper rests on.

v9 keeps every v8 section and adds what the v9 edit touched: the CE gap beside the
recovery gap on the 27 int8-vs-fp32 arms (CertDCEMax), the INT3 wound sizes behind
the held-out caption, and the v9 sources themselves (`paper_v9.tex`, the generators,
the checker).

No zip: a single ``paper0-claude-v9-bundle.md``.  Section 0 is an audit that is
computed by parsing the finished file and comparing it with
results/pilot04_bio.json, so "nothing missing" is checked, not asserted.
"""
import glob
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
V5 = os.path.join(RES, "v5")
OUT = os.path.join(HERE, "downloads", "paper0-claude-v9-bundle.md")
V6 = os.path.join(RES, "v6")
V7DIR = os.path.join(RES, "v7")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

P4 = json.load(open(os.path.join(RES, "pilot04_bio.json")))


def js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ section 1
L1 = []
SRC = Counter()
for key in sorted(P4):
    if not key.startswith("E21_"):
        continue
    d = P4[key]
    parts = key[len("E21_"):].split("_")
    model, which = parts[0], "_".join(parts[1:])
    cfg = d["cfg"]
    idx = len([1 for x in L1 if x.startswith("### 1.")]) + 1
    L1.append(f"### 1.{idx} `{key}` — cfg {js(cfg)}, steps/chunk {d.get('steps_per_chunk')}")
    L1.append("")
    ref = d.get("ref", {})
    if ref:
        L1.append(f"기준선: μ = {ref.get('mu'):.4f}, σ = {ref.get('sigma'):.4f}, "
                  f"문턱 μ+3σ = {ref.get('thr'):.4f}")
    L1.append("")
    L1.append("| 스트림 | 암 | 행 수 | healthy | damaged | switch | last8 | on_frac | lat |")
    L1.append("|---|---|---|---|---|---|---|---|---|")
    blocks = []
    for arm in sorted(d["arms"]):
        for r in d["arms"][arm]:
            s = r["summary"]
            L1.append("| {} | `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
                r["stream"], arm, len(r["rows"]),
                "-" if s.get("healthy") is None else round(s["healthy"], 3),
                "-" if s.get("damaged") is None else round(s["damaged"], 3),
                "-" if s.get("switch") is None else round(s["switch"], 3),
                "-" if s.get("last8") is None else round(s["last8"], 3),
                round(s.get("on_frac") or 0, 3), s.get("lat")))
            SRC[(model, which, r["stream"], arm)] += len(r["rows"])
            blocks.append((r["stream"], arm, r["rows"]))
    L1.append("")
    L1.append("```jsonl")
    for stream, arm, rows in blocks:
        for x in rows:
            y = dict(x)
            y["s"] = stream
            y["a"] = arm
            L1.append(js(y))
    L1.append("```")
    L1.append("")

# ---- parse what was written and count
body1 = "\n".join(L1)
BUNDLE = Counter()
for line in body1.splitlines():
    if not line.startswith("{"):
        continue
    y = json.loads(line)
    BUNDLE[(y.get("_m"), y.get("_w"), y["s"], y["a"])] += 1
# the jsonl lines do not carry model/which: rebuild by section order
BUNDLE = Counter()
cur = None
for line in body1.splitlines():
    if line.startswith("### 1."):
        _p = line.split("`")[1][len("E21_"):].split("_")
        cur = (_p[0], "_".join(_p[1:]))
    elif line.startswith("{"):
        y = json.loads(line)
        BUNDLE[(cur[0], cur[1], y["s"], y["a"])] += 1

AUD = []
for k in sorted(SRC):
    n = SRC[k]
    m = BUNDLE.get(k, 0)
    AUD.append((k, n, m, n == m))
missing = [a for a in AUD if not a[3]]

# ------------------------------------------------------------------ assemble
L = []
w = L.append
w("# paper 0 v9 — 원자료 번들 (단일 파일)")
w("")
w("이 파일 하나에 논문의 모든 측정값이 들어 있습니다. zip이 아닙니다.")
w("")
w("- 대상: `paper0-bio-icml-v9.pdf` (본문 8쪽, 벡터 그림) / `paper0-bio-ko-v9.md`")
w("- 수치 생성기: `make_assets_v9.py` (v8 생성기 + v9 항목) → `paper/numbers.tex`")
w("- 독립 검사기: `verify_numbers_v9.py` (정의에서 재계산: 130건, 불일치 0)")
w("- 그림: `make_fig_v5.py` (그림 1의 청크 축을 `x = t − inj_c`로 다시 그림)")
w("- 실험 코드: `pilot04_v3.py`, `v5_exps.py`, `v5_patchrep.py`, `v5_e23.py`, `v5_analyze.py`, `v6/01_paper0_7b_heal.py`(7B, Kaggle T4×2)")
w("")
w("## 0. 완전성 감사 — 빠진 암·청크 행이 0건인지")
w("")
w("이 표는 **완성된 파일의 1절을 다시 파싱해** `results/pilot04_bio.json`과 대조한 결과입니다.")
w("`OK`는 그 (모델, 설정, 스트림, 암)의 원본 행 수와 번들 행 수가 같다는 뜻입니다.")
w("SmolLM2 스트림 0의 몇몇 암은 원본 JSON에 같은 실행이 두 번 들어 있어(재시도 병합), 두 벌 모두 실었습니다.")
w("")
w("| 모델 | 설정 | 스트림 | 암 | 원본 행 수 | 번들 행 수 | 판정 |")
w("|---|---|---|---|---|---|---|")
for (model, which, stream, arm), n, m, ok in AUD:
    w(f"| {model} | {which} | {stream} | `{arm}` | {n} | {m} | {'OK' if ok else '**불일치**'} |")
w("")
w(f"대조한 (스트림, 암) 조합 **{len(AUD)}개**, 불일치 **{len(missing)}건**, "
  f"청크 행 합계 **{sum(a[1] for a in AUD)}행**.")
w("")
w("## 1. 온라인 루프 (E21) — 모든 암의 모든 청크 행")
w("")
w("각 행은 스트림이 실제로 읽은 한 청크입니다. 필드: `s` 스트림, `a` 암, `t` 스트림 시작부터의 청크 인덱스,")
w("`tok` 그 청크의 첫 토큰 위치, `ce_m` 패치 없이 잰 모델 CE, `ce_p` 패치 적용 CE, `ce` 실제 적용 CE,")
w("`on` 패치 적용 여부, `phase` healthy/damaged/switch, `S` CUSUM 통계, `pain_pain` 고정 천장 통증,")
w("`pain_cusum` CUSUM 경보, `gate_on` 게이트 결과, `repairs` 기준값 복원 횟수, `ln_done`,")
w("`lat` 충격 청크의 누적 검출 지연(토큰), `flush_tok` 캐시 재프리필 위치.")
w("")
L.extend(L1)

# section 2
w("## 2. 오프라인 시드 셀 (표 1, E22s) — 스테이지별 원자료")
w("")
w("`lnbp` = 기준값 복원 + 청사진, `patch` = 판독 패치, `bppatch` = 청사진 + 패치,")
w("`bp` = 청사진 단독(기준값 복원 없음). `trn` 필드가 12면 학습 창 12개(표 1이 쓰는 값),")
w("없으면 v3 라운드의 6창 실행입니다. `heals` 안에 각 치유기의 CE와 회복률이 있습니다.")
w("")
w("```jsonl")
n2 = 0
for fn in sorted(glob.glob(os.path.join(V3, "E22s_distilgpt2_*.json"))):
    d = json.load(open(fn))
    d["_file"] = os.path.basename(fn)
    n2 += 1
    w(js(d))
for pat in ("bp_*.json", "patch_trn12_*.json", "bppatch_trn12_*.json"):
    for fn in sorted(glob.glob(os.path.join(V5, pat))):
        d = json.load(open(fn))
        d["_file"] = os.path.basename(fn)
        n2 += 1
        w(js(d))
w("```")
w("")
w(f"오프라인 시드·스테이지 파일 **{n2}개**.")
w("")

# section 3
w("## 3. 게이트 표 (표 2) — 12창 패치, 3시드")
w("")
w("```jsonl")
n3 = 0
for fn in sorted(glob.glob(os.path.join(V5, "gate_trn12_*.json"))):
    d = json.load(open(fn))
    d["_file"] = os.path.basename(fn)
    n3 += 1
    w(js(d))
w("```")
w("")
w(f"게이트 셀 **{n3}개**. `gates[게이트][smith|alice]`에 `ce`, `on`, `d_vs_model`, `d_vs_patched`가 있습니다.")
w("")

# section 4
w("## 4. 세 모델 표 (표 3)와 분리 실험 (E23) + 수술의 가중치 감사")
w("")
w("```jsonl")
n4 = 0
for pat, sub in (("E22m_*.json", V3), ("E23_*.json", V3), ("e23_weight_*.json", V5)):
    for fn in sorted(glob.glob(os.path.join(sub, pat))):
        d = json.load(open(fn))
        d["_file"] = os.path.basename(fn)
        n4 += 1
        w(js(d))
w("```")
w("")
w("`e23_weight_smollm2.json`이 수술 전후의 가중치 오차입니다. `dw_*`는 수술 후 깨끗한 행렬까지의")
w("프로베니우스 거리, `dwd_*`는 수술 후 손상 행렬까지의 거리, `rot`은 인증·관측 상위 256 부분공간의")
w("주각 코사인 평균, `itop`은 그 블록이 상처 에너지에서 차지하는 비율입니다.")
w("")

# section 5
w("## 5. 나머지 v5 실험 — 패치 반복, 청사진 단독, 학습 예산, 드리프트 분석, 바이트 감사")
w("")
w("```jsonl")
n5 = 0
for fn in sorted(glob.glob(os.path.join(V5, "*.json"))):
    b = os.path.basename(fn)
    if b.startswith(("bp_", "patch_trn12_", "bppatch_trn12_", "gate_trn12_", "e23_weight_")):
        continue
    n5 += 1
    w(js({"_file": b, "data": json.load(open(fn))}))
for m in ("distilgpt2", "gpt2", "smollm2"):
    d = P4.get(f"E24_{m}")
    if d:
        n5 += 1
        w(js({"_file": f"E24_{m}", "data": d}))
w("```")
w("")
w("`patchrep.json`의 `single6`은 같은 창·같은 시드로 세 번 반복한 값(모두 동일), `single12`는")
w("학습 창을 12로 늘린 같은 적합입니다. `v5_analyze.json`의 `drift`가 스트림별 짝 차이와 부호검정,")
w("`switch`가 도메인 전환 5스트림 값입니다.")
w("")

# section 6
w("## 6. `paper/numbers.tex` — 논문의 모든 수치와 그 출처 식")
w("")
w("형식은 `% 매크로 | 출처 식 | 소수 자릿수`이고 다음 줄이 정의입니다. `verify_numbers_v5.py`는")
w("이 식을 쓰지 않고 원자료에서 따로 계산해 대조합니다.")
w("")
w("```tex")
w(open(os.path.join(HERE, "paper", "numbers.tex")).read().rstrip())
w("```")
w("")


# ------------------------------------------------------------------ section 8: 7B
w("## 7. 이 라운드에서 바뀐 것 (요약)")
w("")
w("- **중간 영역을 5스트림 값으로**: 9.47 대 3.04(Δ6.43), 통증 29%·CUSUM 39%, 비우기 5.58±0.56 → 3.89. v7은 2스트림 값을 5개라고 적었다.")
w("- **6층 패치가 돕는 스트림은 5개 중 1개**(v7은 양수 개수 2를 '도움'으로 읽었다).")
w("- **KV4 행을 3시드 값으로**: 0.016±0.005(단일 실행 0.025는 각주에서 제거).")
w("- **게이트 표 SD 최대 0.10**(0.102), **텐서별 활성 증가 1.54낫(2.35 대 0.81)**, **INT3 상처 1.37낫**.")
w("- **모델 간 스피어만을 동점 평균 순위로 재계산**: −0.37/−0.39/−0.08, 0.57/−0.30/−0.31.")
w("- **int8 대 fp32를 27개 팔에서 새로 평가**: 30층 W4 교체 fp32 −0.825 / int8 −0.860, 전 팔 최대 차 0.15낫(표 8).")
w("- **5.6절 held-out 법칙 통계를 표 4 기준으로**: 0.79/8행(옛 0.89/7행은 다른 파일에서 계산된 값).")
w("- 판 이력 문구 13곳 삭제, 끊긴 표 참조를 부록으로, 7B +setpoint 칸을 +0.35 [1.000]으로, 표 3 설명을 원자료 행에 맞춤.")
w("- 본문 8쪽 유지(Conclusion이 8쪽), Overfull 0건, 벡터 그림(`figs/fig_online.pdf`, `figs/fig_ledger.pdf`).")
w("")


w("## 8. 7B 회차 원자료")
w("")
w("`results/v6/01_paper0_heal.json`은 Qwen2.5-7B(fp16, T4 2장) 한 회차의 전문이다. 아래 8.1은 파일을 그대로,")
w("8.2는 사람이 읽는 두 표, 8.3은 실행 로그의 요약 줄, 8.4는 이 원자료로부터의 재계산 감사다.")
w("여기 실린 수치와 `paper/numbers.tex`의 `Seven*` 매크로가 같은지 8.4가 스스로 확인한다.")
w("")
J7 = json.load(open(os.path.join(V6, "01_paper0_heal.json")))
import hashlib
_raw7 = open(os.path.join(V6, "01_paper0_heal.json"), "rb").read()
w("### 8.1 `01_paper0_heal.json` (전문)")
w("")
w(f"sha256 `{hashlib.sha256(_raw7).hexdigest()}`, {len(_raw7)} bytes.")
w("")
w("```json")
w(json.dumps(J7, ensure_ascii=False, indent=1))
w("```")
w("")
w("### 8.2 단계·게이트 표")
w("")
w("| 단계 | CE (Smith) | CE (Alice) | ΔCE (Smith) | run이 저장한 recovery |")
w("|---|---|---|---|---|")
for _r in J7["summary"]["rows"]:
    w("| `{}` | {:.4f} | {:.4f} | {:.4f} | {} |".format(
        _r["stage"], _r["ce_smith"], _r["ce_alice"], _r["dCE_smith"],
        "-" if _r.get("recovery") is None else round(_r["recovery"], 4)))
w("")
w("| gate | CE (Smith) | CE (Alice) | model CE (Smith/Alice) | on_frac | on_alice |")
w("|---|---|---|---|---|---|")
for _g, _v in J7["summary"]["gates"].items():
    w("| `{}` | {:.3f} | {:.3f} | {:.3f}/{:.3f} | {:.3f} | {:.2f} |".format(
        _g, _v["ce_smith"], _v["ce_alice"], _v["ce_m_smith"], _v["ce_m_alice"],
        _v["on_frac"], _v["on_alice"]))
w("")
w("### 8.3 실행 로그의 요약 줄")
w("")
w("```")
_log = os.path.join(V6, "q7b-paper0-heal.log")
_keep = []
for _line in open(_log, errors="ignore"):
    if '"data"' not in _line:
        continue
    try:
        _d = json.loads(_line.rstrip(","))["data"]
    except Exception:
        continue
    if _d.startswith("[") or _d.startswith("  "):
        _keep.append(_d.rstrip())
w("\n".join(_keep[-45:]))
w("```")
w("")
w("### 8.4 감사 — 원자료 → 매크로 → 논문")
w("")
_A = []
_r7s = {r["stage"]: r for r in J7["summary"]["rows"]}
_dmg = _r7s["w4a4"]["ce_smith"] - _r7s["clean"]["ce_smith"]
_pat = _r7s["w4a4.patch"]["ce_smith"] - _r7s["clean"]["ce_smith"]
_ln = _r7s["ln4.patch"]["ce_smith"] - _r7s["clean"]["ce_smith"]
_M6 = {}
for _line in open(os.path.join(HERE, "paper", "numbers.tex")):
    _m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", _line.strip())
    if _m:
        _M6[_m.group(1)] = _m.group(2)


def _chk(label, want, macro):
    got = float(_M6[macro])
    _A.append((label, round(float(want), 4), got, abs(got - float(want)) <= 6e-3))


_chk("W4A4 ΔCE", _dmg, "SevenWfourAfourDce")
_chk("patch 회복률(|Rec|)", abs((_dmg - _pat) / _dmg), "SevenPatchRecAbs")
_chk("정규화 복원 후 패치 회복률(|Rec|)", abs((_dmg - _ln) / _dmg), "SevenLnPatchRecAbs")
_chk("정규화 복원 CE", _r7s["ln4.heal"]["ce_smith"], "SevenLnRestoredCe")
_chk("W4A4 CE(복원 목표)", _r7s["w4a4"]["ce_smith"], "SevenWfourAfourCe")
_chk("정규화 상처", _r7s["ln4"]["ce_smith"] - _r7s["w4a4"]["ce_smith"], "SevenLnWound")
_chk("게이트 천장", J7["w4a4"]["gate"]["ref"]["mu"] + 3 * J7["w4a4"]["gate"]["ref"]["sigma"],
     "SevenGateCeil")
_chk("게이트 없음(Smith)", J7["summary"]["gates"]["none"]["ce_smith"], "SevenGateNoneSmith")
_chk("게이트 없음(Alice)", J7["summary"]["gates"]["none"]["ce_alice"], "SevenGateNoneAlice")
_chk("이득 게이트(Smith)", J7["summary"]["gates"]["benefit"]["ce_smith"], "SevenGateBenefitSmith")
w("| 항목 | 원자료에서 재계산 | `numbers.tex` | 판정 |")
w("|---|---|---|---|")
for _l, _w_, _g_, _ok in _A:
    w(f"| {_l} | {_w_} | {_g_} | {'OK' if _ok else '**불일치**'} |")
w("")
_bad = [a for a in _A if not a[3]]
w(f"대조 **{len(_A)}건**, 불일치 **{len(_bad)}건**. "
  f"게이트 세 행(pain, pain∧benefit, cusum∧benefit)의 on_frac은 원자료에서 "
  f"{J7['summary']['gates']['pain']['on_frac']:.2f}이고 논문은 그 값을 0으로 쓴다"
  f"(패치가 한 번도 적용되지 않았으므로 CE가 모델 자신의 값과 같다).")
w("")

# ------------------------------------------------------------------ section 9: E-A
w("## 9. E-A — 연산자 3종 원자료 ")
w("")
w("세 연산자는 같은 int8 인증서(σ는 fp16)를 쓴다. topk = 논문 식 4(부분공간 교체),")
w("proj = 인증 블록 대체(식 3), white = 건강 활성 화이트닝 기저의 같은 대체.")
w("`out_err_ratio`는 건강 활성에서의 출력공간 오차 비율 tr(E'^T C E')/tr(E^T C E),")
w("`identity_maxrel`은 ‖W'-W‖와 ‖E‖√(1-in_topk)의 최대 상대차다.")
w("")
for _f in ("ea_pairs9_distilgpt2", "ea_pairs9_gpt2", "ea_pairs9_smollm2",
           "ea_ledger84_distilgpt2", "ea_heldout12_distilgpt2", "ea_table1_distilgpt2"):
    _p = os.path.join(V7DIR, _f + ".json")
    if not os.path.exists(_p):
        continue
    _raw = open(_p, "rb").read()
    w(f"### 9.{_f}")
    w("")
    w(f"`results/v7/{_f}.json`, {len(_raw)} bytes.")
    w("")
    w("```json")
    w(json.dumps(json.loads(_raw), ensure_ascii=False, indent=1))
    w("```")
    w("")

# ------------------------------------------------------------------ section 10: E-C
_p = os.path.join(V7DIR, "ec_stats.json")
if os.path.exists(_p):
    w("## 10. E-C — 20스트림 표류 검정")
    w("")
    w("`results/v7/ec_cat20.json`(스트림 20개 × 암)에서 계산한 요약. 스트림 0-4는 v6의 다섯 스트림과 같은 사양이다.")
    w("")
    w("```json")
    w(json.dumps(json.load(open(_p)), ensure_ascii=False, indent=1))
    w("```")
    w("")
    w("원자료 전체(20스트림 × 4암의 모든 청크 행)는 `results/v7/ec_cat20.json`에 있다.")
    w("")


# ------------------------------------------------------------------ section 11: v8 raw
w("## 11. v8에서 새로·다시 계산한 원자료")
w("")
w("### 11.1 중간 영역 5스트림 — 청크 행 전문")
w("")
w("가중치만 INT4 + 정규화 이득 2배(W4 + LN×2)를 주입한 스트림 5개입니다. v7은 이 중 2개(스트림 0·1)만")
w("읽은 값을 5개라고 적었습니다. 원자료는 `results/v3/E21_distilgpt2_mid_s0.json`(스트림 0),")
w("`..._s1.json`(스트림 0·1), `results/v5/mid_s2.json`·`mid_s3.json`·`mid_s4.json`(스트림 2·3·4)에")
w("나뉘어 있습니다. 스트림 0·1은 두 파일에 중복이 있으므로 스트림 번호로 한 번만 싣습니다.")
w("")
w("```jsonl")
_mid_seen = set()
_n11 = 0
for _p in (os.path.join(V3, "E21_distilgpt2_mid_s0.json"), os.path.join(V3, "E21_distilgpt2_mid_s1.json"),
           os.path.join(V5, "mid_s2.json"), os.path.join(V5, "mid_s3.json"), os.path.join(V5, "mid_s4.json")):
    _d = json.load(open(_p))
    _f = os.path.basename(_p)
    for _arm in sorted(_d["arms"]):
        for _r in _d["arms"][_arm]:
            if (_r["stream"], _arm, _f) in _mid_seen:
                continue
            _mid_seen.add((_r["stream"], _arm, _f))
            for _x in _r["rows"]:
                _y = dict(_x)
                _y["s"] = _r["stream"]
                _y["a"] = _arm
                _y["_file"] = _f
                w(js(_y))
                _n11 += 1
w("```")
w("")
w(f"중간 영역 청크 행 **{_n11}행**.")
w("")
w("| 스트림 | 암 | damaged CE | last8 | on_frac | 출처 |")
w("|---|---|---|---|---|---|")
_mid_seen = set()
for _p in (os.path.join(V3, "E21_distilgpt2_mid_s0.json"), os.path.join(V3, "E21_distilgpt2_mid_s1.json"),
           os.path.join(V5, "mid_s2.json"), os.path.join(V5, "mid_s3.json"), os.path.join(V5, "mid_s4.json")):
    _d = json.load(open(_p))
    _f = os.path.basename(_p)
    for _arm in sorted(_d["arms"]):
        for _r in _d["arms"][_arm]:
            if (_r["stream"], _arm) in _mid_seen:
                continue
            _mid_seen.add((_r["stream"], _arm))
            _s = _r["summary"]
            w("| {} | `{}` | {} | {} | {} | {} |".format(
                _r["stream"], _arm,
                "-" if _s.get("damaged") is None else round(_s["damaged"], 3),
                "-" if _s.get("last8") is None else round(_s["last8"], 3),
                round(_s.get("on_frac") or 0, 3), _f))
w("")

w("### 11.2 20스트림 표류 검정 — 청크 행 전문 (`ec_cat20`)")
w("")
w("v7 번들에는 요약(`ec_stats.json`)만 있어서 검토가 원자료 행을 확인할 수 없었습니다. 여기에는 20스트림 × 9암의")
w("모든 청크 행을 싣습니다. 암 이름은 `healthy`, `healthy_nocache`, `raw`, `raw_flush`, `raw_nocache`,")
w("`heal`, `heal_flush`, `cusum`, `cusum_flush`입니다(`heal*`·`cusum*`은 스트림 0-4만).")
w("")
w("```jsonl")
_ec = json.load(open(os.path.join(V7DIR, "ec_cat20.json")))
_n112 = 0
for _arm in sorted(_ec["arms"]):
    for _r in _ec["arms"][_arm]:
        for _x in _r["rows"]:
            _y = dict(_x)
            _y["s"] = _r["stream"]
            _y["a"] = _arm
            w(js(_y))
            _n112 += 1
w("```")
w("")
w(f"`ec_cat20` 청크 행 **{_n112}행**.")
w("")

w("### 11.3 int8 대 fp32 — 27개 팔 (v8 신규 평가, v9에서 CE 차이 추가)")
w("")
w("같은 인증서를 int8(벡터별 스케일)과 fp32로 저장하고, 연산자 3종 × 손상 3종 × 모델 3종의 모든 팔을")
w("실제로 순전파해 CE를 다시 쟀습니다(`v8_fp32_ops.py`). 30층 W4 교체가 fp32 −0.825 / int8 −0.860으로,")
w("검토가 인용한 값과 같습니다. 표 8이 이 파일들입니다. v9는 여기에 CE 차이를 붙였습니다 —")
w("회복률 차이는 최대 \\CertDiffAllMax(0.15)이고, 같은 27개 팔의 CE 차이는 최대 \\CertDCEMax(0.18낫)입니다.")
w("")
w("```json")
for _m in ("distilgpt2", "gpt2", "smollm2"):
    _p = os.path.join(RES, "v8", f"ea_fp32_vs_int8_{_m}.json")
    if os.path.exists(_p):
        w(js({"_file": os.path.basename(_p), "data": json.load(open(_p))}))
w("```")
w("")

# ------------------------------------------------------------------ section 12: the sources
w("## 12. 원본 소스 — `paper_v9.tex`, 생성기, 검사기, 표")
w("")
w("검토가 \"`paper_v7.tex` 원본을 번들에 넣어 달라\"고 했으므로, 이번에는 조판 원본과 생성·검사 코드를")
w("그대로 싣습니다. 논문의 수치는 모두 `paper/numbers.tex`의 매크로이고, 이 파일들로 다시 만들 수 있습니다.")
w("")
for _f, _lang in (("paper/paper_v9.tex", "tex"), ("paper/numbers.tex", "tex"),
                  ("paper/tab_ops.tex", "tex"), ("paper/tab_heldout.tex", "tex"),
                  ("paper/tab_cert.tex", "tex"), ("make_assets_v9.py", "python"),
                  ("verify_numbers_v9.py", "python"), ("v8_fp32_ops.py", "python"),
                  ("make_ko_v9.py", "python")):
    _p = os.path.join(HERE, _f)
    if not os.path.exists(_p):
        continue
    w(f"### 12.{_f}")
    w("")
    w(f"`{_f}`, {os.path.getsize(_p)} bytes.")
    w("")
    w(f"```{_lang}")
    w(open(_p, encoding="utf-8").read().rstrip())
    w("```")
    w("")

w("## 13. 이번 라운드의 판정 요약")
w("")
w("| 검토 항목 | 검토 주장 | 원자료 재계산 | 판정 |")
w("|---|---|---|---|")
w("| E04 중간 영역 | 5스트림 6.43낫, 29%/39%, 5.58±0.56 | 같음(원자료는 5개 스트림 파일에 흩어져 있었음) | 채택 |")
w("| E05 6층 패치 | 5개 중 1개 스트림에서 도움 | 같음(양수 개수를 센 것이 오류) | 채택 |")
w("| E06 건강 기준선 | −0.12±0.65 | 같음(20스트림) | 채택 |")
w("| E09 KV4 | 0.016±0.005 | 0.0164±0.0047 | 채택 |")
w("| E10 게이트 SD | 최대 0.102 | 같음(건강 pain/alice 셀) | 채택 |")
w("| E13 순위상관 | −0.37/−0.39/−0.08, 0.57/−0.30/−0.31 | 같음(동점 평균 순위) | 채택 |")
w("| E14 int8 vs fp32 | 30층 W4 −0.825 → −0.860 | 같음. 다만 \"모든 연산자 0.002 미만\"은 거짓이고 전 팔 최대 회복률 차는 0.15, CE 차는 0.18낫 | 채택·확장 |")
w("| E17 7B setpoint | +0.35 [1.000] | 같음 | 채택 |")
w("| E19 0.646 | 걷어내는 몫 | 같음 | 채택 |")
w("| E21 실제형 상처 | 12·30층은 잡음 밖 | 같음(0.77/0.66 > σ0.57) | 채택 |")
w("| 5.8 held-out 법칙 | (검토는 확인 못 함) | 표 4 기준 0.79/8행(옛 값 0.89/7행은 다른 파일) | 새로 고침 |")
w("| 7B 원장 | (검토는 확인 못 함) | 원자료에 fp32 회복률이 없어 재측정 불가, 원인 서술만 수정 | 부분 |")
w("")

open(OUT, "w").write("\n".join(L) + "\n")
print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB")
print("audit combos", len(AUD), "mismatch", len(missing), "rows", sum(a[1] for a in AUD))
for a in missing[:10]:
    print("  MISS", a)
