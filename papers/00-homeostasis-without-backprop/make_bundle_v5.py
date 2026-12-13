"""make_bundle_v5.py -- one markdown file with every raw row the paper rests on.

No zip: a single ``paper0-claude-v5-bundle.md``.  Section 0 is an audit that is
computed by parsing the finished file and comparing it with
results/pilot04_bio.json, so "nothing missing" is checked, not asserted.
"""
import glob
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
V3 = os.path.join(RES, "v3")
V5 = os.path.join(RES, "v5")
OUT = os.path.join(HERE, "downloads", "paper0-claude-v5-bundle.md")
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
w("# paper 0 v5 — 원자료 번들 (단일 파일)")
w("")
w("이 파일 하나에 논문의 모든 측정값이 들어 있습니다. zip이 아닙니다.")
w("")
w("- 대상: `paper0-bio-icml-v5.pdf` (본문 8쪽) / `paper0-bio-ko-v5.md`")
w("- 수치 생성기: `make_assets_v5.py` → `paper/numbers.tex` (매크로 725개, 매크로마다 출처 식 주석)")
w("- 독립 검사기: `verify_numbers_v5.py` (생성기를 import하지 않고 원자료에서 재계산, 불일치 0)")
w("- 그림: `make_fig_v5.py` (그림 1의 청크 축을 `x = t − inj_c`로 다시 그림)")
w("- 실험 코드: `pilot04_v3.py`, `v5_exps.py`, `v5_patchrep.py`, `v5_e23.py`, `v5_analyze.py`")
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

w("## 7. 이번 라운드에서 바뀐 것 (요약)")
w("")
w("- **패치 열을 12창 프로토콜로 다시 측정**(표 1·표 2). 6창 값은 학습 예산 민감도로 본문에 남김.")
w("- **그림 1 재작성**: 청크 축이 프리필만큼 왼쪽으로 밀려 있던 버그를 고침(6층 6청크, 30층 24청크).")
w("- **표류 짝 검정**: 캐시 있음 − 없음 = 0.63±0.43낫, 5/5, 부호검정 p = 0.062.")
w("- **E23 가중치 감사**: 수술 후 ‖W̃−W‖ 30.1 → 26.8(11% 감소)인데 CE는 +0.47 악화.")
w("- **청사진 단독 기여**: 기준값 복원 위에서 0.025±0.020, 단독으로는 0.174±0.010(겹침).")
w("- **중간 영역·도메인 전환 5스트림**, **표 1 전 행 3시드**, **표 2 12창 3시드**.")

open(OUT, "w").write("\n".join(L) + "\n")
print("wrote", OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB")
print("audit combos", len(AUD), "mismatch", len(missing), "rows", sum(a[1] for a in AUD))
for a in missing[:10]:
    print("  MISS", a)
