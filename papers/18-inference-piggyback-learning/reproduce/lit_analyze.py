#!/usr/bin/env python3
"""IP-ZTL 수집 문헌 정량 분석.

입력: literature_2000.json
출력: lit_analysis.json, lit_gap_candidates.md, lit_stats.md

① 축별 분포·연도 추세(2021~2026) ② 상위 인용/최신 핵심 논문
③ 교집합 공백 정량 스캔: (A) 역전파 0회  (B) 정상 추론 1회 무임승차
   (C) 헤드융합 온라인 손실/0-DRAM 재읽기  (D) 인터어라이벌 열 게이트
"""
import collections
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "literature_2000.json")
OUT_JSON = os.path.join(HERE, "lit_analysis.json")
OUT_CAND = os.path.join(HERE, "lit_gap_candidates.md")
OUT_STATS = os.path.join(HERE, "lit_stats.md")

AXIS_NAMES = {
    1: "Zeroth-order / forward-only fine-tuning",
    2: "On-device / edge fine-tuning & LoRA memory",
    3: "Mobile SoC thermal / RC model / DRAM energy",
    4: "Test-time / continual adaptation (TTA)",
    5: "Fused cross-entropy / online log-sum-exp / kernel fusion",
    6: "Inference-time adaptation / hidden-state reuse / speculative draft",
}


# --------------------------------------------------------- 관련성 필터
# 검색 API의 AND 매칭은 'fusion'(이미지 융합), 'mobile'(정신건강 앱) 같은
# 동형이의어를 끌고 온다. 축별 핵심 어휘가 제목/초록에 실제로 있는 것만 남긴다.
def t(x):
    return ((x.get("title") or "") + " " + (x.get("abstract") or "")).lower()


REL_RULES = {
    1: (r"zeroth[- ]order|0th[- ]order|gradient[- ]free|derivative[- ]free|"
        r"forward[- ]only|spsa|simultaneous perturbation|evolutionary strateg|"
        r"evolution strateg|black[- ]box optimi|mezo|\bzo[- ]",
        r"train|fine[- ]tun|adapt|optimi[sz]|learn|update|language model|neural"),
    2: (r"on[- ]device|edge device|edge server|mobile device|smartphone|mobile phone|"
        r"embedded|resource[- ]constrained|loRA|low[- ]rank adaptation|peft|"
        r"parameter[- ]efficient|memory footprint|quantiz",
        r"train|fine[- ]tun|adapt|infer|model|llm|transformer|memory|efficien|latency|energy"),
    3: (r"thermal throttl|thermal management|thermal model|thermal budget|thermal headroom|"
        r"thermal envelope|thermal-aware|temperature-aware|\bdvfs\b|dynamic voltage|skin temperature|"
        r"\brc thermal\b|thermal network|thermal gradient|on-chip temperature|"
        r"dram energy|dram bandwidth|memory wall|off-chip memory|energy per access|picojoule",
        r"\bsoc\b|system[- ]on[- ]chip|\bchip\b|processor|\bcpu\b|\bgpu\b|\bnpu\b|mobile device|"
        r"smartphone|mobile platform|tablet|laptop|thermal throttl|\bdvfs\b|dram|package|accelerator"),
    4: (r"test[- ]time|test time|continual adaptation|online adaptation|source[- ]free",
        r"adapt|domain|shift|train|generaliz|robust"),
    5: (r"fused cross[- ]entropy|fused linear|cross[- ]entropy kernel|cross[- ]entropy fusion|"
        r"log[- ]sum[- ]exp|online softmax|softmax fusion|fused softmax|flashattention|"
        r"kernel fusion|operator fusion|fused kernel|loss kernel|flash attention|"
        r"softmax (kernel|reduction|approximation)|streaming softmax|tiled softmax",
        r"memory|kernel|\bgpu\b|efficien|numerical|bandwidth|dram|latency|throughput|attention|loss"),
    6: (r"inference[- ]time|inference time|hidden state|hidden[- ]state|activation|"
        r"kv[- ]cache|speculative decod|draft model|reuse",
        r"reuse|adapt|cache|efficien|accelerat|decod|intervention|serving|latency"),
}


REL_NEG = {
    # 생체·의료 온도 논문(웨어러블 건강 모니터링)은 SoC 열 관리가 아니다
    3: re.compile(r"\bpatients?\b|clinical|diabet|mental disorder|depress|anxiety|emotion recognition|"
                  r"\bstress\b|cattle|frostbite|\becg\b|\beeg\b|sweat|biomarker|wound|"
                  r"prosthes|pregnan|pain relief|\bmri\b|ultrasound imaging|air quality|e-nose|"
                  r"facial recognition|face mask|biosensor|temperature sensor|thermography"),
}


def relevant(p, axis):
    s = t(p)
    pos, ctx = REL_RULES[axis]
    if axis in REL_NEG and REL_NEG[axis].search(s):
        return False
    return bool(re.search(pos, s)) and bool(re.search(ctx, s))


# ------------------------------------------------------ 조건 판정 규칙
# (A) 역전파 0회: 순전파만으로 파라미터를 학습/적응
A_PAT = re.compile(
    r"zeroth[- ]order|zeroth order|0th[- ]order|gradient[- ]free|derivative[- ]free|"
    r"forward[- ]only|forward only|spsa|simultaneous perturbation|"
    r"evolutionary strateg|evolution strateg|black[- ]box optimi|\bmezo\b")
A_CTX = re.compile(r"fine[- ]tun|train|adapt|optimi[sz]|update|learning|language model|neural network")
A_NEG = re.compile(r"adversarial attack|black[- ]box attack|query[- ]based attack|membership inference")

# (B) 정상 추론 1회 무임승차. 두 층위로 나눈다.
#  B_strict: 서번 순전파를 그대로 학습에 재사용(별도 학습 순전파 없음)
#  B_broad : 추론 중 학습(TTT 등, 별도 순전파 여부 불명)
B_STRICT = re.compile(
    r"(without|no|avoid(s|ing)?|free of)[^.]{0,80}(additional|extra|separate|second)[^.]{0,40}"
    r"(forward|inference pass|pass|propagation|compute)|"
    r"(single|one|same|that same)[^.]{0,40}(forward pass|inference pass)[^.]{0,100}"
    r"(train|adapt|learn|gradient|update|loss)|"
    r"piggyback|free[- ]ride|parasitic|"
    r"(train|adapt|learn|update)[^.]{0,60}(during|while|inside)[^.]{0,30}"
    r"(inference|serving|decoding|the user's request)|"
    r"(reuse|reusing|reuses)[^.]{0,60}(activation|hidden state|hidden-state|kv cache|intermediate)"
    r"[^.]{0,60}(train|gradient|loss|update|adapt)|"
    r"(zero|no)[ -](extra|additional) (compute|cost|forward|training)")
B_BROAD = re.compile(
    r"(inference|serving)[ -]time (training|learning|gradient|update)|"
    r"(train|adapt|learn)[^.]{0,40}(at (test|inference) time|during inference)")
B_CTX = re.compile(r"train|adapt|learn|update|fine[- ]tun|gradient|loss")

# (C) 헤드 융합 온라인 손실 / 0-DRAM 재읽기
C_PAT = re.compile(
    r"fused (linear )?cross[- ]entropy|fused cross[- ]entropy|"
    r"cross[- ]entropy (kernel )?fusion|fused softmax|online softmax|"
    r"online log[- ]sum[- ]exp|streaming (softmax|log[- ]sum[- ]exp)|"
    r"avoid(s|ing)? (materializ|storing|writing)|never materializ|"
    r"without materializ|no materializ|"
    r"chunked cross[- ]entropy|memory[- ]efficient cross[- ]entropy|"
    r"fused (loss|classifier|head)|fusion of (the )?(softmax|cross[- ]entropy|loss)")
C_CTX = re.compile(r"logit|softmax|cross[- ]entropy|loss|head|classifier|attention|kernel")
# C 헤드 특이: 어휘 헤드의 로짓을 DRAM에 쓰지 않고 융합
C_HEAD = re.compile(
    r"(vocab|vocabulary|output head|lm head|classifier head)[^.]{0,80}(fus|memory|materializ|bandwidth)|"
    r"(fus|memory)[^.]{0,60}(vocab|vocabulary|logit)|"
    r"logits?[^.]{0,60}(never|without|avoid)[^.]{0,30}(materializ|written|stored|re-?read)|"
    r"fused linear (cross[- ]entropy|layer)")

# (D) 인터어라이벌 열 게이트 / 피부온도 제어
D_PAT = re.compile(
    r"thermal (budget|headroom|envelope|constraint|throttl)|"
    r"skin temperature|temperature[- ]aware|thermal[- ]aware|"
    r"thermal management|thermal throttl|dvfs|dynamic voltage|"
    r"thermal model|rc thermal|thermal schedul|heat dissipation|"
    r"temperature[- ]constrained|thermal[- ]constrained")
D_CTX_LEARN = re.compile(r"train|adapt|learn|infer|schedul|workload|compute|device|chip|mobile|soc")
# 엄격 D: 학습/적응 스케줄을 열 예산에 종속
D_STRICT = re.compile(
    r"thermal[- ]aware (train|adapt|learning|schedul)|temperature[- ]aware (train|schedul)|"
    r"thermal[- ]constrained (train|learn)|temperature[- ]constrained (train|learn)|"
    r"gate[ds]? (by|on) (the )?thermal|thermal (gate|gating)|"
    r"(thermal budget|thermal headroom|thermal envelope)[^.]{0,80}(train|learn|infer|schedul)")
D_COMPUTE = re.compile(
    r"\bsoc\b|system[- ]on[- ]chip|\bchip\b|processor|\bcpu\b|\bgpu\b|\bnpu\b|\bdram\b|"
    r"smartphone|mobile device|mobile platform|thermal throttl|\bdvfs\b|thermal model|"
    r"heatsink|package|\bdie\b|baseband|modem|workload|inference")


def flags(p):
    s = t(p)
    a = bool(A_PAT.search(s)) and bool(A_CTX.search(s)) and not bool(A_NEG.search(s))
    b_strict = bool(B_STRICT.search(s)) and bool(B_CTX.search(s))
    b_broad = b_strict or (bool(B_BROAD.search(s)) and bool(B_CTX.search(s)))
    c = bool(C_PAT.search(s)) and bool(C_CTX.search(s))
    c_head = bool(C_HEAD.search(s))
    d_broad = bool(D_PAT.search(s)) and bool(D_CTX_LEARN.search(s))
    d_strict = bool(D_STRICT.search(s)) and bool(D_COMPUTE.search(s))
    return a, b_strict, b_broad, c, c_head, d_broad, d_strict


def yr(p):
    return p.get("year") or 0


def main():
    d = json.load(open(SRC))
    papers = d["papers"]

    # ---------------- 1) 관련성 필터
    core, dropped = [], []
    for p in papers:
        ok = any(relevant(p, ax) for ax in (p.get("axes") or [p.get("axis_primary")]))
        (core if ok else dropped).append(p)
    print(f"raw unique={len(papers)} core={len(core)} dropped={len(dropped)}")

    # 축 라벨: 관련성 통과한 축만 남긴다
    for p in core:
        axes = [ax for ax in (p.get("axes") or []) if relevant(p, ax)]
        p["axes_rel"] = axes
        p["axis_primary_rel"] = axes[0] if axes else p.get("axis_primary")
        p["n_axes_rel"] = len(set(axes))

    # ---------------- 2) 분포·추세
    by_axis = collections.defaultdict(list)
    for p in core:
        for ax in set(p["axes_rel"]):
            by_axis[ax].append(p)

    axis_stats = {}
    for ax in sorted(AXIS_NAMES):
        sub = by_axis.get(ax, [])
        yc = collections.Counter(yr(p) for p in sub)
        axis_stats[str(ax)] = {
            "name": AXIS_NAMES[ax],
            "n": len(sub),
            "median_year": sorted(yr(p) for p in sub)[len(sub) // 2] if sub else None,
            "by_year": {str(y): yc.get(y, 0) for y in range(2021, 2027)},
            "total_citations": sum((p.get("cites") or 0) for p in sub),
        }

    year_all = collections.Counter(yr(p) for p in core)
    trend = {str(y): year_all.get(y, 0) for y in range(2019, 2027)}

    # ---------------- 3) 핵심 논문
    def key(rec):
        return (-(rec.get("cites") or 0), -(rec.get("year") or 0))

    def slim(p, rank=None):
        o = {
            "title": p["title"], "year": p.get("year"), "authors": p.get("authors", [])[:4],
            "venue": p.get("venue"), "cites": p.get("cites"), "doi": p.get("doi"),
            "url": p.get("url"), "arxiv_id": p.get("arxiv_id"),
            "axes": sorted(set(p.get("axes_rel") or [])),
        }
        if rank is not None:
            o["rank"] = rank
        return o

    top_cited = {}
    recent = {}
    for ax in sorted(AXIS_NAMES):
        sub = sorted(by_axis.get(ax, []), key=key)
        top_cited[str(ax)] = [slim(p, i + 1) for i, p in enumerate(sub[:20])]
        rec = [p for p in sub if yr(p) >= 2025 and (p.get("cites") or 0) >= 3]
        recent[str(ax)] = [slim(p, i + 1) for i, p in enumerate(sorted(rec, key=key)[:15])]

    # ---------------- 4) 공백 스캔
    A = B = Bb = C = Ch = Db = Ds = 0
    combos = collections.Counter()
    combos_broad = collections.Counter()
    hits = []
    hits_broad = []
    for p in core:
        a, bs, bb, c, ch, db, ds = flags(p)
        p["gap"] = {"A": a, "B_strict": bs, "B_broad": bb, "C": c, "C_head": ch,
                    "D_broad": db, "D_strict": ds}
        A += a; B += bs; Bb += bb; C += c; Ch += ch; Db += db; Ds += ds
        on = [k for k, v in (("A", a), ("B", bs), ("C", c), ("D", ds)) if v]
        combos[tuple(sorted(on))] += 1
        if len(on) >= 2:
            hits.append((p, on))
        onb = [k for k, v in (("A", a), ("B", bb), ("C", c), ("D", ds)) if v]
        combos_broad[tuple(sorted(onb))] += 1
        if len(onb) >= 3:
            hits_broad.append((p, onb))

    # 조건 조합 표 (A,B,C,D_strict)
    from itertools import combinations
    combo_table = {}
    labels = ["A", "B", "C", "D"]
    for r in range(0, 5):
        for combo in combinations(labels, r):
            combo_table["+".join(combo) if combo else "none"] = combos.get(tuple(sorted(combo)), 0)
    combo_table_broad = {}
    for r in range(0, 5):
        for combo in combinations(labels, r):
            combo_table_broad["+".join(combo) if combo else "none"] = combos_broad.get(tuple(sorted(combo)), 0)

    # ---------------- 5) 후보 목록 파일
    hits.sort(key=lambda x: (-len(x[1]), -(x[0].get("cites") or 0)))
    with open(OUT_CAND, "w") as f:
        f.write("# 공백 스캔 후보 논문(2개 이상 조건 동시 충족)\n\n")
        f.write(f"전체 코어 {len(core)}편 중 {len(hits)}편. 아래는 수작업 검증 대상.\n\n")
        for p, on in hits:
            f.write(f"## [{'/'.join(on)}] {p['title']}\n")
            f.write(f"- 연도: {p.get('year')} | 인용: {p.get('cites')} | 학회/저널: {p.get('venue')} | "
                    f"DOI: {p.get('doi')} | {p.get('url')}\n")
            f.write(f"- 저자: {', '.join(p.get('authors', [])[:6])}\n")
            f.write(f"- 축: {p.get('axes_rel')}\n")
            ab = (p.get("abstract") or "").replace("\n", " ")
            f.write(f"- 초록: {ab[:1200]}\n\n")

    # ---------------- 6) 통계 마크다운
    with open(OUT_STATS, "w") as f:
        f.write("# 수집·분석 통계\n\n")
        f.write(f"- 원수집 고유 논문: {len(papers):,}편\n")
        f.write(f"- 관련성 검증 코어: {len(core):,}편 (동형이의어 등 탈락 {len(dropped):,}편)\n")
        f.write(f"- OpenAlex/arXiv 원본 레코드: {d['n_raw']:,}\n\n")
        f.write("## 축별 분포\n\n| 축 | 논문 수 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |\n|---|---|---|---|---|---|---|---|\n")
        for ax in sorted(AXIS_NAMES):
            s = axis_stats[str(ax)]
            f.write(f"| {ax}. {s['name']} | {s['n']:,} | " +
                    " | ".join(str(s["by_year"][str(y)]) for y in range(2021, 2027)) + " |\n")
        f.write(f"\n## 연도별 전체\n\n| 연도 | 편수 |\n|---|---|\n")
        for y in range(2019, 2027):
            f.write(f"| {y} | {trend[str(y)]:,} |\n")
        f.write("\n## 공백 조건 조합\n\n| 조합 | 논문 수 |\n|---|---|\n")
        for k, v in combo_table.items():
            f.write(f"| {k} | {v:,} |\n")

    out = {
        "generated_at": d["generated_at"],
        "n_raw_records": d["n_raw"],
        "n_unique_raw": len(papers),
        "n_core_relevance_vetted": len(core),
        "n_dropped_irrelevant": len(dropped),
        "axis_stats": axis_stats,
        "year_trend": trend,
        "top_cited": top_cited,
        "recent_2025_2026": recent,
        "gap_scan": {
            "definitions": {
                "A": "역전파 0회(순전파만으로 학습·적응: ZO/forward-only/SPSA/진화전략)",
                "B": "정상 추론 1회를 학습에 무임승차(별도 학습 순전파 없음)",
                "C": "헤드 융합 온라인 손실·로짓 0-DRAM 재읽기(log-sum-exp/online softmax/fused CE)",
                "D": "인터어라이벌 열 게이트·피부온도/열 예산 제어(학습 스케줄을 열에 종속)",
            },
            "single": {"A": A, "B_strict": B, "B_broad": Bb, "C": C, "C_head": Ch,
                       "D_strict": Ds, "D_broad": Db},
            "combo_table_strict": combo_table,
            "combo_table_broad": combo_table_broad,
            "n_multi_condition_strict": len(hits),
            "n_triple_or_more_broad": len(hits_broad),
            "multi_condition_candidates": [
                {"title": p["title"], "year": p.get("year"), "cites": p.get("cites"),
                 "venue": p.get("venue"), "doi": p.get("doi"), "url": p.get("url"),
                 "authors": p.get("authors", [])[:6], "conditions": on,
                 "abstract": (p.get("abstract") or "")[:1500]}
                for p, on in hits],
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------------- 7) 검증용 CSV
    with open(os.path.join(HERE, "literature_core.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "cites", "title", "venue", "doi", "axes", "A", "B_strict", "B_broad",
                    "C", "C_head", "D_strict", "D_broad", "authors", "url"])
        for p in sorted(core, key=lambda r: (-(r.get("year") or 0), -(r.get("cites") or 0))):
            g = p["gap"]
            w.writerow([p.get("year"), p.get("cites"), p["title"], p.get("venue"), p.get("doi"),
                        "|".join(str(x) for x in p.get("axes_rel") or []),
                        int(g["A"]), int(g["B_strict"]), int(g["B_broad"]), int(g["C"]),
                        int(g["C_head"]), int(g["D_strict"]), int(g["D_broad"]),
                        "; ".join(p.get("authors", [])[:4]), p.get("url")])
    print("A,B_strict,B_broad,C,C_head,D_strict,D_broad:", A, B, Bb, C, Ch, Ds, Db)
    print("multi-condition hits:", len(hits), "| broad triple+:", len(hits_broad))
    print("combo:", dict(combo_table))
    print("->", OUT_JSON, OUT_CAND, OUT_STATS)


if __name__ == "__main__":
    main()
