# JAIR 투고본 v8 (40쪽)

*Inference-Piggybacked Adaptation with Fused Head Streaming* — Taehyeok Heo, 2026-12-17 (v8)

📄 [`paper18-jair-v8.pdf`](paper18-jair-v8.pdf) · [`paper18-jair-v8.tex`](paper18-jair-v8.tex) · [`references.bib`](references.bib) · [`verify_numbers.py`](verify_numbers.py)

JAIR 공식 양식(`jair.cls` + `acmart.cls`, Author Kit)으로 조판한 투고본입니다. v2는 48쪽, v3는 25쪽, v4는 25쪽, v5는 27쪽, v6는 34쪽, v7은 35쪽, v8은 **40쪽**.

## v8에서 달라진 것

1. **행렬 읽기(Proposition 5).** 순방향 유령이 헤드에 밀어 넣는 $2k$개 행을 스칼라 $k$개로 줄이지 않고 행렬로 읽으면, 같은 헤드 비용에서 코사인이 커지고 분산이 줄어듭니다. LLM 토이 0.866 → 0.871(정확 기울기와 동률), distilgpt2 평가 −0.28 → −0.44 낫(정확 −0.45), Qwen2.5-0.5B −0.017 → −0.056(정확 −0.106)입니다.
2. **파일 분할 distilgpt2 실행.** 학습 5개·평가 3개 모듈을 파일 단위로 겹치지 않게 다시 나눠 7시드로 재실행했습니다.
3. **비용 경계(Corollary 3).** $T<2kd/(d-2k)$ 구간에서는 정확 기울기가 어떤 순방향 전용 추정기보다도 저렴합니다.
4. **숫자 감사 147건(147 passed, 0 failed, 0 unresolved).**

## v7에서 달라진 것

## 이번(v7)에서 달라진 것

1. **삼성 Galaxy S26 실기기 실측 추가.** 논문의 세 커널(`fused_bench.c`, `jvp_bench.c`)을 안드로이드 앱(`paper18-s26-bench`, 같은 커널을 JNI로 호출)으로 묶어 `SM-S942N`(Exynos `s5e9965`, Android 17, arm64-v8a)에서 **3회** 측정했습니다. 세 형상 × 세 커널의 중앙값·배율, 9초 지속 부하에서의 전력·스텝당 에너지, 배터리 온도·스로틀 지표를 §5.7 표 8과 산문에, 조건은 부록 B에 넣었습니다.
   - 두점 유령 6.34–6.98× 대비 순방향 유령 1.34–2.05×(x86에서는 2.55× 대 1.28×)
   - 헤드 한 번의 추론 **0.73–0.76 J**, 두점 학습 스텝 **4.92–4.98 J**, 순방향 스텝 **1.71–1.72 J**(스마트폰 전체 배터리 전류×전압, 유휴 평균 차감 기준 생값/순값 모두 기재)
   - 3런 모두 스로틀 없음(0.995–1.001), 배터리 29.4→33.1 °C
   - 한계 절 4번을 "기기 측정 없음"에서 "CPU 코어 하나·NPU 없음·외부 계량기 없음"으로 다시 씀
2. **인용 키 9개 복구.** `nesterov2017`, `duchi2015`, `sanh2019`, `radford2019`, `qwen2024`, `xu2024fwdllm`, `chen2025lozo`, `song2025mebp`, `geyko2026`을 bib에 추가해 본문에 `[chen2025lozo]`처럼 날것으로 찍히던 14곳을 없앴습니다. LOZO+ 권·쪽, TIDE를 arXiv 프리프린트로, EMNLP Industry 쪽수·DOI도 함께 정리했습니다.
3. **7B 수치를 시드별로 정정.** P2 최종 CE는 평균 1.1973이 아니라 시드별 **1.2007 / 1.1939**(+0.0063, −0.0005)이고, 표 7의 "Best CE" 열은 시드 0·1을 따로 적습니다(1.1940(20)/1.1967(40), 1.1922(80)/1.1914(200)). 20스텝 체크포인트 일치도는 P2 **4×10⁻⁴**, P1 **1.0×10⁻³**으로 실제 최대차를 적었고, P2 궤적 최대 이탈도 0.0063 nats로 고쳤습니다.
4. **표현 범위 정정.** JVP–두점 짝지은 차(−0.00004, 확산은 10⁻¹⁶ 미만), 같은 유령 행 비교(밀집/랭크-1 구분), "200요청에서 97%"(정확도 기준/이득 기준 병기), 42 °C 문턱(LLM 한정), 코사인 6회 평균(생성 4도메인 한정), "단조 증가"→"작은 굴곡과 함께 상승", fp64 비교 문장 삭제, SPSA 1시드 명시.
5. **버전 이력 문구 중립화.** "earlier versions", "v5 sentence was half right", "this revision's main change" 같은 문장을 지우고, 가드 v1–v6은 "가드 설계 라벨"로만 정의했습니다.
6. **명제 4의 위치 명시(§2.5).** "새 추정기가 아니라 Baydin et al.(2022)의 forward gradient를 소켓·랭크-1로 제한한 것이고, 새로운 것은 서빙 헤드 패스 안에서 계산하는 위치"라는 문단을 넣었습니다.

## 빌드

```sh
PATH=<biber 2.17>:$PATH tectonic -X compile paper18-jair-v7.tex   # jair.cls, acmart.cls, biblatex 3.17 + biber 2.17
```

컴파일 오류 0, Overfull 0, Underfull 0, 미정의 참조·인용 0(`??` 0개, bib 없는 날것 키 0개). 결과 **35쪽**. `python3 verify_numbers.py` → **140 checks, 0 fail, 0 unresolved** (S26 3런 원자료 `reproduce/review/s26_real_device_3runs.json` 포함).

## v6에서 달라진 것 (요약)

- 7B 재실행: 240개 고유 창(P2) vs 48창 복원추출(P1), 학습률은 개발 분할에서만 → §5.10·표 7·표 9.
- JVP(forward-mode) 유령: Proposition 4, 표 2·3의 JVP 행, §5.7 커널 측정.
- 서빙 기준 오버헤드 표, 코사인 법칙(Proposition 2′ + 표), distilgpt2 회계 84%/243%, 선행연구 9건.

## v5에서 달라진 것 (JAIR 재현성 체크리스트)

v4(#26488)는 JAIR 사전심사에서 **재현성 체크리스트 미첨부**로 데스크 리젝되었습니다. v5는 JAIR LaTeX 템플릿의 체크리스트를 원문 항목 문구와 선택지 그대로 옮겨 부록 C로 넣고 항목마다 답을 굵게 표시했습니다. 답이 명확하지 않은 세 항목은 `Partially`로 적고 이유를 부록에 적었습니다.

## 이 폴더의 파일

| 파일 | 설명 |
|---|---|
| `paper18-jair-v8.tex` / `.pdf` | 최신 투고본 (40쪽, 행렬 읽기·파일 분할 distilgpt2) |
| `paper18-jair-v7.tex` / `.pdf` | 35쪽본 (S26 실기기 측정, 기록용) |
| `paper18-jair-v6.tex` / `.pdf` | 34쪽본 (기록용) |
| `paper18-jair-v5.tex` / `.pdf` | 27쪽본 (기록용) |
| `paper18-jair-v4.tex` / `.pdf` | #26488로 제출했던 25쪽본 (체크리스트 미첨부로 데스크 리젝, 기록용) |
| `references.bib` | biblatex `acmauthoryear` 서지 (v7: 47항목) |
| `verify_numbers.py` | 숫자 감사기 (원자료 키 경로 + 위치 앵커, v7 기본) |
| `jair.cls`, `acmart.cls`, `acmauthoryear.*`, `acmdatamodel.dbx`, `libertinusmath-regular.otf` | JAIR Author Kit 조판 파일 |
| `figures/curves.png` | Figure 1 (네 도메인 학습 곡선) |

원자료는 상위 폴더의 `reproduce/results_*.json`, 7B 실행은 `reproduce/03_paper18_ipzoa_v6.json`(2026-12-15, Kaggle 커널 `taehyeokheo/q7b-paper18-ipzoa-v6`), S26 실기기는 `reproduce/review/s26_real_device_3runs.json`(APK `reproduce/review/paper18-s26-bench.apk`, 파서 `reproduce/review/s26_bench_parse.py`)입니다.

**JAIR 초안 #26510 최종 제출(`Finish Submission`)은 아직 누르지 않았습니다.**
