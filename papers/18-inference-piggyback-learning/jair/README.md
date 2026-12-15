# JAIR 투고본 v6 (33쪽)

*Inference-Piggybacked Adaptation with Fused Head Streaming* — Taehyeok Heo, 2026-12-15 (v6)

📄 [`paper18-jair-v6.pdf`](paper18-jair-v6.pdf) · [`paper18-jair-v6.tex`](paper18-jair-v6.tex) · [`references.bib`](references.bib) · [`verify_numbers.py`](verify_numbers.py)

JAIR 공식 양식(`jair.cls` + `acmart.cls`, Author Kit)으로 조판한 투고본입니다. v2는 48쪽, v3는 25쪽, v4는 25쪽, v5는 27쪽, v6는 **33쪽**.

## 이번(v6)에서 달라진 것

- **7B 재실행**: 240개 고유 창(P2) vs 48창 복원추출(P1), 학습률은 개발 분할에서만. §5.10·Table 9·Table 10·초록·결론 반영.
- **JVP(forward-mode) 유령**: Proposition 4, Table 4·5의 JVP 행, §5.7 커널 측정.
- **서빙 기준 오버헤드**(Table overhead), **코사인 법칙**(Proposition 2′ + Table coslaw), distilgpt2 회계 84%/243%, Table 9 중앙값, 선행연구 9건 추가.
- **제목**: `Inference-Piggybacked Adaptation with Fused Head Streaming` (부제: zeroth-order probes, forward-mode ghosts and the exact gradient). IP-ZOA 약칭은 서론에서 유래를 밝힘.
- **저자**: Taehyeok Heo, Namsung Middle School, heotaehyeok0308hth@gmail.com, ORCID 0009-0006-4952-4085.

## 빌드

```sh
PATH=<biber 2.17>:$PATH tectonic -X compile paper18-jair-v6.tex   # jair.cls, acmart.cls, biblatex 3.17 + biber 2.17
```

컴파일 오류 0, Overfull 0, Underfull 0, 미정의 참조·인용 0. 결과 33쪽, 0.55 MB. `python3 verify_numbers.py` → 135 checks, 0 fail, 0 unresolved.

## v5에서 달라진 것 (JAIR 재현성 체크리스트)

v4(#26488)는 JAIR 사전심사에서 **재현성 체크리스트 미첨부**로 데스크 리젝되었습니다. v5는 JAIR LaTeX 템플릿(501번째 줄, `JAIR_Example_Template.pdf` 부록 C)의 체크리스트를 **원문 항목 문구와 선택지 그대로** 옮겨 부록 C(27쪽 중 24–27쪽)로 넣고, 항목마다 답을 굵게 표시했습니다.

1. **체크리스트 전문 반영.** "All articles" 5항목, 이론 기여 6항목, 계산 실험 15항목, 데이터셋 7항목과 세 개의 예/아니오 질문 전부에 답했습니다. 답이 명확하지 않은 세 항목은 정직하게 `Partially`로 적고 이유를 설명 절에 적었습니다 — (a) 실험 환경에 OS 이미지·CPU 모델이 기록되지 않은 점, (b) 하이퍼파라미터 격자 탐색 결과가 셀 단위로 남아 있지 않은 점, (c) 비용·열 게이트 결과가 명제 번호 없이 산문으로 유도된 점.
2. **코드 공개 범위를 실제와 일치시켰습니다.** 이전 부록 A에 이름만 있고 `reproduce/` 에 없던 스크립트 8개(`exp2b_cost.py`, `exp2c_gate.py`, `exp3_redteam.py`, `exp4_multiseed.py`, `exp7_ood.py`, `exp8_profile.py`, `make_figs2.py`, `03_paper18_7b_ipzoa.py`)를 저장소에 실제로 올렸습니다. 이제 부록 A가 부르는 이름이 전부 폴더에 있습니다.
3. **재현 안내 문장 추가.** §1.2 끝에 코드·원자료·검증기·부록 C 체크리스트를 가리키는 Reproducibility 문단을 넣었습니다.
4. **숫자 감사 그대로 통과.** `verify_numbers.py` 138/138, 미선언 소수값 0. 본문·표·그림 수치는 v4와 동일합니다.

## v4에서 달라진 것

1. **7B 절을 실제로 돌린 것과 일치시켰습니다.** 7B의 `ip_zoa` 팔은 영차 프로브가 아니라 Eq. (8)의 해석적 정확 기울기를 W 재읽기로 계산한 경로이고, 융합도 되어 있지 않습니다. 초록·§1.2·§5.10·표 7·표 8·§8·§9·§10에서 "정확 기울기 경로"로 적고, "0 extra bytes"·"fused"·"0.74× trunk backward" 주장을 지웠습니다. 대신 더 강한 논거(프로브는 d→V, Eq. (8)은 V→d 방향이라 포워드 전용 패킹 레이아웃이 노출하지 못한다)를 §5.11에 넣었습니다.
2. **표 8 행 배치 교정.** 114.1 ms/step은 `exact_bp`(헤드 autograd) 팔의 값이므로 `head_bp` 행으로 옮기고 `trunk_bp`는 "—"로 두었습니다.
3. **숫자 감사기 전면 교체.** `verify_numbers_v3.py`는 코퍼스에 이전 원고를 넣고 아무 값이나 상대오차 3e-4로 맞으면 통과시켜 사실상 무력했습니다. 새 [`verify_numbers.py`](verify_numbers.py)는 원자료 JSON만 코퍼스로 쓰고, 숫자마다 키 경로·파생식과 위치 앵커를 붙이며, 표는 행 전체를 순서대로 대조합니다. **138개 검사 전부 통과**, 미선언 소수값 0.
4. **수치 9건·참고문헌 5건 정리.** distilgpt2 84%→**82%**, 표 2 표준편차를 표본 sd로 통일(MeZO vision **0.033**), MoE 기저 유지율 **0.594 ± 0.033**·**0.410 ± 0.038**, §6.3 mid-tap 설정(1시드·1,500/2,000스텝·lr 3e-3) 기재, 표 4 작업집합 **MiB** 통일, v6 입력 감시기 상태 크기(~50 KB/10 KB), GRZO DOI `v1/`, AR1-ZO NeurIPS 2026, WikiText 인용 추가 등.
5. **감사 중 추가로 잡힌 값 3건.** dense 작업집합 59.9 MB→**58.5 MiB**, mid-tap 재읽기 131 MB→**73 MiB**, vision 30초 발열 2.74→**2.7 mK**.

## 이 폴더의 파일

| 파일 | 설명 |
|---|---|
| `paper18-jair-v5.tex` | 최신 투고본 LaTeX 전문 (preamble 포함, 자립 빌드) |
| `paper18-jair-v5.pdf` | 27쪽 투고본 (부록 C = 재현성 체크리스트) |
| `paper18-jair-v4.tex`/`.pdf` | #26488로 제출했던 25쪽 이전본 (체크리스트 미첨부로 데스크 리젝, 기록용) |
| `references.bib` | biblatex `acmauthoryear` 서지 (38항목) |
| `verify_numbers.py` | 숫자 감사기 (원자료 키 경로 + 위치 앵커) |
| `jair.cls`, `acmart.cls`, `acmauthoryear.*`, `acmdatamodel.dbx`, `libertinusmath-regular.otf` | JAIR Author Kit 조판 파일 |
| `figures/curves.png` | Figure 1 (네 도메인 학습 곡선) |

원자료는 상위 폴더의 `reproduce/results_*.json`, 7B 실행은 `reproduce/03_paper18_ipzoa_v2.json`(2026-12-13, Kaggle 커널 `taehyeokheo/q7b-paper18-ipzoa` v3)입니다.
