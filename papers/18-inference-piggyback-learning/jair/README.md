# JAIR 투고본 v4 (25쪽)

*Inference-Piggybacked Zeroth-Order Adaptation with Fused Head Streaming* — Taehyeok Heo, 2026-12-14 (v4)

📄 [`paper18-jair-v4.pdf`](paper18-jair-v4.pdf) · [`paper18-jair-v4.tex`](paper18-jair-v4.tex) · [`references.bib`](references.bib) · [`verify_numbers.py`](verify_numbers.py)

JAIR 공식 양식(`jair.cls` + `acmart.cls`, Author Kit 2026-02)으로 조판한 투고본입니다. 저장소의 `paper.md`·`paper.pdf`(preprint)와 내용은 같고, 투고 규정에 맞춘 형식과 **25쪽 분량 제한**에 맞춘 압축본입니다. v2는 48쪽, v3는 25쪽이었습니다.

## 빌드

```sh
tectonic -X compile paper18-jair-v4.tex    # jair.cls, acmart.cls, biber 2.17
```

컴파일 오류 0, Overfull 0, Underfull 0, 미정의 참조·인용 0. 결과 25쪽, 0.5 MB.

## v4에서 달라진 것

1. **7B 절을 실제로 돌린 것과 일치시켰습니다.** 7B의 `ip_zoa` 팔은 영차 프로브가 아니라 Eq. (8)의 해석적 정확 기울기를 W 재읽기로 계산한 경로이고, 융합도 되어 있지 않습니다. 초록·§1.2·§5.10·표 7·표 8·§8·§9·§10에서 "정확 기울기 경로"로 적고, "0 extra bytes"·"fused"·"0.74× trunk backward" 주장을 지웠습니다. 대신 더 강한 논거(프로브는 d→V, Eq. (8)은 V→d 방향이라 포워드 전용 패킹 레이아웃이 노출하지 못한다)를 §5.11에 넣었습니다.
2. **표 8 행 배치 교정.** 114.1 ms/step은 `exact_bp`(헤드 autograd) 팔의 값이므로 `head_bp` 행으로 옮기고 `trunk_bp`는 "—"로 두었습니다. `summary.rows[arm=exact_bp].ms_window`로 확인했습니다.
3. **숫자 감사기 전면 교체.** `verify_numbers_v3.py`는 코퍼스에 이전 원고를 넣고 아무 값이나 상대오차 3e-4로 맞으면 통과시켜 사실상 무력했습니다(표 8의 114.1 오배치, 표 2의 0.030/0.033 혼용을 통과). 새 [`verify_numbers.py`](verify_numbers.py)는 원자료 JSON만 코퍼스로 쓰고, 숫자마다 키 경로·파생식과 위치 앵커를 붙이며, 표는 행 전체를 순서대로 대조합니다. **138개 검사 전부 통과**, 미선언 소수값 0.
4. **수치 9건·참고문헌 5건 정리.** distilgpt2 84%→**82%**(`m2_gpt2/extra_pct`), 표 2 표준편차를 표본 sd로 통일(MeZO vision **0.033**), MoE 기저 유지율 **0.594 ± 0.033**(`expert1_l6`)·**0.410 ± 0.038**(`global_l6`)에 변형 이름 명시, §6.3 mid-tap 설정(1시드·1,500/2,000스텝·lr 3e-3) 기재, 표 4 작업집합 **MiB** 통일(1.23·4.52·0.31·19.0 MiB, 융합 패스 3.0 MiB), LLM 행 형태 가정 명시, v6 입력 감시기 상태 크기(~50 KB/10 KB), 7B JSON `data` 블록의 스크립트 기본값 주석, v6 임계 상수 출처, GRZO DOI `v1/`, AR1-ZO NeurIPS 2026, TIDE 키, `et al..` 이중 마침표 제거, WikiText 인용 추가.
5. **감사 중 추가로 잡힌 값 3건.** dense 작업집합 59.9 MB→**58.5 MiB**, mid-tap 재읽기 131 MB→**73 MiB**, vision 30초 발열 2.74→**2.7 mK**.

## 이 폴더의 파일

| 파일 | 설명 |
|---|---|
| `paper18-jair-v4.tex` | 투고본 LaTeX 전문 (preamble 포함, 자립 빌드) |
| `paper18-jair-v4.pdf` | 25쪽 투고본 |
| `references.bib` | biblatex `acmauthoryear` 서지 (38항목) |
| `verify_numbers.py` | v4 숫자 감사기 (원자료 키 경로 + 위치 앵커) |
| `jair.cls`, `acmart.cls`, `acmauthoryear.*`, `acmdatamodel.dbx`, `libertinusmath-regular.otf` | JAIR Author Kit 조판 파일 |
| `figures/curves.png` | Figure 1 (네 도메인 학습 곡선) |

원자료는 상위 폴더의 `reproduce/results_*.json`, 7B 실행은 `reproduce/03_paper18_ipzoa_v2.json`(2026-12-13, Kaggle 커널 `taehyeokheo/q7b-paper18-ipzoa` v3)입니다.
