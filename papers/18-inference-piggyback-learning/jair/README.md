# JAIR 투고본 v3 — 압축본 (25쪽)

*Inference-Piggybacked Zeroth-Order Adaptation with Fused Head Streaming* — Taehyeok Heo, 2026-12-14 (v3)

📄 [`paper18-jair-v3.pdf`](paper18-jair-v3.pdf) · [`paper18-jair-v3.tex`](paper18-jair-v3.tex) · [`references.bib`](references.bib) · [`verify_numbers_v3.py`](verify_numbers_v3.py)

JAIR 공식 양식(`jair.cls` + `acmart.cls`, Author Kit 2026-02)으로 조판한 **투고본**입니다. 저장소의 `paper.md`·`paper.tex`·`paper.pdf`(42쪽 preprint)와 내용은 같고, 투고 규정에 맞춘 형식과 **25쪽 분량 제한**에 맞춘 압축본입니다. 이전 투고본 v2는 48쪽이었습니다.

## 빌드

```sh
tectonic -X compile paper18-jair-v3.tex    # jair.cls, acmart.cls, biber 2.17
```

컴파일 오류 0, Overfull/Underfull \hbox·\vbox 0, 미정의 참조·인용 0. 결과 25쪽, 0.5 MB.

## v3에서 달라진 것

1. **7B v2 실측 반영 (`§5.10`, 표 7·표 8, 초록, §1.2, §8, §9).** Qwen2.5-7B(fp16, 7.62B, `d=3584`, `V=152,064`, rank 16, 448 KB 소켓)를 T4×2에서 돌린 v2 실행만 사용했습니다.
   - 융합 기울기 vs autograd 코사인 **0.999973**(창별 최소 0.999955), 240스텝 궤적 차이 **≤6e-4**(ip_zoa 1.3426 vs autograd 1.3430).
   - prefill **+16.31%**(0.1278→0.1487 s/창), 28층 트렁크 역전파(0.2012 s)의 **0.74배**, 피크 VRAM **+0.276 GB**(7.361→7.637).
   - MeZO 벽: 방향 코사인 **−0.000142**, 추가 순전파 480회에 CE 변화 **0.0002**.
   - **한계 그대로 기재**: 7B CPython에서 적응은 이득 없음(1.3166→1.3426, 40스텝 1.3158 이후 드리프트). autograd 팔도 1.3442로 동일하게 드리프트하므로 원인은 추정량이 아니라 단일 48창 스트림 위 rank-16 헤드 소켓의 과적합이고, distilgpt2의 2.641→2.221은 **약한 타깃 모델에서의 조건부 결과**임을 명시했습니다.
2. **20~25쪽 압축.** 표 34개→11개, 그림 5장→1장. 삭제: 부록 A1(파일 목록 표)·B1(학습 설정 표)·C(소자 상수 절)·D(에코 프로브 절), 본문 §5.12 에코 프로브 실험, OOD 정면 표·탭 위치 표·C 커널 표·FZOO 표(수치는 본문 문장으로 이관). 에코 프로브 스크립트는 `reproduce/` 에 남아 있습니다.
3. **숫자 무결성.** `verify_numbers_v3.py` 가 압축본의 숫자 토큰 1,844개(서로 다른 값 586개)를 원자료 37개 파일(152,651개 값)과 대조해 **불일치 0건**. 범위 표기(`0.409--0.441`)와 파생값(Corollary 2의 `k≈1.1×10^4`)만 명시적으로 예외 처리했습니다.
4. **형식 유지.** 구조화 초록, Vol/DOI/Associate Editor 자리표시자 없음, 단독저자 `Taehyeok Heo`(Independent Researcher, South Korea), 이메일·ORCID 미기재, 재현성 체크리스트 부록 C, MIT 라이선스 5항목 yes.

## 이 폴더의 파일

| 파일 | 설명 |
|---|---|
| `paper18-jair-v3.tex` | 투고본 LaTeX 전문 (preamble 포함, 자립 빌드) |
| `paper18-jair-v3.pdf` | 25쪽 투고본 |
| `references.bib` | biblatex `acmauthoryear` 서지 (37항목) |
| `jair.cls`, `acmart.cls`, `acmauthoryear.*`, `acmdatamodel.dbx`, `libertinusmath-regular.otf` | JAIR Author Kit 조판 파일 |
| `figures/curves.png` | Figure 1 (네 도메인 학습 곡선) |
| `verify_numbers_v3.py` | 압축본 숫자 감사 스크립트 |

원자료는 상위 폴더의 `reproduce/results_*.json`, 7B 실행은 `03_paper18_ipzoa_v2.json`(2026-12-13, Kaggle 커널 `taehyeokheo/q7b-paper18-ipzoa` v3)입니다.
