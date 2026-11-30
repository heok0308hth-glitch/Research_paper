# Muon의 저정밀 극분해 반복 — 증명된 부분공간 바닥과 보정된 감도 법칙

> *Low-Precision Polar Iterations for Muon: A Proven Subspace Floor and a Calibrated Sensitivity Law* (2026-12-01, 개정판)
>
> 이전 제목: *Precision-Budgeted Polynomial Iterations: Sensitivity Certificates and Subspace Error Floors* (2026-11-30)

📄 [`paper.pdf`](paper.pdf) · [`paper/`](paper/main.tex) · [`paper/checks/`](paper/checks/) · [`reproduce/`](reproduce/README.md) · 그림 2장 · 표 39개 · 33쪽(본문 13쪽 + 부록) · TMLR 양식, 익명 심사본

## 한 줄 요약

Muon이 쓰는 5차 다항 반복을 저정밀로 저장할 때 생기는 오차를, **증명할 수 있는 부분**(오차가 어디에 생기고 얼마나 커질 수 있는가)과 **측정으로 보정해야 하는 부분**(실제 크기)으로 나눠 다룹니다.

## 문제

Muon은 매 스텝 모멘텀 행렬의 극분해 인자 $UV^\top$를 몇 번의 5차 다항 반복 $p_t(x)=a_tx+b_tx^3+c_tx^5$로 근사합니다. 지금 쓰이는 계수는 정확 산술 기준으로 최적화되어 있고, 안전 계수(약 1.01)와 쿠션(약 0.02)은 손으로 정한 값입니다. bf16·fp8로 저장할 때 이 값들이 무엇을 사는지는 계산된 적이 없습니다.

## 증명한 것

- **정확한 스텝은 극분해 인자를 바꾸지 않습니다**(Lemma 1). 그러므로 부분공간 오차는 전부 반올림이 만들고, 입력 캐스트가 만든 오차는 이후 어떤 스텝으로도 지워지지 않습니다(Corollary 1).
- **1차 응답 공식**(Theorem 1)은 오차를 $\mathrm{range}(U)$ 안쪽 항과 바깥쪽 항으로 나눕니다. 이 공식에서 1차 상한이 나옵니다. 정방 행렬은 $\|E\|_2/\ell$, 직사각 행렬은 $\sqrt2\,\|E\|_2/\ell$입니다(Proposition 1).
- **정방 행렬용 상수는 직사각 행렬에 그대로 쓸 수 없습니다.** 비율 $\sqrt5/2$인 명시적 반례를 제시합니다(수치 탐색으로는 1.1547).

## 보정한 것

- 경험 법칙 $\mathrm{err}\approx E_K+c\,u\,\bar S(K)$, $c=0.142$. 합성 조건 192개 모두에서 측정값의 1.6배 이내입니다. 다른 커널 산술에서는 $c$가 최대 2.2배 움직이므로 **증명된 상한이 아니라 보정된 예측식**입니다. 논문의 Table 1에 모든 주장의 지위(증명 / 보정 / 측정 / 미검증)를 정리했습니다.
- 이 법칙을 바탕으로 한 규칙: 목표 정확도 정지 규칙은 62개 셀 전부에서 측정값이 목표의 1.16배 이내였습니다. 비트 배분은 넓은 합성 스펙트럼에서 중앙값 3.06배 이득이 있었고, 실제 모멘텀에서는 이득이 없었습니다.

## 측정한 것 (CPU 저장 에뮬레이션, 소규모)

- 안전 계수를 1.01에서 1.035로 올리면 E5M2에서 호출당 발산 위험이 한 과제에서 3.7배 줄고, 다른 과제에서는 관측된 발산이 사라집니다. 상태를 창 안으로 클램프하면 모든 런이 끝까지 돌았습니다.
- 스텝 수는 4–5면 충분하고, 정밀도 혼합은 좁은 창 안에서만 이득이 있습니다.
- 0.805M 파라미터 문자 단위 Transformer(600스텝, 약 30만 토큰)에서 손실은 저장 정밀도를 구분하지 못했습니다. 반면 $p=2$에서는 클램프 여부가 생존을 갈랐습니다(최종 손실 2.20 대 3.41).
- **이 규모의 결과를 GPU 텐서 코어나 대규모 언어 모델로 옮기는 주장은 하지 않습니다.** 8절에 GPU 재현 프로토콜과 반증 가능한 예측(H1–H3)을 미리 적어 두었습니다.

## 이번 개정에서 바뀐 것

- 제목에서 "Certificates"를 뺐습니다. 본문에서 Theorem·Lemma·Proposition·Corollary는 증명된 명제에만 쓰고, 측정·보정 결과는 Empirical law·Rule·Observation으로 표기했습니다.
- **포맷 라벨을 바로잡았습니다.** 커널 $q_p$는 유효숫자를 $p-1$비트만 남깁니다. 그래서 $q_4$=E5M2, $q_5$=E4M3이지만 bf16은 $q_9$입니다. 실험 코드는 "bf16" 조건을 $q(\cdot,8)$, "E2M1" 조건을 $q(\cdot,2)$로 돌렸으므로, 해당 조건은 이제 정밀도 지표 $p$로 표기합니다(대응표는 Table 2).
- 직사각 행렬에서 성립하지 않던 행렬 없는 상한을 정방 행렬 버전(Li 1995)과 새로 증명한 직사각 1차 상한으로 바꿨습니다. Hadamard 곱 노름을 다루던 증명의 빈틈은 Schur 정리로 메웠습니다.
- 초록·본문·표 사이의 수치 불일치와 그림 캡션 오기를 고쳤고, 학습 실험의 기준 커널 표기(MLP는 float64, Transformer는 float32)를 코드와 맞췄습니다. 참고문헌 서지 정보를 교정하고 Muon 원전 등 빠진 문헌을 추가했습니다.
- 원본 스크립트를 쓰지 않는 독립 재구현을 추가했습니다(`paper/checks/`, 부록 J). 그 결과 $\bar S(6)=604$(원본 609.6)이고, 창 경계는 소수 둘째 자리까지 같으며, 실제 bf16 반올림의 바닥은 $q_9$와 비트 단위로 같았습니다.

## 빌드

    cd paper && ./build.sh                 # pdflatex + bibtex, TMLR 양식

그림을 다시 그리고 부록 J의 검증을 다시 돌리려면 다음을 실행합니다(한 코어로 몇 분).

    cd paper/checks && python3 check_formats.py && python3 check_theory.py \
        && python3 check_design.py && python3 check_extra.py && python3 make_figures.py

## 재현

모든 실험 수치는 스크립트 하나가 JSON 파일 하나를 쓰는 방식으로 남아 있고, 논문의 표는 그 JSON을 그대로 인용합니다. 파이썬3 + `numpy`·`scipy`·`scikit-learn`만 쓰며 GPU가 필요 없습니다. 한 코어로 전체 순서에 약 5시간이 걸립니다.

    cd reproduce && ./run_all.sh
    cd reproduce && sha256sum -c MANIFEST.sha256 && sha256sum -c MANIFEST-paper.sha256

`reproduce/paper/`는 `paper/`와 바이트 단위로 같은 사본입니다.
