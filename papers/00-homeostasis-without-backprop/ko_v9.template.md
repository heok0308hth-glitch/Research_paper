# 역전파 없는 항상성: 스스로 치유하는 언어모델을 위한 상처 원장

*(ICML 2026 투고본 v9 한국어판 — 영문 v9와 같은 수치, 본문 8쪽)*

<!-- v8 변경 메모(투고 전 삭제): 검토 22항목을 원자료로 다시 확인해 반영했다. (1) 중간 영역은 실제 5개 스트림 값이다(9.47 대 3.04, Δ6.43, 통증 29%·CUSUM 39%, 비우기 5.58±0.56 → 3.89). (2) 6층 패치가 돕는 스트림은 5개 중 1개다. (3) KV4는 3시드 0.016±0.005다. (4) 모델 간 스피어만은 동점 평균 순위로 다시 계산했다(−0.37/−0.39/−0.08, 0.57/−0.30/−0.31). (5) int8 대 fp32는 27개 팔을 새로 평가해 연산자별로 표로 남겼다(30층 W4 교체 fp32 −0.825 / int8 −0.860, 회복률 최대 차 0.15, CE 최대 차 0.18낫). (6) 5.8절 held-out 법칙 통계를 표 4 기준으로 다시 계산했다(0.79/8행). (7) 판 이력 문구를 지우고 표·부록 참조를 고쳤으며 본문 8쪽을 지켰다. 수치는 영문판과 같은 `paper/numbers.tex` 매크로에서 가져온다(`make_ko_v8.py`가 치환). -->

## 초록

배포된 뒤에 손상된 모델—낮은 비트의 커널, 잘못된 체크포인트, 깨진 층—은 보통 재학습으로 고친다. 그런데 재학습에는 원래 가중치, 라벨이 붙은 데이터, 역전파가 필요하다. 이 논문은 그 셋이 모두 없을 때 무엇이 남는지를 묻는다. 우리의 틀은 하나의 측정에 기댄다. 상처 E = W̃ − W 를 W 자신의 특이 기저에서 읽는 것이다. 대각 성분은 몇 개의 수로 되돌릴 수 있고, 좌상단 블록은 rank-k 청사진이 닿을 수 있는 유일한 부분이며, 도달 가능 비율 in_topk(k)는 그 행렬에서 측정한 회복률을 예측한다(단일 행렬 수리 {{ledgerN}}건에 대한 표본 내 r = {{ledgerR}}). 세 층위가 따라온다. 6층 모델에서 인증된 정규화 기준값 {{DisLnRestoredFloats|comma}}개 float(fp32로 {{DisLnBytesAll|comma}}바이트, int8로 {{DisLnBytesAllI|comma}}바이트), fp32 인코딩의 4분의 1 값인 rank-k int8 청사진, 그리고 네트워크를 통해 기울기를 전파하지 않는 판독 패치다. 실제 4비트 파이프라인에서 6층 모델로 시험하고(시험 창 {{nTestWindows}}개, 손상 표의 모든 행이 3시드), 온라인으로도 돌렸다. 기준값 수리는 상처가 정규화 스케일에 있을 때 결정적이며(W4A4+정규화 INT4 상처의 {{WfourAfourLnLnMu}}) 다른 곳에서는 정확히 침묵한다. 청사진은 W4A4의 {{WfourAfourBpMu}}를 회복하고, 그 해악은 상처가 아니라 연산자에서 온다. 부분공간 교체는 9개 모델–손상 쌍 중 {{OpHarmTopk}}개에서 {{OpHarmThreshold}}낫 넘게 해롭고(30층에서 최대 {{TopkWorstDCE}}낫), 같은 저장물로 인증된 블록을 대체하면 중립에서 {{ProjWorstDCE}}낫 이상 벗어나지 않는다. 패치는 학습 창 12개로 맞출 때 W4A4의 {{WfourAfourPaMu}}±{{WfourAfourPaSd}}를 회복해 청사진보다 낫다. 7B(Qwen2.5-7B, fp16)에서는 399.0KB 기준값이 정규화 상처를 여전히 정확히 되돌리고(Rec = {{SevenLnRecovered}}) 게이트는 모든 청크에서 닫혀 있지만, 미조정 패치는 치유하려던 W4A4 모델 위에 +{{SevenPatchCost}}낫을 더한다(깨끗한 모델 대비 +{{SevenPatchDce}}낫). 온라인에서 기준값+캐시 비우기는 30층 모델의 {{SmoShock}}낫 충격을 {{SmoFlushModelLast}}±{{SmoFlushModelLastSd}}낫으로 낮추고(대조군 {{SmoRawLast}}), 게이트를 통과한 패치가 {{SmoPatchShareNeg}}개 스트림 모두에서 {{SmoPatchShare}}±{{SmoPatchShareSd}}낫을 더 줄여 {{SmoFlushLast}}가 된다. 6층 모델에서는 마지막 8개 손상 청크 평균이 대조군 {{onCatRawLast}}, 같은 청크의 건강 기준선 {{CatRefLast}}에 대해 {{onCatFlushLast}}±{{onCatFlushLastSd}}낫이다. 치유하지 않은 스트림은 20개 스트림에서 {{CatDriftTwentyM}}±{{CatDriftTwentySd}}낫 표류하고, 캐시 없는 대조군은 그보다 {{CatPairTwentyMu}}±{{CatPairTwentySd}}낫 덜 표류한다({{CatPairTwentyN}}개 중 {{CatPairTwentyPos}}개, p = {{CatPairTwentyP}}). 즉 표류의 대부분은 캐시 몫이고, 캐시는 상처도 일부 가린다(주입 순간에 비우면 {{CatFlushCost}}낫이 든다). 가중치만 INT4인 상처는 6층 스트림을 {{RealShift}}낫 옮기는데, 그 크기가 청크 잡음 안이라 게이트가 거의 열리지 않는다.

## 1. 서론

배포는 모델의 가중치를 바꾼다. 서빙 스택은 가중치를 양자화하고, 라우터는 모듈을 바꾸며, 하드웨어는 비트를 뒤집는다. 원인이 무엇이든 운영자에게 남는 것은 조금 또는 참혹하게 나빠진 모델, 원본 사본 없음, 그리고 계속 흘러가는 텍스트 스트림이다.

표준 해법은 이 상황에 맞지 않는다. 양자화 오차 재구성은 압축 시점의 완전정밀도 가중치를 요구하고, 매개변수 효율 수리는 기울기와 데이터를 요구하며, 비트 뒤집기 방어는 보호할 조직에 비례하는 중복을 요구한다. 생물은 같은 문제를 다르게 푼다. 조직은 자기 사본을 저장하지 않고 *기준값*을 들고 상태를 그쪽으로 당긴다. 항상성이 싸게 먹히는 이유는 기관이 아니라 몇 개의 수를 저장하기 때문이다.

이 논문은 그 발상이 트랜스포머에서 어디까지 가는지를, 질문을 어렵게 만드는 세 제약 아래에서 묻는다. **참조 가중치 없음**, **라벨 없음**, **역전파 없음**. 세 관찰이 답을 짠다.

**상처에는 회계가 있다.** 손상을 E = W̃ − W 로 쓰고 W의 특이 기저에서 읽으면 M = UᵀEV 다. M의 대각은 기준값이 표현할 수 있는 부분, 비대각은 축 회전, 그리고 in_topk(k) = ‖M[:k,:k]‖²F/‖M‖²F 는 rank-k 청사진이 닿을 수 있는 상처 에너지의 비율이다. 6층 모델의 단일 행렬 수리 {{ledgerN}}건에서 이 스칼라는 r = {{ledgerR}}(표본 내, 선형)로 실제 회복률과 상관한다. W와 W̃만으로, *치유 전에* 계산되므로 그 모델 안에서는 예후다. 5.6·5.8절은 그 예후가 어디서 멈추는지 보인다.

**수리는 가격이 매우 다른 층위로 갈린다.** 정규화 이득은 거의 문자 그대로 기준값이다. 6층 모델에서 {{DisLnRestoredFloats|comma}}개 float({{DisLnBytesAll|comma}}바이트 fp32, {{DisLnBytesAllI|comma}}바이트 int8)를 복원하면 이득 2배 상처(+{{DisLnDmgDCE}}낫)를 정확히 되돌리고, 이득까지 양자화한 상처의 {{WfourAfourLnLnMu}}±{{WfourAfourLnLnSd}}를 회복한다. 스펙트럼 구조는 청사진이다. 상위 삼중항 블록의 rank-k int8 인코딩은 fp32의 4분의 1({{bpIntEightSave}}배 적은 바이트)이고, 원장이 상처가 닿을 수 있다고 말할 때만 값을 한다. 같은 인증서를 블록 대체로 쓰면 해악이 사라지고(5.6절), 그때 in_topk는 상한이 아니라 정확한 항등식이 된다. 기능은 둘 다 아니다. δ = p − y 만으로 맞춘 판독 패치 z ← z + (hA)C 는 인증서를 저장하지 않고(런타임 상태 약 {{patchStateMB}}MB) 원리상 청사진이 못 보는 상처에 닿을 수 있으며, 이 규모에서 가중치 상처의 {{PatchRangeLo}}–{{PatchRangeHi}}을 회복해 청사진보다 낫다(5.3절).

**게이트는 싸고 조용하다. 문제는 검출이다.** "아픈가"(건강 기준선에 대한 자기 CE)와 "패치가 값을 하는가"(이미 지나간 토큰에서의 CE)를 묻는 것은 청크당 비교 두 번이고, 건강한 모델에서 ΔCE를 도메인 안 {{gatehBothSmith}}, 밖 {{gatehBothAlice}}으로 둔다. 도메인 안 이득의 대부분을 지키고, 막아 주는 해악은 작지 않다(게이트 없는 패치가 건강 모델에서 도메인 안 {{gatehNoneSmith}}낫, 도메인 밖 +{{gatehNoneAlice}}낫). 어려운 쪽은 반대다. 6층 모델에서 가중치만 INT4인 상처는 스트림을 {{RealShift}}낫 옮기는데 청크 간 잡음은 {{CatChunkSigma}}({{CatNoiseRatio}}배)이고, 손상 청크의 {{RealPainOn}}–{{RealCusumOn}}%에서만 게이트가 열린다. 30층 모델에서 CUSUM은 그중 {{RealSmoCusumAlarm}}%에서 경보를 내지만 풀려난 패치가 CE를 움직이지 못한다.

**오프라인이 아니라 온라인으로.** 우리는 연속 스트림에서 루프 전체를 실제 KV 캐시와 함께 돌리고, 중간에 손상을 주입하며, 같은 청크의 건강 기준선을 기록한다(그림 1). 오프라인 실험이 숨기는 세 가지가 나온다. 손상된 스트림은 위로 표류하고(첫 4청크에서 마지막 8청크로 20개 스트림에서 {{CatDriftTwentyM}}±{{CatDriftTwentySd}}낫) 건강 기준선은 제자리에 머문다. 충격을 멈추는 것은 기준값 수리이고, 수리를 완결하려면 캐시를 비워야 한다(비우지 않으면 {{onCatHealLast}}, 비우면 {{onCatFlushLast}}). 그리고 표류는 대부분 캐시의 것이다. 같은 청크의 캐시 없는 대조군은 {{CatPairTwentyN}}개 중 {{CatPairTwentyPos}}개 스트림에서 {{CatPairTwentyMu}}±{{CatPairTwentySd}}낫 덜 표류한다(p = {{CatPairTwentyP}}).

**기여.**
(i) 치유 전에 계산되는 상처 원장(in_topk, 이득 비율) — 측정한 모델에서 단일 행렬 회복 가능성을 추적한다({{ledgerN}}건).
(ii) 시드 간 표준편차를 갖춘 세 층위 재가격: 기준값, int8 청사진, 네트워크를 통과하는 역전파가 없는 패치. 각각의 바이트 비용과 측정된 회복, 그리고 실패하는 곳까지.
(iii) 같은 청크의 건강 기준선과 캐시 없는 대조군을 갖춘 온라인 프로토콜(표류 검정은 20개 스트림)과, 저장물을 늘리지 않고 청사진을 해로운 연산자에서 조용한 연산자로 바꾸는 교체(표 3, 부록 A).
(iv) 7B 회차(Qwen2.5-7B, fp16, T4 2장) — 기준값과 게이트 주장은 남고 패치는 잃는다(5.7절).

## 2. 관련 연구

**양자화와 그 수리.** 양자화는 가장 흔한 배포 손상원이다. GPTQ·AWQ·SmoothQuant·LLM.int8은 압축 시점에 비트를 품질과 맞바꾸며, 그 오차 재구성 단계는 완전정밀도 가중치와 보정 집합을 본다. 우리는 둘 다 제거한다. 치유기는 압축된 인증서와 손상된 행렬만 들고 있다.

**테스트 시각 적응과 영차 학습.** Tent·TTT는 기울기로 스트림에 적응하고, 영차 방법은 함수값으로 기울기를 추정한다. 우리 패치도 스트림만 읽지만 손실의 기울기를 추정하지 않는다. 판독의 소프트맥스를 미분하면 정확히 δ = p − y 이고, rank-8 곁길을 갱신한다. 네트워크를 통과하는 역전파는 한 번도 하지 않는다.

**양자화 오차의 저랭크 보상.** ZeroQuant-V2의 LoRC, LQER, LoftQ, QLoRA는 양자화된 행렬에 저랭크 항을 더하며, 완전정밀도 가중치나 기울기·데이터로 적합한다. 우리 청사진은 같은 대수적 대상이지만 W의 인증서로 미리 저장되므로, 그 값어치를 수리 전에 원장에서 읽을 수 있다. QuaRot 같은 회전은 W4A4를 어렵게 만드는 활성 이상치를 제거하고, KIVI·KVQuant는 우리가 닿지 않는 긴 문맥을 다룬다.

**스트림 적응과 언어모델의 자기 수리.** 동적 평가는 읽고 있는 텍스트에 완전 역전파로 적응하고, 우리 패치는 같은 일을 rank-8 판독 경로에서만 한다. 순전파만의 미세조정(MeZO)은 역전파를 피하려 추정한다. 언어모델은 도움 없이도 스스로를 고친다. 구성요소를 절제하면 뒤쪽 구성요소가 부분적으로 보상한다(Hydra, self-repair). 우리의 상처는 배포형이고 수리는 외부적이다. 게이트의 순차 검출기는 고전적 CUSUM 검정(Page 1954)이다.

**자기 수리 기질과 항상성.** 신경 세포 오토마타는 손상 뒤 패턴을 다시 자라게 하는 국소 규칙을 시간 역전파로 학습한다. 우리가 다루는 값은 반대다. 연산자가 없고, 거기 있던 것의 인증서만 있다. 구성 은유는 생리학적이고(Cannon 1929), 우리는 그것을 반증 가능할 만큼 문자대로 받는다. 기준값은 저장된 스칼라나 벡터이고, 보정은 닫힌형 사영이다.

**손상의 지표.** 책 한 권에 대한 퍼플렉시티/CE, 그리고 회복률 Rec = (CE_dmg − CE_heal)/(CE_dmg − CE_clean). 모든 수치는 고정 창에서 토큰당 낫이다.

## 3. 틀

### 3.1 세 제약, 세 층위

치유기는 W̃(지금 그대로의 모델), 선택적 인증서 C(건강할 때 계산), 그리고 토큰 스트림을 본다. W는 보지 못하고, 라벨도 보지 못하며, 역전파를 부르지 않는다. 그 아래 세 종류의 정보가 있고 서로 다른 수리를 산다.

*기준값*은 몇 개의 수 C = {σᶜ_k} 또는 정규화 이득 g이고, 복원은 닫힌형 사영이며 비용은 스칼라 수에 비례한다. *축*은 W의 상위 k개 특이 삼중항을 요구하고 비용은 k(m+n)에 비례한다—이것이 청사진이다. *기능*은 가중치 안에 있지 않다. 모델이 가중치로 하는 일이고, 가중치를 건드리지 않고 고칠 수 있는 유일한 곳은 판독이다.

### 3.2 상처 원장

W = UΣVᵀ, E = W̃ − W, M = UᵀEV 로 두면

- 이득 비율 = ‖diag(M)‖²F/‖M‖²F,
- in_topk(k) = ‖M[:k,:k]‖²F/‖M‖²F.

in_topk(k)는 rank-k 인증 부분공간이 제거할 수 있는 양의 상한이다. 치유기는 W̃의 U_kΣ_kV_kᵀ를 인증된 Uᶜ_kΣᶜ_kVᵀᶜ_k로 바꾸므로, 다룰 수 있는 상처 에너지는 정확히 M[:k,:k] 블록이다. 그래서 이 수는 치유 전에 있고, 모델이 아니라 *상처*에 대한 진술이다. 다만 그것은 상처 *에너지*의 상한이지 손실의 상한이 아니다. 손실이 민감한 곳에 몰린 상처는 에너지 몫보다 더 회복될 수 있고(mlp.f2의 포화 4비트 창은 in_topk(64)=0.342에 Rec(256)=0.940), 청사진은 상처가 닿지 않은 부분에서도 손실을 바꿀 수 있다.

치유 연산자(모두 닫힌형, 모두 참조 없음):

- sigma: W̃ + U_k(σᶜ_k − σ̃_k)V_kᵀ — k개 float만 필요,
- subspace: W̃ − top_k(W̃) + top_k(Wᶜ) — 청사진, int8로 저장,
- graft: top_k(Wᶜ) + λ(W̃ − top_k(W̃)).

### 3.3 무료 기울기 패치

판독은 z = h_n W_eᵀ (h_n은 정규화된 최종 스트림)이다. rank-r 곁길 z ← z + (h_n A)C 를 더하고 스트림에서 A, C를 맞춘다. 다음 토큰 CE의 z에 대한 기울기가 δ = p − y 이므로 한 걸음은 ΔC ∝ gᵀδ, ΔA ∝ h_nᵀ(δCᵀ), g = h_n A 다. 어휘 축의 GEMM 세 번이고 트랜스포머는 건드리지 않는다. z₀ = h_n W_eᵀ를 캐시하면 한 걸음이 깊이와 무관해진다. 측정된 바닥은 어휘 소프트맥스의 메모리 트래픽이다.

### 3.4 게이트

이미 도착한 토큰으로 답하는 두 질문. *통증*: 청크 CE가 μ_h + 3σ_h 를 넘는가(μ_h, σ_h는 건강 모델의 홀드아웃 창별 CE; 온라인 루프에서는 최근 네 청크 평균 CE도 함께 본다). 5.5절의 오프라인 연구는 같은 양에 대한 CUSUM 통계량도 같은 자리에 시험한다. *이득*: 방금 읽은 청크에서 패치된 CE가 패치 전보다 낮았는가. 둘 다일 때만 다음 청크에서 패치를 적용한다. 어느 질문도 라벨을 필요로 하지 않는다. 모델은 이미 자기가 예측한 토큰을 보았다.

## 4. 실험 설정

모델: distilgpt2({{nLayerDistilSix}}층, d=768), gpt2({{nLayerGptTwo}}층), 30층 SmolLM2-135M({{nLayerSmolThirty}}층, d={{smolD}}, GQA, RoPE, RMSNorm, SwiGLU). 텍스트: Adam Smith의 《국부론》({{nTokensSmith|comma}}토큰)을 학습·시험에, Lewis Carroll의 《이상한 나라의 앨리스》를 도메인 밖 통제로. 평가는 {{nTestWindows}}개의 고정 {{windowLen}}토큰 창이다. 주요 오프라인 셀(W4A4, W3A4, 정규화 INT4를 더한 W4A4, 3비트 KV)은 학습·검증·시험 창을 서로소 위치로 옮기고 패치를 다시 시드한 3개 시드로 반복하며 평균±표준편차를 보고한다. 표 1의 모든 행이 16창 집합의 3시드이고, 표 3의 단일 실행은 표시했다. 패치는 학습 창 12개로 맞추고 정지 스텝은 검증 창 2개에서 고른다. 6창으로 학습하면 무엇을 잃는지는 5.3절에 있다. 표 3·원장·법칙은 단일 실행이고, 5.7절이 7B 회차 하나를 더한다. 시험 창의 깨끗한 CE는 {{cleanCE}}(6층, 8창 집합)와 {{WfourAfourCleanMu}}(시드 셀에 쓰는 16창 집합)다. 전부 numpy CPU float32이고 순전파는 ONNX 내보내기로 검증했다. 6층 모델의 전체 조직은 {{orgMB}}MB다. 네트워크를 통과하는 역전파는 하지 않는다.

손상은 모든 어텐션·MLP 행렬과 임베딩에 준다. 그룹와이즈 대칭 INT4/INT3(그룹 128/32), 텐서별 4비트, 토큰별 그룹 4비트 활성(W4A4), 텐서별 활성 스케일, 가중치만 INT4, KV 캐시 4·3비트, 정규화 이득 INT4. 온라인 프로토콜은 1024토큰(GPT-2 계열, 위치표 한계) 또는 {{SmoStreamTokens}}토큰(SmolLM2) 스트림을 32토큰 청크로 실제 층별 KV 캐시와 함께 읽는다. 모델당 5개 스트림이 서로 다른 오프셋에서, 그리고 두 책 중 하나에서 시작하므로 도메인 전환의 방향과 텍스트 위치가 모두 달라진다.

## 5. 결과

### 5.1 원장은 회복 가능성을 예측한다

6층 모델에서 W 자신의 기저로 쓴 상처는 원장이 가득 찰 때 정확히 회복된다. 한 채널의 순수 이득 상처는 k=1에서 깨끗한 CE로 복원되고(Rec = {{gainRecOne}}), 순수 방향 상처—대각이 0이라 어떤 기준값도 볼 수 없다—는 k=2에서 복원된다(Rec = {{dirRecTwo}}). 그런데 그것이 우리가 쓸 수 있는 가장 파괴적인 상처다(CE_dmg = {{dirCEDmg}}). 균일 4비트 손상은 반대 끝에 있다. W4A4의 가중치 쪽 in_topk(256) = {{WfourAfourIt}}이다.

r = {{ledgerR}}는 {{ledgerN}}건 전체에 대한 선형 상관이라 in_topk ≈ 1의 정확한 회복과 ≈ 0의 실패가 지배한다. 표본 내이고 한 모델의 단일 행렬들이다. 10⁻⁴ < in_topk, 10⁻³ < Rec < 0.999인 {{poolNall}}점 중 {{poolN}}점에 로그–로그로 멱법칙 Rec = {{poolA}}·in_topk^{{poolB}}를 적합하면 r = {{poolR}}(RMSE {{poolRMSE}})이고, 그림 2가 그 법칙을 홀드아웃 손상 패밀리에 겹쳐 보인다.

### 5.2 청사진은 4분의 1 값이다

인증서를 벡터별 스케일의 int8로 저장하면 거의 잃지 않고 바이트가 4분의 1이 된다. k=64에서 int8 청사진은 Rec = {{bluSatKSmallRec}}에 {{bluSatKSmallSiMB}}MB이고 fp32 인코딩은 {{bluSatKSmallFpMB}}MB다. k=384에서 int8은 Rec = {{bluSatKBigRec}}에 {{bluSatKBigSiMB}}MB로 보호하는 조직의 {{bluSatPct}}%이고, 더 혹독한 텐서별 4비트 상처에서 같은 예산은 {{bluQBigRec}}에 닿는다. 좌표당 4비트는 너무 멀다—int4 인코딩은 int8이 지키는 회복의 {{bpIntFourLoss}}을 잃고, 그것은 바이트 절약보다 크다—층 사이에서 하나의 기저를 공유하는 것도 실패한다.

### 5.3 통증이 실제로 있는 곳

표 1은 여덟 가지 실제 손상에 치유기를 각각, 그리고 조합해 적용한 것이다(행마다 시드 수가 다르며 표 설명에 적었다). 세 가지가 중요하다.

*실제 4비트 가중치는 온건하고, 4비트 KV 캐시는 거의 공짜이며, 3비트는 아니다.* 모든 행렬과 임베딩에 가중치만 그룹와이즈 INT4를 주면 +{{DisWfourDceMu}}낫(단일 실행, 표 3)이고, 4비트 활성까지 더한 W4A4는 {{WfourAfourDceMu}}±{{WfourAfourDceSd}}낫이다. 4비트 KV 캐시는 3시드에서 {{KvFourDceThreeMu}}±{{KvFourDceThreeSd}}낫이고(단일 실행으로 128토큰 +{{KvFourShort}}낫, 512토큰 +{{KvFourLong}}) 문맥에 따라 조금만 자란다(3비트는 128토큰에서 +{{KvThreeShort}}낫, 시드 층위 평가로는 {{KvThreeDceMu}}±{{KvThreeDceSd}}). 원장이 동의한다. 캐시 상처는 가중치 행렬에 아예 없으므로 in_topk = {{KvFourIt}}이고 어떤 청사진도 닿지 못한다.

*기준값 수리는 정규화 층위를 소유한다.* W4A4 위에 정규화 이득까지 양자화하면 상처가 {{WfourAfourLnDceMu}}±{{WfourAfourLnDceSd}}낫이 되고, 인증 이득을 복원하면 그중 {{WfourAfourLnLnMu}}±{{WfourAfourLnLnSd}}를 회복한다—몇 킬로바이트가 일의 대부분을 하는 유일한 곳이다. 복원된 이득 위에 청사진을 더하면 {{LnBpAloneMu}}±{{LnBpAloneSd}}만 늘어난다. 다른 모든 손상에서 같은 수리는 정확히 0이다. 이득을 건드리지 않았기 때문이다. 허둥댄 커널이 하는 텐서별 활성 스케일은 +{{WfourAfourPtIncSeed}}낫을 더하고({{WfourAfourPtDceMu}} 대 {{WfourAfourDceMu}}), 기준값 층위의 무엇도 그것을 보지 못한다.

*청사진은 약하고, 패치는 중간이다.* W4A4의 가중치 쪽 상처는 광대역이다(in_topk(256) = {{WfourAfourIt}}). rank-256 int8 청사진은 {{WfourAfourBpMu}}±{{WfourAfourBpSd}}를, 판독 패치는 {{WfourAfourPaMu}}±{{WfourAfourPaSd}}를 회복한다. 4비트 활성의 INT3는 더 큰 상처(+{{WthreeAfourDceMu}}낫)이고 패치는 그중 {{WthreeAfourPaMu}}±{{WthreeAfourPaSd}}를 회복한다. 3비트 KV 캐시에서는 구조 치유기 둘 다 아무것도 하지 않고 패치는 {{KvThreePaMu}}±{{KvThreePaSd}}를 회복하는데, 그 상처 자체가 {{KvThreeDceMu}}±{{KvThreeDceSd}}낫에 불과하다.

*패치는 학습 예산에 달려 있다.* 같은 적합을 세 번 반복하면 소수 넷째 자리까지 같고, 한 번 적합한 패치를 8창과 16창에서 채점하면 {{WfourAfourRPa}}와 0.183이다. 패치는 처음 N개 학습 창으로 적합한다. 6창이면 시드 프로토콜이 W4A4에서 {{PaTrnSixMu}}±{{PaTrnSixSd}}, W3A4에서 {{PaTrnSixWthreeMu}}를 얻고, 12창이면 {{PaTrnTwelveMu}}±{{PaTrnTwelveSd}}와 {{PaTrnTwelveWthreeMu}}를 얻는다. 표 1은 12창을 쓴다.

표 1. 여덟 손상에 대한 치유기별 회복률(6층). ± 가 있는 행은 16창 집합 3시드의 평균±SD. †3시드 16창 집합의 ΔCE이고 상처가 너무 작아 회복률이 정의되지 않는다. ‡bp256 단계는 기준값 복원 뒤에 돌므로 이 칸은 기준값+청사진이고, 청사진 단독 기여는 복원된 이득 위에서 {{LnBpAloneMu}}±{{LnBpAloneSd}}, 손상된 모델에 단독으로는 {{LnBpOnlyMu}}±{{LnBpOnlySd}}다—두 수리는 겹친다. 다른 행에서는 기준값 회복이 0이므로 bp256이 곧 청사진 단독이다. setpoints는 인증 정규화 이득을 그대로 복원(바이트는 부록 F), bp256은 여섯 MLP 출력 행렬(mlp.f2, {{WfourAfourBytes}}MB)만의 rank-256 int8 청사진인데 손상은 모든 행렬에 걸쳐 있다, patch는 rank-8 판독 패치(저장 인증서 없음)로 학습 창 12개에 맞추고 정지 스텝은 검증 창 2개에서 고른다. 상처가 너무 작아 회복률이 정의되지 않는 칸은 비워 둔다.

| 손상 | ΔCE | in_topk(256) | setpoints | bp256 | patch |
|---|---|---|---|---|---|
| W4A4 | {{WfourAfourDceMu}}±{{WfourAfourDceSd}} | {{WfourAfourIt}} | {{WfourAfourLnMu}}±{{WfourAfourLnSd}} | {{WfourAfourBpMu}}±{{WfourAfourBpSd}} | {{WfourAfourPaMu}}±{{WfourAfourPaSd}} |
| W4A4 텐서별 A | {{WfourAfourPtDceMu}}±{{WfourAfourPtDceSd}} | {{WfourAfourPtIt}} | {{WfourAfourPtLnMu}} | {{WfourAfourPtBpMu}}±{{WfourAfourPtBpSd}} | {{WfourAfourPtPaMu}}±{{WfourAfourPtPaSd}} |
| W3A4 | {{WthreeAfourDceMu}}±{{WthreeAfourDceSd}} | {{WthreeAfourIt}} | {{WthreeAfourLnMu}}±{{WthreeAfourLnSd}} | {{WthreeAfourBpMu}}±{{WthreeAfourBpSd}} | {{WthreeAfourPaMu}}±{{WthreeAfourPaSd}} |
| INT3 g32 | {{WthreeGthreeTwoDceMu}}±{{WthreeGthreeTwoDceSd}} | {{WthreeGthreeTwoIt}} | {{WthreeGthreeTwoLnMu}} | {{WthreeGthreeTwoBpMu}}±{{WthreeGthreeTwoBpSd}} | {{WthreeGthreeTwoPaMu}}±{{WthreeGthreeTwoPaSd}} |
| W4A4+정규화 INT4 | {{WfourAfourLnDceMu}}±{{WfourAfourLnDceSd}} | {{WfourAfourLnIt}} | {{WfourAfourLnLnMu}}±{{WfourAfourLnLnSd}} | {{WfourAfourLnBpMu}}±{{WfourAfourLnBpSd}}‡ | {{WfourAfourLnPaMu}}±{{WfourAfourLnPaSd}} |
| W4A4+KV4 | {{WfourAfourKvDceMu}}±{{WfourAfourKvDceSd}} | {{WfourAfourKvIt}} | {{WfourAfourKvLnMu}} | {{WfourAfourKvBpMu}}±{{WfourAfourKvBpSd}} | {{WfourAfourKvPaMu}}±{{WfourAfourKvPaSd}} |
| KV4† | {{KvFourDceThreeMu}}±{{KvFourDceThreeSd}} | {{KvFourIt}} | -- | -- | -- |
| KV3 | {{KvThreeDceMu}}±{{KvThreeDceSd}} | {{KvThreeIt}} | {{KvThreeLnMu}} | {{KvThreeBpMu}}±{{KvThreeBpSd}} | {{KvThreePaMu}}±{{KvThreePaSd}} |

### 5.4 온라인: 시계열로서의 치유

그림 1이 이 틀을 낳은 실험이다. 각 모델이 5개 스트림을 32토큰 청크로 실제 층별 KV 캐시와 함께 읽는다. 스트림은 처음 몇 청크 동안 건강하고, 중간에 손상(W4A4 + 모든 정규화 이득 2배)이 주입되며, 마지막 부분은 다른 책이다. 건강한 모델을 정확히 같은 청크에서 기록하므로 손상 궤적을 상수가 아니라 기준선과 견줄 수 있다.

*검출.* 게이트는 방금 읽은 청크의 CE를 읽는다. 누적 CE가 충격 청크의 {{onCatLat}}토큰 안에 건강 천장을 넘고(5개 스트림 평균), 기준값 수리는 다음 청크 경계에서 적용된다.

*수리, 그리고 공은 누구에게.* 적용 CE는 두 수리가 섞인 값이므로 패치를 끈 같은 상태의 CE_m도 기록한다. 판독 패치는 KV 캐시를 바꾸지 않으므로 CE_m은 정확한 반사실이고 그 차이가 패치의 몫이다. 6층 모델은 마지막 8개 손상 청크가 대조군 {{onCatRawLast}}, 같은 청크의 건강 기준선 {{CatRefLast}}에 대해 기준값 수리만으로 {{onCatFlushModelLast}}±{{onCatFlushModelLastSd}}가 되고, 게이트를 통과한 패치는 {{onCatPatchShare}}±{{onCatPatchShareSd}}를 더하는데({{onCatPatchShareN}}개 중 {{onCatPatchShareHelp}}개 스트림에서만 CE를 낮춘다)—즉 아무것도 아니다—결국 {{onCatFlushLast}}이며, 패치가 적용되기 전에 이미 격차의 {{CatShareSetpt}}%가 닫혀 있다. 더 깊은 모델에서는 패치가 장식이 아니다. 12층에서 기준값만으로 {{GptFlushModelLast}}, 패치가 {{GptFlushLast}}로 데려가고({{GptPatchShare}}±{{GptPatchShareSd}}, {{GptPatchShareN}}개 중 {{GptPatchShareNeg}}개 스트림), 30층에서는 {{SmoFlushModelLast}}가 {{SmoFlushLast}}가 된다({{SmoPatchShare}}±{{SmoPatchShareSd}}, {{SmoPatchShareNeg}}개 스트림 모두; 기준선 {{SmoRefLast}}, 패치 없이 격차의 {{SmoShareSetpt}}%). 비우지 않은 같은 30층 암은 패치 전 {{SmoHealModelLast}}, 패치 후 {{SmoHealLast}}다({{SmoHealShare}}±{{SmoHealShareSd}}). 주입한 상처는 합성(이득 2배)이고 그것은 정확히 기준값이 인증하는 경우다. 그런데도 치유된 30층 스트림은 {{SmoFlushLast}} 대 {{SmoRefLast}}로 남는데, 상처의 W4A4 몫이 남기 때문이다.

*캐시가 하는 일과 하지 않는 일.* 두 대조군이 캐시의 역할을 분리한다. 손상 주입 순간에 캐시를 비워 캐시가 *손상된* 가중치로 계산한 키·값을 들게 하면 CE가 {{CatFlushCost}}낫 *오른다*({{onCatRawFlushDam}} 대 {{onCatRawDam}}). 주입 전에 쓰인 항목들은 손상된 모델이 더는 쓸 수 없는 것들이고, 상처의 일부를 가린다. 그 상태에서 수리 시점에 캐시를 비우는 것이 {{CatHealCost}}낫의 값어치다(비우지 않으면 {{onCatHealLast}}, 비우면 {{onCatFlushLast}}). 그리고 치유하지 않은 대조군의 표류 {{CatDriftTwentyM}}±{{CatDriftTwentySd}}낫(20개 스트림)은 대부분 캐시 몫이다. 각 청크를 자기 32토큰만으로 채점하는 캐시 없는 대조군은 {{CatNoCacheTwentyM}}±{{CatNoCacheTwentySd}}낫 표류하고, 스트림별 짝 차이(캐시 있음 − 없음)는 {{CatPairTwentyMu}}±{{CatPairTwentySd}}낫으로 {{CatPairTwentyN}}개 중 {{CatPairTwentyPos}}개 스트림에서 양수다(양측 부호검정 p = {{CatPairTwentyP}}). 건강 기준선은 같은 청크에서 {{CatRefTwentyM}}±{{CatRefTwentySd}}낫 움직이므로 측정 가능한 표류가 없다. 표류는 상처의 복리가 아니라 *가림의 감쇠*다. 마지막 8개 손상 청크에서 캐시 있는 손상 모델이 캐시 없는 대조군보다 {{CatCacheBetterOf}}개 중 {{CatCacheBetterN}}개 스트림에서 *더 낫고*({{CatCacheVsNocache}} 대 {{CatNoCacheTail}}), 첫 4청크에서는 캐시가 최대 {{CatFirstFourCacheWorst}}낫의 값어치다. 주입 전에 쓰인 항목은 손상된 가중치가 더는 쓸 수 없는 것이기 때문이다. 건강 캐시 없는 암은 {{CatHealthyNoCache}}±{{CatHealthyNoCacheSd}}낫으로, 캐시 있는 건강 기준선 {{CatRefLast}}보다 훨씬 높다. 그래서 이 절의 모든 수치는 같은 청크의 캐시 있는 기준선과 읽는다.

*실제형 상처는 게이트에 충분히 아프지 않다.* 주입을 파이프라인이 실제로 만드는 상처—모든 행렬과 임베딩에 그룹와이즈 가중치 INT4, 정규화 손상 없음, 활성 양자화 없음—로 바꾸면 스트림은 건강 기준선 대비 {{RealShift}}낫만 움직인다(6층; 12층 {{RealGptShift}}, 30층 {{RealSmoShift}}). 6층의 이동은 32토큰 청크 간 잡음(σ ≈ {{CatChunkSigma}}낫) 안이고, 더 깊은 모델에서는 아니다. 6층에서 손상 청크 평균은 {{RealRawDam}}낫으로 온라인 통증 문턱 {{onPainThrDis}}보다 낮고, 게이트된 패치는 고정 천장으로 청크의 {{RealPainOn}}%, CUSUM으로 {{RealCusumOn}}%에서 돌며, 적용된 CE는 모델 자신의 값에 머문다(패치 없음 대비 {{RealPatchAbs}}낫). 깊은 모델은 다르다. 12층에서 CUSUM 게이트 패치는 청크의 {{RealGptCusumOn}}%에서 돌고, 30층에서 CUSUM은 손상 청크의 {{RealSmoCusumAlarm}}%(건강 기준선에서는 {{RealSmoCusumAlarmRef}}%)에서 경보를 내며 패치가 {{RealSmoCusumOn}}%에서 돌지만 CE는 움직이지 않는다({{RealSmoCusumDam}} 대 {{RealSmoRawDam}}). 거기서는 검출은 되고 수리가 줄 것이 없다. 중간 영역도 있다. 5개 스트림에서 가중치만 INT4에 정규화 이득 2배를 더하면 손상 구간이 건강 기준선보다 {{MidShift}}낫 높아지고({{MidRawDam}} 대 {{MidRefDam}}), 게이트된 패치는 고정 천장으로 {{MidPainOn}}%, CUSUM으로 {{MidCusumOn}}%에서 돌며, 기준값+캐시 비우기는 손상 구간 CE를 {{MidFlushAbs}}±{{MidFlushSd}}낫 낮춰 {{MidCusumFlushDam}}로 만든다.

*도메인 전환.* 스트림의 마지막 부분은 다른 책이다. 첫 책에서 학습한 패치는 게이트가 켜져 있을 때 두 번째 책을 망치지 않는다. 5개 스트림에서 게이트 암의 새 책 CE는 같은 모델의 패치 없음에 비해 {{SwitchDisHealMu}}±{{SwitchDisHealSd}}낫(약간 돕는다)이고, 수리 시점에 캐시까지 비우면 {{SwitchDisFlushMu}}±{{SwitchDisFlushSd}}낫이다. 가중치만 손상되어 게이트가 닫혀 있는 경우, 30층의 CUSUM은 앨리스 구간을 {{SwitchSmoRealCusumMu}}낫 움직인다.

### 5.5 측정된 게이트

표 2는 게이트를 {{nTestWindows}}개 도메인 안 창과 6개 도메인 밖 창에서, 건강 모델과 W4A4 손상 모델에 대해 같은 12창 패치로 3시드 분리한다. 패치가 이 크기가 되면서 게이트는 실제 CE를 벌어 준다. 게이트 없는 패치는 건강 모델에서 도메인 안 {{gatehNoneSmith}}낫을 얻고 도메인 밖에서 +{{gatehNoneAlice}}낫을 잃는데, 이득 질문은 뒤의 것을 없애면서 앞의 것을 포기하지 않는다({{gatehBenefitAlice}}, {{gatedBenefitAlice}}). 통증만으로는 건강 모델의 도메인 안 창 {{gatehPainOnSmithPct}}%, 도메인 밖 {{gatehPainOnAlicePct}}%에서 열리고 양쪽 모두 작은 효과만 남긴다. 논리곱은 두 도메인에서 조용하고({{gatehBothSmith}}, {{gatehBothAlice}}) 손상 모델의 게이트 없는 이득({{gatedNoneSmith}}) 중 {{gateBothKeepPct}}%를 지킨다({{gatedBothSmith}}). 고정 천장 대신 CUSUM을 쓰면 오프라인에서는 이득 질문 단독에 가까운 값이 나온다(건강 모델 도메인 안 {{gatehCusumSmith}} 대 {{gatehBenefitSmith}}). 온라인에서 둘이 갈리는 것은, CUSUM이 스트림 자신의 건강 청크로 보정되어 다른 오프셋의 창 통계가 아니라 그 스트림의 잡음을 따르기 때문이다.

표 2. 다섯 게이트 아래의 패치 효과(같은 모델의 패치 없음 대비 ΔCE, {{gateNSeed}}시드 평균, 시드 간 SD는 최대 {{GateMaxSd}}). 문턱 μ_h+3σ_h = {{gateThr}}, 건강 모델의 검증 창 {{gateRefN}}개({{gateMu}}±{{gateSigma}}). 기준 CE: 건강 {{gateBaseHSmith}}/{{gateBaseHAlice}}, 손상 {{gateBaseDSmith}}/{{gateBaseDAlice}}. 패치는 표 1의 12창 패치다.

| gate | 건강 Smith | 건강 Alice | W4A4 Smith | W4A4 Alice |
|---|---|---|---|---|
| none | {{gatehNoneSmith}} | {{gatehNoneAlice}} | {{gatedNoneSmith}} | {{gatedNoneAlice}} |
| pain | {{gatehPainSmith}} | {{gatehPainAlice}} | {{gatedPainSmith}} | {{gatedPainAlice}} |
| benefit | {{gatehBenefitSmith}} | {{gatehBenefitAlice}} | {{gatedBenefitSmith}} | {{gatedBenefitAlice}} |
| pain∧benefit | {{gatehBothSmith}} | {{gatehBothAlice}} | {{gatedBothSmith}} | {{gatedBothAlice}} |
| cusum∧benefit | {{gatehCusumSmith}} | {{gatehCusumAlice}} | {{gatedCusumSmith}} | {{gatedCusumAlice}} |

### 5.6 모델을 넘어, 손상 패밀리를 넘어

표 3은 같은 인증서를 세 연산자로 돌린 결과다. 세 구조에서 파일럿의 8창 평가 단일 실행으로, 패치 열은 같은 8창 파일럿 실행에서 가져와 시드 표(표 1)와 비교 가능하게 유지했다. 세 연산자 모두에서 그림은 같다. 그룹와이즈 INT4는 온건하고 패치는 모든 규모에서 변덕스러우며(6층 {{DisWfourPaMu}}, 12층 {{GptWfourPaMu}}, 30층 {{SmoWfourPaMu}}), 어느 손상 패밀리도 일관되게 패치에 유리하지 않다. 정규화 기준값은 깊이에 따라 커지지만(6·12·30층에 {{DisLnBytesAll|comma}}·{{GptLnBytesAll|comma}}·{{SmoLnBytesAll|comma}}바이트, 조직의 {{DisLnPct}}%에서 {{SmoLnPct}}%) 정규화 이득 자체가 손상될 때만 값을 한다.

*교체가 해로운 것은 자르는 자리 때문이지 상처 때문이 아니다.* 부분공간 교체(식 4)는 W̃ 자신의 상위 k를 빼고 W의 상위 k를 더하므로, 두 부분공간이 어긋나는 곳에서는 대체하는 블록이 아닌 다른 블록을 잘라낸다. 30층 모델에서 전 모델 가중치 INT4 상처(+{{SmoWfourDCEf}}낫)에 교체는 {{SmoWfourBpMu}}낫의 회복, 즉 해악을 낸다. 반면 *같은 저장물*로 인증된 블록을 대체하면(식 3) {{SmoWfourOpProj}}, 활성 화이트닝 기저에서 하면 {{SmoWfourOpWhite}}다. 해악은 연산자의 것이다. INT3 g32({{SmoWthreeBpMu}} → {{SmoWthreeOpProj}}/{{SmoWthreeOpWhite}})에도, 조금 약하게 W4A4({{SmoWfourAfourBpMu}} → {{SmoWfourAfourOpProj}}/{{SmoWfourAfourOpWhite}})에도 같다. 치유 뒤 모델이 상처보다 {{OpHarmThreshold}}낫 넘게 나쁜 쌍을 세면, 교체는 9쌍 중 {{OpHarmTopk}}개에서 그렇고(최악 {{TopkWorstDCE}}낫), 인증 블록 대체는 {{OpHarmProj}}개(최악 {{ProjWorstDCE}}), 화이트닝 연산자는 {{OpHarmWhite}}개(최악 {{WhiteWorstDCE}}, 상처 자체가 작은 6층 모델)다. 건강한 활성에서의 출력공간 오차도 같은 이야기를 한다. 30층 W4 쌍에서 교체는 그 오차를 ×{{SmoWfourOutTopk}}로 키우고, 블록 대체는 ×{{SmoWfourOutProj}}로 두며, 화이트닝 연산자는 ×{{SmoWfourOutWhite}}로 줄인다.

*가중치도 같은 말을 한다.* 교체는 행렬을 손상된 상태에서 {{SmolFtwoDwdInt}}만큼 옮기지만 깨끗한 행렬 쪽으로는 아니다. 깨끗한 행렬을 기준으로 재면 수술은 상처를 {{SmolFtwoENorm}}에서 {{SmolFtwoDwInt}}로 *악화*시킨다. 30개 블록 중 {{SmolFtwoWorseN}}개에서 {{SmolFtwoWeightRisePct}}% 더 나쁘고(최대 ×{{SmolFtwoWorseRatio}}), 인증된 상위 256 부분공간과 관측된 부분공간은 가깝지만 같지는 않다(주각 코사인 평균 {{SmolFtwoRot}}). 자르는 자리에서 교체의 어긋남은 정확히 우리가 측정한 크기의 새 오차다. 연산자가 가중치 오차를 더하고 손실이 따라온다. 식 3은 블록을 대체한다.

표 3. 세 모델, 모든 행렬과 임베딩에 대한 전 모델 손상(단일 실행, 8창), MLP 출력 사영을 k = 256, int8 인증서로 치유. top-k는 부분공간 교체(식 4), proj는 인증 블록 대체(식 3), white는 건강 활성 화이트닝 기저에서 같은 대체. patch는 같은 8창 평가의 rank-8 판독 패치(파일럿 실행, 12창 예산으로 다시 적합하지 않음).

| 층 | 손상 | ΔCE | in_topk(256) | top-k | proj | white | patch |
|---|---|---|---|---|---|---|---|
| 6 | W4 | +0.348 | 0.037 | −0.022 | −0.038 | −0.114 | {{DisWfourPaMu}} |
| | INT3 g32 | +0.757 | 0.034 | +0.041 | +0.016 | +0.103 | {{DisWthreePaMu}} |
| | W4A4 | +0.783 | 0.037 | +0.058 | −0.020 | −0.089 | {{DisWfourAfourPaMu}} |
| 12 | W4 | +0.726 | 0.037 | −0.177 | +0.006 | −0.092 | {{GptWfourPaMu}} |
| | INT3 g32 | +1.186 | 0.033 | −0.270 | +0.017 | −0.003 | {{GptWthreePaMu}} |
| | W4A4 | +2.010 | 0.037 | +0.015 | −0.010 | +0.018 | {{GptWfourAfourPaMu}} |
| 30 | W4 | +0.707 | 0.078 | −0.860 | −0.007 | −0.010 | {{SmoWfourPaMu}} |
| | INT3 g32 | +2.777 | 0.079 | −0.475 | −0.025 | +0.012 | {{SmoWthreePaMu}} |
| | W4A4 | +2.993 | 0.078 | −0.163 | +0.023 | +0.097 | {{SmoWfourAfourPaMu}} |

### 5.7 7B 모델: 전이되는 층위와 그렇지 않은 층위

더는 장난감이 아닌 모델에서 루프를 한 번 돌렸다. Qwen2.5-7B({{SevenParamB}}B 매개변수, {{SevenLayers}}층, d = {{SevenD|comma}}, 어휘 {{SevenVocab|comma}}), fp16, T4 2장, 암마다 실제 순전파 한 번, 총 {{SevenRunSecs}}초. 패치는 r = {{SevenRPatch}}와 학습률은 6층 설정을 그대로 썼지만 *예산은 아니다*. 학습 창 {{SevenTrainWindows}}개에 창당 {{SevenPatchSteps}}걸음, 검증 정지 없음이고, 6층 프로토콜은 학습 창 12개에 검증 창 2개로 정지 걸음을 고르며 0걸음도 허용한다. 그러므로 7B 수치는 규모만 다른 같은 프로토콜이 아니라 다른 프로토콜이고, 우리는 그렇게 보고한다. 두 층위는 82M에서와 같이 군다. 인증된 이득({{SevenLnBytesHalf|comma}}바이트 fp16, {{SevenLnBytesFloat|comma}}바이트 fp32, 모델 조직 {{SevenTissueGB}}GB의 {{SevenLnFracPct}}%)을 복원하면 CE가 {{SevenLnCe}}에서 W4A4 CE 자체({{SevenLnRestoredCe}}, 격차 {{SevenLnRestoredGap}})로 내려간다. {{SevenLnWound}}낫 정규화 상처의 Rec = {{SevenLnRecovered}}이다. 같은 복원은 82M에서도 정확해서 세 시드 모두 W4A4 CE에 소수 끝자리까지 떨어지고, 우리가 82M에서 인용하는 {{WfourAfourLnLnMu}}는 W4A4와 정규화가 합쳐진 상처 중 이 수리가 *걷어내는* 몫이고, 남는 것은 W4A4 몫이다. W4A4 자체는 82M보다 온건하고(+{{SevenWfourAfourDce}} 대 +{{WfourAfourDceMu}}), 기준값 층위는 여전히 그것을 보지 못한다.

패치는 전이되지 않는다. 미조정 회차는 *치유하려던 W4A4 모델 위에* +{{SevenPatchCost}}낫을 더하고(깨끗한 모델 대비 +{{SevenPatchDce}}낫, Rec = −{{SevenPatchRecAbs}}), 이득을 복원한 뒤에는 −{{SevenLnPatchRecAbs}}다. 그것을 규모에 대한 판결로 읽지는 않는다. 6층 패치는 학습 창 12개가 있어야 겨우 작동하고({{PaTrnTwelveMu}} 대 6창 {{PaTrnSixMu}}), 7B에서는 그 예산을 쓰지 않았다. 다만 이 회차는 게이트의 역할을 보여 준다. 게이트 없이 패치는 도메인 안에서 {{SevenGateNoneSmithGain}}낫을 얻고 도메인 밖에서 {{SevenGateNoneAliceLoss}}낫을 잃는다. 이득 질문은 그 이득의 {{SevenGateKeepPct}}%를 지키고 손실의 {{SevenGateAliceCutPct}}%를 없앤다. 고정 천장({{SevenGateCeil}}, 손상 청크 CE {{SevenGateModelSmith}} 대비)은 {{SevenGateChunks}}개 청크 전부에서 닫혀 있는데, 그 침묵은 게이트의 성질이 아니라 문턱 설계의 결과다. σ_h = {{SevenRefSigma}}는 32토큰 청크 통계라 3σ_h가 W4A4가 청크마다 만드는 이동의 두 배가 넘는다. 이 신호대잡음비에서는 고정 천장이 열릴 수 없고, 스택이 보정해야 하는 것은 온라인 루프가 쓰는 순차 검정(CUSUM, 또는 최근 네 청크 평균)이다.

7B 원장 값은 보고하지 않는다. 그 회차의 탐침은 이미 손상된 행렬을 그 자신의 양자화와 비교했으므로 네 층 모두에서 E = 0이었고, 우리가 출력한 {{SevenLedgerIt}}은 GPU 분할이 아니라 두 줄의 순서에서 나온 결과다.

### 5.8 연산자와 두 번째 좌표로 다시 적합한 원장

단일 좌표 법칙은 적합한 모델 안에서 홀드아웃 상처의 순위를 매기지만(표 4에서 0.1낫 이상인 {{LawHeldN}}행에 대해 스피어만 {{LawHeldRho}}) 모델 사이에서는 아니다(표 3의 9쌍에서 스피어만 {{XModelRhoTopk}}). 스케일도 틀린다. 두 가지 수정 후보가 있었는데, 두 번째 좌표(이득 비율)와 두 번째 기저다. 우리는 같은 단일 행렬 수리 {{LedgerRepairs}}건과 같은 9쌍에서, 모든 수리를 세 연산자로 다시 돌리고 원장을 두 좌표로 읽어 둘 다를 시험한다. 하나는 W 자신의 기저의 in_topk(k), 다른 하나는 화이트닝 좌표 in_topk_C(k) = ‖U_kᵀC^(1/2)EV_k‖²F/‖C^(1/2)E‖²F 이고, 그 분모가 건강 활성에서의 출력공간 오차다.

표본 내 상관은 연산자의 성질이다. 부분공간 교체에 대해 다시 적합하면 {{LedgerRepairs}}건에서 r = {{LedgerRTopk}}다(int8 인증서). 인증 블록 대체에서는 r = {{LedgerRProj}}(스피어만 {{LedgerRhoProj}})로, 화이트닝 연산자에서는 r = {{LedgerRWhite}}(스피어만 {{LedgerRhoWhite}})로 떨어진다. 이유는 표 3에 보인다. 블록 대체는 원장이 약속한 일을 실제로 하므로 광대역 상처에서 회복률이 0 근처에 머물고, 교체만이 상처가 커질수록 *해악*이 커지는 연산자라서 회복률이 in_topk를 따라간다. 둘 다 같은 자리에서 나온 그림자다.

모델 사이에서는 두 좌표 모두 전이되지 않고, 두 번째 좌표는 교체에 대해서만 부호를 뒤집는다. 9쌍 스피어만은 in_topk에서 교체 {{XModelRhoTopk}}, 블록 대체 {{XModelRhoProj}}, 화이트닝 {{XModelRhoWhite}}이고, 화이트닝 좌표에서는 {{XModelRhoCTopk}}, {{XModelRhoCProj}}, {{XModelRhoCWhite}}다(동점은 평균 순위). 유일한 양수인 {{XModelRhoCTopk}}는 출력공간 좌표가 *단순한* 교체의 비용을 순위 매긴다는 뜻이고, 그것은 이제 권하지 않는 연산자의 진단값이다. 법칙의 척도 오차도 같은 모양이다. 각 연산자의 법칙을 수리에 적합해 9쌍을 예측하면 평균 {{LawMAETopk}}(최악 {{LawMaxTopk}}), {{LawMAEProj}}(최악 {{LawMaxProj}}), {{LawMAEWhite}}(최악 {{LawMaxWhite}})만큼 벗어난다.

회복은 모델이 스펙트럼 어디에 민감한지에 달려 있고, 가중치 행렬도 그 화이트닝 판도 그것을 모른다. 남는 것은 더 좁지만 쓸모 있다. in_topk(k)는 인증 블록 대체가 걷어내는 상처 에너지의 몫과 정확히 같으므로 청사진이 상처에 닿을 수 있는지 자체를 말한다. k = 256에서 실제 4비트와 INT3 상처에 대한 답은 '아니다'다(in_topk ≈ 0.03–0.08, 치유기는 ±0.03낫 안). 그것은 손실의 예측이 아니고, r = {{LedgerRTopk}}는 부분공간 교체에만 해당하는 예측이다.

*인코딩도 값을 치른다.* 인증서는 벡터별 스케일을 쓰는 int8로 저장한다. {{CertArmsN}}개 팔 전체에서 fp32와 견주면(표 8) 형식이 회복률을 최대 {{CertDiffAllMax}} 움직이고(CE로는 최대 {{CertDCEMax}}낫)(30층에서 최대 {{CertDiffThirtyMax}}), 이 절의 주장은 그대로다. 30층 교체는 int8에서 {{CertTopkInt}}, fp32에서 {{CertTopkFp}}이고, 같은 쌍의 블록 대체는 {{CertProjInt}}와 {{CertProjFp}}다.

### 5.9 루프의 비용

위의 어느 것도 공짜가 아니고 가격은 매우 다르다. 기준값 수리는 6층 모델에서 float {{DisLnRestoredFloats|comma}}개({{DisLnBytesAll|comma}}바이트 fp32, {{DisLnBytesAllI|comma}}바이트 int8)를 쓰는 일이고, 이득을 int8로 저장하면 치유된 모델에 +{{DisLnIeightD}}낫의 잔차가 남으므로 정확한 복원을 원하는 배포는 fp32를 유지한다. 청사진은 {{WfourAfourBytes}}MB를 한 번 읽는다. 패치는 인증서를 저장하지 않지만(런타임 상태 약 {{patchStateMB}}MB) 일을 한다. 캐시된 한 걸음은 {{patchStepMs}}ms로, 그것이 대체하는 순전파+판독 {{patchForwardMs}}ms보다 {{patchSpeedX}}배 적고, 어휘 축 {{vocabSize|comma}}차원만 건드리므로 깊이에 따라 늘지 않는다. 온라인 루프에서는 청크당 GPT-2 계열 20걸음, SmolLM2 10걸음이고, 그래서 30층 스트림이 CPU에서 감당된다. 게이트는 청크당 비교 두 번이다. 부록 F가 네 가격을 나란히 놓는다. 정규화 상처에는 {{DisLnKB}}KB를 저장하는 구성요소가 일을 다 하고, 가중치 상처에는 패치가 저장 바이트 없이 청크당 계산으로 {{WfourAfourPaMu}}를, 청사진이 한 번 읽는 메가바이트로 15분의 1을 회복하므로 하나의 ‘자기치유’ 손잡이가 둘 다에 맞을 수 없다. 깨끗한 체크포인트도 라벨도 없는 모델의 재학습에 비하면 셋 다 반올림 오차지만, 서빙 스택은 인증서 바이트가 아니라 패치의 GEMM을 예산에 넣어야 한다.

### 5.10 무엇이 죽었나

우리는 각 라운드 전에 예측을 적어 두고 빗나간 것을 보고한다. 시드·다중 스트림 프로토콜(3시드, 5스트림, 건강 기준선, 캐시 없는 대조군)은 단일 스트림이 시사했던 주장 두 개도 반증했다.

- *기준값만으로 충분하다.* 거짓: 프레임워크의 순수 이득 버전은 대각에 사는 상처에만 참이다. 광대역 손상에서 기준값 수리는 아무것도 회복하지 못한다({{WfourAfourLnMu}}).
- *청사진은 항상 안전하다.* 부분공간 교체에 대해서는 거짓이다. 부분공간 교체는 9개 모델–손상 쌍 중 {{OpHarmTopk}}개에서 상처보다 나쁘고, 30층에서 {{SmoWfourBpMu}}까지 가며(in_topk가 9쌍 중 가장 큰 곳), 보호 대상 행렬만 손상되어도 해악이 나타난다. 인증 블록 대체(식 3)는 그 해악을 없앤다. {{OpHarmProj}}개 쌍, 최악 {{ProjWorstDCE}}낫이다.
- *4비트 인증서로 충분하다.* 거짓: int4 인코딩은 int8이 지키는 회복의 {{bpIntFourLoss}}을 잃고, 모든 층에 하나의 기저를 쓰는 것도 실패한다(이웃 층의 출력측 기저는 무작위만큼 직교한다). int8 인증서는 충분에 가깝다. k=256에서 30층 W4 쌍의 교체 회복을 fp32 {{CertTopkFp}}에서 {{CertTopkInt}}로 옮기고, {{CertArmsN}}개 팔 전체에서 회복률로 최대 {{CertDiffAllMax}}(CE로 {{CertDCEMax}}낫)다(표 8).
- *스트림이 크면 더 낫다.* 거짓: 걸음을 20배({{stepsSmall}} → {{stepsBig}})로 늘려도 회복은 {{stepsTwentyDelta}}만 움직였다.
- *출력 크기 허용 게이트.* 거짓: 패치 섭동에는 꼬리가 없다(최대가 중앙값의 {{patchTailX}}배). 그래서 크기 게이트는 발화하지 않거나 이득을 버린다. 이 실패가 이중 게이트로 이어졌다.
- *100배 속도향상.* 거짓: 바닥은 어휘 소프트맥스의 메모리 트래픽이다({{patchSpeedX}}배, 5.9절).
- *패치는 신뢰할 수 있는 치유기다.* 절반만 거짓이다. 12창 프로토콜에서 패치는 W4A4의 {{WfourAfourPaMu}}±{{WfourAfourPaSd}}, W3A4의 {{WthreeAfourPaMu}}±{{WthreeAfourPaSd}}를 모든 시드에서 같은 부호로 회복한다. 불안정해 보이던 것은 학습 창 6개의 예산({{PaTrnSixMu}}±{{PaTrnSixSd}})이었다. 그러나 규모를 넘어서는 여전히 믿기 어렵고(표 3), 온라인에서 가중치만 손상된 상처에는 아무것도 바꾸지 않으며, 7B에서는 W4A4 모델 위에 +{{SevenPatchCost}}낫이 든다.
- *치유하지 않은 상처는 KV 캐시를 통해 복리로 커진다.* 방향이 틀렸다. 대조군은 {{CatDriftTwentyM}}±{{CatDriftTwentySd}}낫 표류하고 접두부 없이 채점하면 그 표류가 {{CatPairTwentyMu}}±{{CatPairTwentySd}}낫 줄지만({{CatPairTwentyN}}개 중 {{CatPairTwentyPos}}개, p = {{CatPairTwentyP}}), 손상 모델은 캐시가 *있을* 때 더 낫다(마지막 8개 손상 청크에서 {{CatCacheBetterOf}}개 중 {{CatCacheBetterN}}개 스트림). 감쇠하는 것은 깨끗한 접두부의 가림이다.
- *법칙은 스케일을 전이한다.* 거짓, 위와 같다.

**한계.** 모델은 82M에서 {{SevenParamB}}B 매개변수까지이고 텍스트는 두 권이다. 창은 최대 512토큰이라 KV 캐시 결과(4비트는 거의 공짜)는 짧은 문맥에 대한 진술이다. 긴 문맥에서 헤드별 이상치를 다루는 양자화는 다른 영역이고 우리는 측정하지 않았다. 손상은 화이트박스다. 우리는 가중치를 변조하고, 블랙박스 고장을 관측하지 않는다. 온라인 프로토콜은 수리 암에 모델당 5개 스트림, 표류 검정에 20개를 쓴다. 게이트 암 사이의 차이는 여전히 1 SD 안이므로 패치의 몫은 암 사이 비교가 아니라 정확한 반사실 CE_m에서 읽는다. 표 1의 오프라인 셀은 모두 16창 집합 3시드이고, 12·30층의 표 3 셀·원장·법칙·7B 회차는 단일 실행이며(7B는 128토큰 8창, 8걸음 미조정 패치), KV4 상처({{KvFourDceThreeMu}}낫)는 너무 작아 회복률이 정의되지 않는다. 원장 상관은 한 모델의 단일 행렬 수리에 대한 표본 내 값이다. 패치의 비용은 실제 비용이다. 청크당 어휘 축 GEMM 세 번이고, 게이트는 건강 기준선을 요구한다. 깨끗한 체크포인트가 없으면 비교할 천장이 없고, 이득 질문만으로 물러서야 하는데 그것은 도메인 밖 해악을 제거하지만 건강한 모델에서 조용하지 않다({{gatehBenefitSmith}}). 마지막으로 패치에는 학습 예산이 필요하다(6창 {{PaTrnSixMu}}, 12창 {{PaTrnTwelveMu}}). 실제 루프는 그 값을 치유하려는 스트림에서 정해야 한다.

## 6. 결론

배포된 모델이 실제로 마주하는 세 제약—참조 가중치 없음, 라벨 없음, 역전파 없음—아래에서 수리는 하나의 문제가 아니라 가격이 매우 다른 셋이다. 수십 킬로바이트의 기준값, 메가바이트의 청사진, 그리고 패치를 위한 청크당 계산. 어느 것이 적용되는지는 상처 자신이 말한다. E를 W의 기저에서 읽으면 도달 가능한 부분, 대각 부분, 보이지 않는 부분이 치유 전에 다 있다. 기준값 층위는 생물의 발상이 실제로 값을 하는 곳이고(킬로바이트, 계산 없음, 정확한 복원, 7B에서도 정확), 청사진 층위는 원장이 다룰 수 있는 상처 에너지를 제한하지만 결과는 제한하지 못하며 수술이 프로베니우스 오차를 늘리지 않고도 해로울 수 있는 압축 문제이고, 기능 층위는 가중치가 나르지 않는 손상에 반응할 수 있는 유일한 것이고, 82M에서 가중치 상처의 {{PatchRangeLo}}–{{PatchRangeHi}}을 회복하며, 규모에서 침묵하는 게이트가 필요하다. 모델당 5개 스트림으로 온라인에서 돌리면 기준값+캐시 비우기가 합성 {{SmoShock}}낫 정규화 충격을 {{SmoFlushLast}}낫(기준선 {{SmoRefLast}})까지 낮춘다. 루프와 작업 순서는 부록 D·G에 있다. 서빙 스택이 지금 가져갈 수 있는 것은 기준값 인증서이고, 실제형 가중치 상처에는 CE를 실제로 움직이는 수리가 여전히 필요하다.

## 부록 A. 홀드아웃 손상: 세 연산자

표 4는 새 손상 패밀리(attention 출력·쿼리 사영과 INT3 그룹 32)를 세 연산자로 다시 돌린 것이다. in_topk는 k = 64, 회복률은 k = 256 기준이다. 순수 이득 상처는 여기서 작아({{HeldGainLo}}–{{HeldGainHi}}낫) 회복률이 잡음이 크고 1을 넘기도 한다(세 연산자에서 {{HeldGainRecLo}}–{{HeldGainRecHi}}). 포화형 4비트 창은 세 부품 중 둘에서 화이트닝 기저가 가장 잘 회복한다(나머지 하나도 최고와 0.04 이내). INT3 상처도 작아({{HeldIntThreeWoundLo}}–{{HeldIntThreeWoundHi}}낫) 회복률이 {{HeldIntThreeLo}}에서 {{HeldIntThreeHi}}까지 흩어지고({{HeldIntThreeN}}개 중 {{HeldIntThreeNeg}}개 음수), 0.1낫을 넘는 유일한 INT3 상처(mlp.f2)에서는 어느 연산자도 {{HeldIntThreeBestMax}} 넘게 회복하지 못한다.

| 부품 | 손상 | CE | 이득 비율 | in_topk(64) | top-k | proj | white |
|---|---|---|---|---|---|---|---|
| attn.o | q4 | 4.486 | 0.163 | 0.057 | 0.611 | 0.560 | 0.555 |
| attn.o | q4sat | 6.112 | 0.798 | 0.491 | 0.898 | 0.880 | 0.990 |
| attn.o | INT3 g32 | 3.562 | 0.001 | 0.019 | 0.967 | −0.259 | 0.314 |
| attn.o | gain k=4 | 3.566 | 1.000 | 1.000 | 1.454 | 0.773 | 0.955 |
| attn.q | q4 | 3.648 | 0.000 | 0.007 | 0.407 | 0.022 | −0.088 |
| attn.q | q4sat | 4.808 | 0.746 | 0.402 | 0.880 | 0.793 | 0.846 |
| attn.q | INT3 g32 | 3.528 | 0.001 | 0.009 | 0.029 | −0.139 | −0.728 |
| attn.q | gain k=4 | 3.519 | 1.000 | 1.000 | 1.027 | 1.203 | 0.726 |
| mlp.f2 | q4 | 7.094 | 0.478 | 0.185 | 0.685 | 0.310 | 0.734 |
| mlp.f2 | q4sat | 7.246 | 0.607 | 0.342 | 0.933 | 0.890 | 0.983 |
| mlp.f2 | INT3 g32 | 3.626 | 0.000 | 0.004 | −0.259 | 0.065 | −0.139 |
| mlp.f2 | gain k=4 | 3.639 | 1.000 | 1.000 | 0.812 | 1.019 | 0.605 |

표 4. 6층 모델의 홀드아웃 상처(8창 단일 실행). 회복률은 k = 256, int8 인증서. top-k는 식 4, proj는 식 3, white는 화이트닝 기저의 같은 대체. 이득 비율과 in_topk는 k = 64 기준.

## 부록 B. 기준값 층위의 세부

정규화 이득 상처는 항상성의 가장 깨끗한 예시다. 모든 블록의 첫 정규화 이득을 2배로 하면 6층 모델이 {{cleanCE}}에서 {{DisLnDmgNone}}로, 두 번째 정규화를 2배로 하면 {{DisLnDmgTwo}}로 간다. 인증된 이득을 복원하면 모델이 정확히 깨끗한 CE로 돌아온다. 12층 모델에서 같은 상처는 {{GptLnDmgNone}}과 {{GptLnDmgTwo}}이고 기준값은 fp32로 {{GptLnBytesAll|comma}}바이트, 30층 모델은 {{SmoLnDmgNone}}/{{SmoLnDmgTwo}}에 {{SmoLnBytesAll|comma}}바이트다. 인증서는 각 블록의 두 정규화와 최종 정규화를 덮는다. 6층에서 float {{DisLnRestoredFloats|comma}}개({{DisLnBytesAll|comma}}바이트), 12층 {{GptLnRestoredFloats|comma}}개, 30층 {{SmoLnRestoredFloats|comma}}개다. fp32 대신 int8로 저장하면(6층 {{DisLnBytesAllI|comma}}바이트) 치유된 모델에 +{{DisLnIeightD}}낫의 잔차가 남는다. 세 모델 모두 fp32 복원은 정확하고 계산이 들지 않는다—몇 천 개 float를 복사할 뿐이다.

## 부록 C. 프로토콜과 재현성

모든 실험은 numpy, float32, CPU, 고정 시드이고, 순전파는 GPT-2 계열에 대해 ONNX 내보내기로, SwiGLU 모델에 대해 참조 구현으로 검증했다. 패치는 처음 12개 학습 창에 적합하고, 정지 스텝은 검증 창 2개에서 고르며, 시험 창은 한 번만 건드린다. 6창으로 학습하면 무엇을 잃는지는 5.3절에 있다. 표 1·표 2 뒤의 실행은 12를 쓴다. 세 시드는 학습·검증·시험 창을 서로소 위치로 옮기고(학습 0.26/0.30/0.34, 검증 0.43/0.45/0.47, 시험 0.52/0.55/0.60) 패치를 다시 시드한다(7/11/23). 온라인 스트림은 GPT-2 계열 1024토큰(위치표 한계), SmolLM2 {{SmoStreamTokens}}토큰이고 32토큰 청크로 실제 KV 캐시와 함께 읽는다. 손상은 건강 구간 뒤에 주입되고, 마지막 8개 청크는 다른 책이다. 캐시 없는 대조군은 각 32토큰 청크를 접두부 없이 자기만으로 채점한다. 보고된 모든 회복률은 같은 CE 평가에서 같은 식으로 계산한다. 스크립트, 원자료 JSON(모든 암의 온라인 청크 행 전부와 7B 원자료 포함), 이 논문의 모든 수치를 만든 생성기, 그것을 재계산하는 독립 검사기를 논문과 함께 공개한다.

## 부록 D. 온라인 루프, 단계별

이미 배포된 모델에 대해 우리가 실제로 돌린 루프는 다음과 같다.

1. *건강할 때*(배포 전 1회): 정규화 이득 g를 저장한다(6층에서 {{DisLnBytesAll|comma}}바이트, 각 블록의 두 정규화와 최종 정규화 전부). 스펙트럼 예산이 있으면 보호할 행렬의 상위 k개 int8 삼중항도 저장하되, 홀드아웃 텍스트에서 수술이 해롭지 않은지 확인한 뒤에 한다(5.6절).
2. *청크마다*(32토큰, 캐시 순전파): h_n, z₀ = h_n W_eᵀ를 계산하고 모델 CE를 기록하며, 패치가 있으면 패치된 CE도 계산한다.
3. *게이트*: 통증 = (청크 CE > μ_h+3σ_h) 또는 (최근 네 청크 평균 CE > μ_h+3σ_h); 이득 = 방금 읽은 청크에서 패치된 CE < 모델 CE. 둘 다일 때만 다음 청크에 패치를 적용한다.
4. *처음 아픈 청크에서*: 인증 정규화 이득을 복원하고, 스트림에 캐시가 있으면 복원된 가중치로 다시 프리필한다.
5. *청크마다*: 4청크 리플레이 버퍼에서 20걸음 ΔC ∝ gᵀδ, ΔA ∝ h_nᵀ(δCᵀ)을 취한다(온라인에는 검증 집합이 없으므로 마지막 걸음을 유지한다).

## 부록 E. 7B 회차의 세부

암 하나씩, 한 번의 순전파로 Qwen2.5-7B를 fp16으로 T4 2장에 나눠 돌렸다({{SevenLayers}}층, d = {{SevenD|comma}}, 어휘 {{SevenVocab|comma}}, {{SevenParamB}}B 매개변수, 조직 {{SevenTissueGB}}GB). 패치는 r = {{SevenRPatch}}, 학습률 {{SevenLrPatch}}, {{SevenPatchSteps}}걸음이고 {{SevenWindow}}토큰 학습 창 {{SevenTrainWindows}}개로 적합했다. 평가는 단계 표에 {{SevenEvalWindows}}창, 게이트에 32토큰 청크(도메인 안 64, 밖 32)이고 게이트의 건강 기준선은 같은 창에서 μ_h = {{SevenRefMu}}, σ_h = {{SevenRefSigma}}다. 회차 전체는 {{SevenRunSecs}}초 걸렸다. 스펙트럼 항등식 검사는 GPU 2장 분할의 장치 간 오류로 건너뛰었다. 이와 별개로 q_proj 네 층의 top-256 원장 값은 탐침이 손상된 행렬을 그 자신의 양자화와 비교했기 때문에 네 층 모두 {{SevenLedgerIt}}로 돌아왔다. 그래서 5.7절은 이 규모의 원장 수치를 보고하지 않는다.

표 5. 7B 회차의 모든 암(Qwen2.5-7B, fp16, T4 2장), 암마다 실제 순전파 한 번, {{SevenWindow}}토큰 {{SevenEvalWindows}}창. 앞 네 행은 단독 암이고 뒤 두 행은 치유기를 순서대로 더한 것이다. 괄호는 그 암이 자기 기준 대비 얻은 회복률이고, 기준값 행은 W4A4 CE에 격차 {{SevenLnRestoredGap}}로 닿는다.

| 단계 | CE (Smith) | CE (Alice) | ΔCE [Rec] |
|---|---|---|---|
| clean | {{SevenCleanSmith}} | {{SevenCleanAlice}} | -- |
| W4A4 | {{SevenWfourAfourCe}} | {{SevenWfourAfourAlice}} | +{{SevenWfourAfourDce}} |
| + patch | {{SevenPatchCe}} | {{SevenPatchAlice}} | +{{SevenPatchDce}}  −{{SevenPatchRecAbs}} |
| + 정규화 INT4 | {{SevenLnCe}} | {{SevenLnAlice}} | +{{SevenLnDce}} |
| + setpoint | {{SevenLnRestoredCe}} | {{SevenWfourAfourAlice}} | +{{SevenWfourAfourDce}} [{{SevenLnRecovered}}] |
| + setpoint + patch | {{SevenLnPatchCe}} | {{SevenLnPatchAlice}} | +{{SevenLnDce}}  −{{SevenLnPatchRecAbs}} |

표 6. 7B 게이트 블록. 게이트마다 실제 순전파 한 번, 게이트를 적용했을 때의 CE와 패치를 적용한 청크 비율(Smith/Alice).

| gate | Smith | Alice | on, % (S/A) |
|---|---|---|---|
| model, no patch | {{SevenGateModelSmith}} | {{SevenGateModelAlice}} | -- |
| none | {{SevenGateNoneSmith}} | {{SevenGateNoneAlice}} | {{SevenGateOnNone}}/{{SevenGateOnAliceNone}} |
| benefit | {{SevenGateBenefitSmith}} | {{SevenGateBenefitAlice}} | {{SevenGateOnBenefit}}/{{SevenGateOnBenefitAlice}} |
| pain | {{SevenGateModelSmith}} | {{SevenGateModelAlice}} | {{SevenGateSilentOn}}/{{SevenGateSilentOn}} |
| pain∧benefit | {{SevenGateModelSmith}} | {{SevenGateModelAlice}} | {{SevenGateSilentOn}}/{{SevenGateSilentOn}} |
| cusum∧benefit | {{SevenGateModelSmith}} | {{SevenGateModelAlice}} | {{SevenGateCusumOn}}/{{SevenGateCusumOn}} |

마지막 세 행이 모델 자신의 CE인 이유는 게이트가 한 번도 열리지 않았기 때문이다. 고정 천장은 {{SevenGateCeil}}에 있고 손상 청크 CE는 {{SevenGateModelSmith}}이라, 통증 질문과 그것을 포함하는 두 논리곱은 {{SevenGateChunks}}개 청크 전부에서 침묵한다. 기준값 복원은 W4A4 모델을 소수 넷째 자리까지 그대로 되돌린다. 되돌리는 정규화 상처는 {{SevenLnWound}}낫이다.

## 부록 F. 수리의 가격

표 하나, 상처 하나(6층의 W4A4, 3시드 Δ = {{WfourAfourDceMu}}낫), 그것을 지불하는 네 가지 방법.

표 7. 같은 W4A4 상처를 지불하는 네 방법.

| 치유기 | 저장 | 계산 | Rec |
|---|---|---|---|
| 기준값(정규화 이득) | {{DisLnBytesAll|comma}}바이트 | 없음 | {{WfourAfourLnMu}} |
| 청사진(rank 256, int8) | {{WfourAfourBytes}}MB | SVD 2회 | {{WfourAfourBpMu}} |
| 판독 패치 | 0바이트 | {{patchStepMs}}ms/걸음 | {{WfourAfourPaMu}} |
| 청사진 + 패치* | {{WfourAfourBytes}}MB | SVD 2회 + 걸음 | {{WfourAfourBothMu}}±{{WfourAfourBothSd}} |

*3시드, 각각 학습 창 12개. 청사진 단계가 먼저 돈다.

## 부록 G. 스택이 이것을 쓰는 방법

결과는 특정한 작업 순서를 제안한다. 수리가 보통 논의되는 순서와 다르다.

1. *치유 전에 측정하라.* 상처 원장을 계산하고 in_topk(k)가 작으면 멈춰라. k=256에서 W4A4의 가중치 쪽 in_topk는 {{WfourAfourIt}}이라 어떤 크기의 청사진도 그 바이트만큼 값을 못 한다. in_topk가 크다고 면허가 나오지도 않는다. 부분공간 교체는 모델 사이 9건 중 {{OpHarmTopk}}건에서 해로웠고, 인증 블록 대체는 {{OpHarmProj}}건(최악 {{ProjWorstDCE}}낫)이므로, 청사진은 블록 대체로 쓰고 홀드아웃 텍스트에서 확인한 뒤에만 유지해야 한다. 원장은 SVD 두 번으로 싸다.
2. *기관이 아니라 기준값을 보관하라.* 6층 모델의 {{DisLnBytesAll|comma}}바이트가 이득 2배 상처(+{{DisLnDmgDCE}}낫)를 정확히 되돌리고, 이득까지 양자화한 상처의 {{WfourAfourLnLnMu}}를 회복한다. 논문에서 가장 싼 것이고 배포 파이프라인에서 가장 빠져 있기 쉬운 것이다.
3. *학습기를 게이트하라.* 쓸모 있을 때마다 도는 패치는 언젠가 잘못된 텍스트에서 돌 패치다. 그 비용이 +{{gatehNoneAlice}}낫이다. 통증∧이득은 두 줄이고 그것을 없앤다.
4. *상처가 쓴 것을 비워라.* 손상된 모델의 캐시에는 그 모델이 더는 쓸 수 없는 항목이 있고, {{onCatHealLast}} 대 {{onCatFlushLast}}가 그것을 버리지 않은 값이다.

틀은 기대하지 말아야 할 것도 말한다. 판독 패치는 네트워크 중간의, 판독에 다룰 수 있는 방향으로 도달하지 않는 상처를 고칠 수 없다. W4A4에서 그것은 {{WfourAfourPaMu}}를 회복하고 멈추며, 그 크기는 학습 예산에 달렸다(6창 {{PaTrnSixMu}}, 12창 {{PaTrnTwelveMu}}). 예산은 상수가 아니라 하이퍼파라미터다. 그리고 어떤 닫힌형 수리도 파괴된 정보를 복원하지 못한다. 삭제(0이 된 구성요소, 절제된 블록)는 인증서가 있는 상처가 아니라 구멍이다.

## AI 도구 사용

AI 도구는 코드 작성·디버깅과 문장 편집에 사용되었다. 이 논문의 모든 수치는 원자료 측정 로그에서 스크립트로 생성되고, 투고 전에 그 로그에 대해 독립적으로 재검증된다. 반증된 주장을 포함한 모든 주장은 같은 로그에 비추어 읽혔다.
