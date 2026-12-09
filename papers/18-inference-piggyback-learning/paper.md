# Inference-Piggybacked Zeroth-Order Adaptation with Fused Head Streaming

## One ordinary inference pass as one learning step: the IP-ZOA framework

**Author: Taehyeok Heo**

---

## Abstract

On-device learning is expensive because of off-chip memory traffic, not arithmetic. A LoRA adapter, a MeZO step and an SPSA step all shrink the number of trainable parameters, yet all three pay for a forward pass that serves the user nothing: that pass is the DRAM traffic, and the DRAM traffic is the heat. We stop paying for it. **IP-ZOA (Inference-Piggybacked Zeroth-order Adaptation)** runs the frozen backbone exactly once on clean weights to produce the user's answer, and while the last hidden state is still in cache it evaluates a small SRAM-resident socket $M=AB$ at $\pm\epsilon z$ inside the same head pass that is already writing that answer, so one ordinary inference becomes one learning step (for an LLM that is the multi-token prefill pass; single-token decode is served unchanged and learns nothing). Rank-1 structured probes keep the extra DRAM at zero bytes and the extra arithmetic at 0.04–4.6% of inference when the head is shared across tokens. On four domains and 2,000-request streams with seven seeds, the LLM moves from 0.656 to 0.864 ± 0.002 without a server bundle, which is 99% of the socket-backpropagation ceiling at the same tap, and diffusion MMD falls from 0.108 to 0.055. On a real pretrained transformer (distilgpt2, 82M parameters) reading source code, the same estimator lowers held-out next-token cross-entropy from 2.641 to 2.221 ± 0.020 nats at $k=32$ and to 2.177 ± 0.030 at $k=64$ over 300 requests and seven seeds (55% and 61% of the socket-backpropagation gain at the same tap), and its measured direction cosine is 0.172 against the 0.174 the variance law predicts. A C kernel on the LLM head shape puts the fused path at 1.98× inference-only for the head stage, 5.7–11.4% of end-to-end inference, and the extra steady-state heat at a 30-second request interval is 3.1 mK on the model and 4.9 mK once the measured kernel ratio replaces the model. Two extensions close the paper's thinnest edges. A drift guard that audits anchor *correctness* rather than anchor loss keeps the healthy LLM stream at 100.0% (0.8679, zero rollbacks) and still lifts a speech stream corrupted at 80% from 0.329 to 0.476 with a fifth of the rollbacks the loss-based guard needs, and a label-free monitor of the input distribution (v6) then separates damaged feedback from a genuine change of task without touching a label: on $L5\to L3b$ at request 1,000 it keeps the unguarded accuracy (0.8646 against 0.8645; +0.1228 over the audit-only guard, $p=6.9\times10^{-8}$) and detects the change 25–50 requests after it happens, while a drift that redefines the labels with the inputs unchanged stays invisible to any label-free sensor, where v6 degrades gracefully to the conservative behaviour of the audit alone (0.6631, still above the unguarded 0.5191). On a synthetic top-2 mixture of experts, the socket rides on the experts the request has already routed to, leaves every routing decision bit-identical (so no routing collapse and an unchanged prefetch schedule), and at the same parameter budget localises forgetting of the base domain (0.410 → 0.594) in exchange for slower adaptation (0.849 → 0.827). The boundaries are reported with the same care: speech does not learn (0.486 → 0.474, in a domain whose full fine-tuning ceiling is +2.8 points), and the cause is now measured rather than assumed — the speaker warp's inverse amplifies the observation noise 5.3×, and even the population-optimal linear correction is worth +2.6 points; one-bit feedback lifts the LLM to 0.716 but leaves 8-way vision at 0.132; a vision model whose head spans the token axis pays twice the inference arithmetic rather than 1%; and the socket that adapts also erodes out-of-distribution accuracy.

---

## 1. Introduction

### 1.1 Reframing the problem

On-device learning fails in three observable ways: the device gets hot, throughput halves a minute or two later, and the battery drains faster than expected. The cause is data movement, not arithmetic. An 8-bit multiply-accumulate costs about 0.1 pJ, while an off-chip DRAM access costs 640–1,300 pJ (Horowitz, 2014). Backpropagation writes activations larger than the parameters to DRAM and reads them back, so most of a step's energy goes into the round trip.

What existing lightweight adaptation reduces is **parameters and optimizer state**. LoRA trains only a socket, but to train that socket it must push the whole backbone through twice, and that pass is almost the entire DRAM traffic. MeZO removes activation storage, but it reads every parameter twice and needs a number of steps proportional to the dimension.

The user, however, is **already running that backbone.** They ask about a photo, continue a sentence, dictate a message. In that one inference the backbone weights have already come up from DRAM, the last hidden state is still in cache, and the thermal headroom up to the 45 °C envelope is what the gap between their requests has bought. The question IP-ZOA asks is this:

> **Can learning ride on cost that has already been paid?**

### 1.2 What this paper claims

1. **One inference can serve as one learning step, and the user's answer stays uncontaminated.** The backbone runs once on clean weights; the perturbation is applied only to a small socket sitting on the cached $h_t$. The perturbed logits never reach the user (verified bit by bit in Section 6.6).
2. **The extra DRAM is zero and the extra arithmetic is a few percent.** Because the perturbation's contribution to the logits lies in a rank-$2r$ subspace, $k$ probes can be threaded through **the very head streaming pass that is already building the user's answer**. The head is not read again ($+0$ bytes), and losses are accumulated tile by tile as scalars, which holds the working set at $O(kT)$. For models whose head is shared across tokens (LLM, speech, CLS-pooled ViT) the extra arithmetic is 0.04–4.6%.
3. **The dimensionality problem can be confined to the socket.** SPSA's variance grows with the parameter dimension. The socket dimension $2dr$ (128–2048 in our experiments) is $10^{-2}$ to $10^{-5}$ of the backbone dimension ($10^5$–$10^8$), and averaging $k$ probes grows the cosine as $\sqrt{k}$. The closed form $1/\sqrt{1+(P-1)/k}$ matches measurement to within 4%, so a few hundred requests a day are enough to reach the socket-backpropagation ceiling.
4. **An honest boundary.** When the head spans the token axis (our 16×16 vision toy), structured probes do not apply and the ghost branch spends twice the inference arithmetic. There the framework is not free, and we put that cost in a table rather than hide it.

---

## 2. Formulation

### 2.1 Notation and architecture

We cut the frozen backbone $P = P_{\text{tail}} \circ P_{\text{prefix}}$ at a tap point. For a user request $x$, $h = P_{\text{prefix}}(x) \in \mathbb{R}^{T\times d}$ over $T$ tokens, and

$$
\text{logits} = P_{\text{tail}}\big(h + (h A) B\big), \qquad A\in\mathbb{R}^{d\times r},\; B\in\mathbb{R}^{r\times d},
\tag{1}
$$

where $\theta = (A,B)$, the socket dimension is $P = 2dr$, and $M = AB$. We initialise $B = 0$ (hence $M=0$), so at the start the model's output is **exactly** the pretrained model's output.

We use three tap positions.

- **late**: $h$ is the last hidden state and $P_{\text{tail}}$ is only the output head (256–8,192 parameters, 0.5–16 KB in fp16). This is the configuration in which the ghost branch never leaves the cache.
- **mid**: $h$ is an intermediate state and $P_{\text{tail}}$ contains one block plus the head (4.5k–57.6k parameters). Expressivity rises, but the ghost branch has to materialise $k\times T\times d$ activations.
- **input**: $h = x$ and $P_{\text{tail}}$ is the whole network. This is the only position that can undo an input-side shift, but every probe becomes a full forward pass; Section 5.7 prices it.

### 2.2 The ghost branch: obtain a gradient, do not touch the answer

Request $t$ is processed in this order:

1. One forward pass through the frozen backbone yields $h_t$. (This cost is **what inference would have paid anyway**.)
2. The user's answer $y_{\text{main}} = P_{\text{tail}}\big(h_t + (h_t A)B\big)$ is computed with the socket's **current** values.
3. On the same $h_t$, a ghost branch that perturbs only the socket, $\pm\epsilon z$, is evaluated to obtain directional derivatives.
4. The socket takes one step. The next request's $y_{\text{main}}$ uses the updated socket.

No perturbation enters $y_{\text{main}}$. Perturbations are used only for the separate candidates in step 3, and those candidates never leave the device. Inference quality therefore degrades by **zero**, which Section 6.6 confirms bit by bit.

### 2.3 The estimators and the exact shape of their bias

Let $\mathcal{L}(\theta;x,y)$ be the loss on the signal $y$ of request $x$. One step is

$$
\hat g_1 = \frac{\mathcal{L}(\theta+\epsilon z)-\mathcal{L}(\theta)}{\epsilon}z,
\qquad
\hat g_2 = \frac{\mathcal{L}(\theta+\epsilon z)-\mathcal{L}(\theta-\epsilon z)}{2\epsilon}z,
\tag{2}
$$

with $z$ Rademacher ($\pm 1$ uniformly, $\mathbb{E}[zz^{\top}]=I$). Here $\hat g_1$ is a "one-point plus control variate" estimate; the control variate is $\mathcal{L}(\theta)$, already computed while producing the user's answer, so it is free.

**Proposition 1 (per-step bias).** Let $\mathcal{L}$ be $C^4$, with $g=\nabla\mathcal{L}$, $H=\nabla^2\mathcal{L}$, and $D^3\mathcal{L}$ the symmetric third-order tensor $T=\nabla^3\mathcal{L}$; write $T_{ppp}=\partial_p^3\mathcal{L}=\partial_pH_{pp}$. For the $p$-th coordinate of $\theta$, at every $\epsilon>0$,

$$
\mathbb{E}[\hat g_1]_p = \mathbb{E}[\hat g_2]_p
= g_p + \tfrac{\epsilon^2}{2}\partial_p\mathrm{Tr}(H) - \tfrac{\epsilon^2}{3}T_{ppp} + O(\epsilon^4).
\tag{3}
$$

Both estimators carry **one and the same bias**, and neither has a term of order $\epsilon$.

*Proof.* Taylor expansion gives
$\mathcal{L}(\theta+\epsilon z)-\mathcal{L}(\theta)=\epsilon\langle g,z\rangle+\tfrac{\epsilon^2}{2}z^{\top}Hz+\tfrac{\epsilon^3}{6}T[z,z,z]+O(\epsilon^4)$, while the symmetric difference keeps only the odd orders,
$\mathcal{L}(\theta+\epsilon z)-\mathcal{L}(\theta-\epsilon z)=2\epsilon\langle g,z\rangle+\tfrac{\epsilon^3}{3}T[z,z,z]+O(\epsilon^5)$.
Multiplying by $z$ turns the $k$-th-order term of the expansion into a moment of order $k+1$, and for symmetric $z$ **every moment of odd order vanishes**; so the even orders of $\epsilon$ drop out of the expectation and the two estimators keep the same surviving terms.
Three expectations remain. (i) $\mathbb{E}[z\langle g,z\rangle]_p=\sum_j g_j\mathbb{E}[z_pz_j]=g_p$. (ii) $\mathbb{E}[(z^{\top}Hz)z]_p=\sum_{ij}H_{ij}\mathbb{E}[z_pz_iz_j]=0$: a surviving term needs a repeated index, and each surviving pattern leaves one unpaired factor. In particular $\mathbb{E}[z_pz_p^2]=\mathbb{E}[z_p^3]=\mathbb{E}[z_p]=0$ because $z\overset{d}{=}-z$, so the diagonal $H_{pp}$ never appears and the one-point estimate has **no $O(\epsilon)$ bias** either. (iii) The cubic term needs the fourth moment of Rademacher coordinates,
$\mathbb{E}[z_iz_jz_kz_l]=\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}-2\delta_{ijkl}$, the last term carrying $z_p^4=1$ where the Gaussian Wick value would be $3$. Hence $\mathbb{E}[T[z,z,z]z_p]=\sum_{ijk}T_{ijk}(\delta_{ij}\delta_{kp}+\delta_{ik}\delta_{jp}+\delta_{ip}\delta_{jk}-2\delta_{ijkp})=3\sum_iT_{iip}-2T_{ppp}=3\partial_p\mathrm{Tr}(H)-2T_{ppp}$ by the full symmetry of $T$. The coefficient at this order is $\tfrac{\epsilon^2}{6}$ for both estimators ($\epsilon^3/6$ divided by $\epsilon$ for $\hat g_1$, by $2\epsilon$ for $\hat g_2$), which leaves $\tfrac{\epsilon^2}{2}\partial_p\mathrm{Tr}(H)-\tfrac{\epsilon^2}{3}T_{ppp}$. The next surviving term multiplies the fifth-order term of the expansion, so the remainder is $O(\epsilon^4)$ for each. $\square$

**Corollary 1 (the difference is per probe, not in expectation).** $\mathbb{E}[\hat g_1]-\mathbb{E}[\hat g_2]=0$ identically, at every $\epsilon$: the two estimators are **equally biased**, and no step size or probe budget separates them in the mean. What separates them is what a single probe sees. For a fixed $z$,
$\hat g_1(z)-\hat g_2(z)=\tfrac{\epsilon}{2}(z^{\top}Hz)z+O(\epsilon^3)$,
the even-order term that only the one-sided difference keeps. Its mean over $z$ is zero, so in the stream it enters as **per-step noise rather than bias**: the one-point directional error is set by the curvature along that probe and grows linearly in $\epsilon$, while the two-point error is $O(\epsilon^2)$. That is the whole of the difference between one point and two, and it is the one Table 20 measures.

**Verification (exhaustive enumeration, $P=16$).** On a speech socket with $d=8$, $r=1$, we took the loss to be $C^\infty$ and enumerated all $2^{16}$ Rademacher cube points to compute expectations without Monte Carlo. $H_{pp}$ and $\partial_p\mathrm{Tr}(H)$ came from second-order finite differences of the loss ($h=10^{-4}$), and $T_{ppp}$ from a five-point stencil along each coordinate ($h=10^{-3}$). The same cube checks the two identities the proof rests on: $\max_p|\mathbb{E}[(z^{\top}Hz)z_p]|=4.0\times10^{-16}$, and the fourth-moment identity above holds **exactly** over all $2^{16}$ patterns.

| $\epsilon$ | $\|\mathbb{E}[\hat g_1]-g\|$ | $\|\mathbb{E}[\hat g_2]-g\|$ | prediction | cosine | size ratio | $\|\mathbb{E}[\hat g_1]-\mathbb{E}[\hat g_2]\|$ |
|---|---|---|---|---|---|---|
| 0.03 | $9.28\times10^{-5}$ | $9.28\times10^{-5}$ | $9.30\times10^{-5}$ | 0.9996 | 0.998 | $3.2\times10^{-16}$ |
| 0.1 | $1.031\times10^{-3}$ | $1.031\times10^{-3}$ | $1.033\times10^{-3}$ | 0.9992 | 0.998 | $3.5\times10^{-16}$ |
| 0.3 | $9.44\times10^{-3}$ | $9.44\times10^{-3}$ | $9.30\times10^{-3}$ | 0.979 | 1.015 | $9.7\times10^{-16}$ |

One prediction serves both estimators, and it holds at cosine 0.9996, 0.9992 and 0.979. The two measured biases agree in absolute size to between $3.2\times10^{-16}$ and $9.7\times10^{-16}$ ($10^{-12}$ to $10^{-13}$ relative): machine zero for a quantity of $10^{-5}$, which is Corollary 1 verified rather than assumed. The $\tfrac{\epsilon}{2}\mathrm{diag}(H)$ term a Gaussian fourth moment would put in the one-point column is absent, and it is not a small term to lose: at $\epsilon=0.03$ it would be $1.4\times10^{-5}$, 15% of the bias. What is left is the $O(\epsilon^4)$ remainder, which shows as the 1.5% excess over the $\epsilon^2$ term at $\epsilon=0.3$, and the 0.2% shortfall at small $\epsilon$, the accuracy floor of the nested finite differences in $\partial_p\mathrm{Tr}(H)$.

**Why two points are needed.** The two estimators share their expectation, so the one-point estimate does not pay in bias but at every single request: there the term $\tfrac{\epsilon}{2}(z^{\top}Hz)z$ is a direction error set by the curvature along that probe, it is used once and discarded, and its size grows **linearly** in $\epsilon$. The two-point estimate cancels it for that same $z$ and leaves $O(\epsilon^2)$. Relative to the exact directional derivative for the same $z$ (60 directions averaged, Table 20), the one-point error grows about tenfold when $\epsilon$ grows tenfold, while the two-point error grows a hundredfold. On the LLM the one-point error runs $0.027\to0.058\to0.209\to0.916\to42.0$ and the two-point error $5.9\times10^{-5}\to2.8\times10^{-4}\to3.3\times10^{-3}\to0.042\to2.25$.

Both estimators share the **rank-1 projection error** $\langle g,z\rangle z-g$. Because its size scales as $1/\sqrt{P}$, the gap between one and two points is wide at the level of the directional derivative (Table 20) and narrow at the level of final accuracy (Table 1). We report the two separately.

**Why the per-step gap does not reach accuracy.** On the LLM the two estimators differ by 63× in the error of a single directional derivative at $\epsilon=10^{-2}$ and by 450× at $10^{-3}$ (Table 20), yet in the stream they finish 0.004 apart on the LLM (0.868 against 0.864) and 0.004 on diffusion (MMD 0.051 against 0.055), and on vision their intervals overlap at 0.070 (Table 1). The optimizer accounts for it: Adam divides each coordinate's step by that coordinate's own root-mean-square gradient, so a common scale factor on the estimate changes how far a step travels, not where it points. Relative to one point, the two-point estimate takes a shorter step carrying less noise of the same shape; both end near the same socket, and at a fixed budget what separates them is the effective learning rate each reaches, not the bias — which is zero for both (Proposition 1). This is also why the same fact appears twice with opposite signs: at equal probe count two points win the direction error and lose nothing in final accuracy (Table 1), while at equal ghost rows one point wins the accuracy because it converts the saved rows into updates (Table 14).

### 2.4 Variance law and sample complexity

**Proposition 2 (variance and cosine).** For Rademacher $z$ and negligible bias, the average $\hat g_k$ of $k$ probes satisfies

$$
\mathbb{E}\|\hat g_k\|^2=\|g\|^2\Big(1+\frac{P-1}{k}\Big),
\qquad
\mathbb{E}\big[\cos(\hat g_k,g)\big]=\frac{1}{\sqrt{1+(P-1)/k}}+o(1).
\tag{4}
$$

*Proof.* We have $\hat g_2=\langle g,z\rangle z+O(\epsilon^2)$ and $\mathbb{E}[\langle g,z\rangle^2 z_i^2]=
\sum_j g_j^2\mathbb{E}[z_j^2z_i^2]=\|g\|^2$, so the per-coordinate variance is $\|g\|^2-g_i^2$. Summing over $P$ coordinates gives $\mathbb{E}\|\hat g_2\|^2=P\|g\|^2$. Averaging $k$ draws has zero expected cross terms, so
$\mathbb{E}\|\hat g_k\|^2=\|g\|^2+k(P-1)\|g\|^2/k^2$. The cosine is approximated by the norm ratio of the mean vector, $\|g\|/\sqrt{\mathbb{E}\|\hat g_k\|^2}$. $\square$

**Corollary 2 (sample complexity).** Reaching cosine $\rho$ requires $k\ge (P-1)\rho^2/(1-\rho^2)$ probes. At $P=1024$, $\rho=0.3$ needs $k\approx95$ and $\rho=0.5$ needs $k\approx341$. Applying the same scheme to the whole backbone ($P\approx10^5$) needs $k\approx10^4$ for $\rho=0.3$, which two forward passes per request cannot deliver. This is why MeZO collapses on every domain (Table 1).

**Verification.** The LLM cosines in Table 21 match the prediction to within 4% (predicted 0.0765/0.293/0.522 against measured 0.0734/0.2888/0.5194; the measurement averages six repeats, so $6k$ replaces $k$). The dimension grid in Table 22 agrees as well ($P=128$: predicted 0.400, measured 0.385; $P=4096$: predicted 0.0765, measured 0.0698). **Vision alone sits at 55% of the prediction** (at $k=32$, predicted 0.398 against measured 0.212). Bias explains it: at the same $k=128$, lowering $\epsilon$ to $10^{-3}$ lifts the cosine from 0.323 to 0.490. Vision's gap therefore comes not from the structure of the estimator but from (i) the probe count and (ii) the loss scale, which forces $\epsilon$ upward.

### 2.5 Cost: why the extra DRAM is zero and the arithmetic is a few percent

For socket perturbations $Z_A\in\mathbb{R}^{d\times r}$ and $Z_B\in\mathbb{R}^{r\times d}$, let $u = hA$. For a head $W\in\mathbb{R}^{d\times V}$ shared across tokens,

$$
y_j = y_0 + \epsilon\Big[(h Z_A^j)(BW) + u\,(Z_B^j W)\Big] + O(\epsilon^2).
\tag{5}
$$

Equation (5) keeps the $O(\epsilon)$ term only. Perturbing $A$ and $B$ together leaves an $O(\epsilon^2)$ remainder — the cross term $\epsilon^2(hZ_A^j)(Z_B^jW)$, the two quadratic terms, and the curvature of the tail — which we do not carry: a probe's contribution to the logits is computed from the linear term alone. Section 6.6 prices that omission directly: for the same $Z$ the rank-1 value differs from the direct evaluation by a relative $1.3\times10^{-3}$ at $\epsilon=10^{-2}$ and $1.3\times10^{-5}$ at $\epsilon=10^{-3}$, so the approximation is of order $\epsilon^2$ and sits below the noise of the estimator at the $\epsilon$ the streams use.

**Choosing rank-1 probes,**

$$
Z_A^j = w_j s_j^{\top},\quad Z_B^j = s_j' v_j^{\top}
\;\Longrightarrow\;
(hZ_A^j)(BW) = (h\!\cdot\! w_j)\,(s_j^{\top}BW),\quad
u\,Z_B^j W = (u\!\cdot\! s_j')\,(v_j^{\top}W).
\tag{6}
$$

One probe's contribution to the logits is the **outer product of one vector along the token axis and one along the vocabulary axis**. The materials are therefore only $h\cdot w_j$ ($T$ values), $u\cdot s_j'$ ($T$ values), $q_j^{\top}=s_j^{\top}B$ ($d$ values) and $v_j$ ($d$ values); no $k\times T\times d$ intermediate is created.

**Proposition 3 (second-moment equivalence).** On the $P=2dr$-dimensional parameter space the rank-1 probe family matches full Rademacher probes in its **first two moments**: $\mathbb{E}[(w s^{\top})_{ij}]=0=\mathbb{E}[Z_{ij}]$ and
$\mathbb{E}[(w s^{\top})_{ij}(w s^{\top})_{kl}]=\mathbb{E}[w_iw_k]\,\mathbb{E}[s_js_l]=\delta_{ik}\delta_{jl}
=\mathbb{E}[Z_{ij}Z_{kl}]$.
The two families therefore induce the **same covariance operator**, and with it the same variance law for the estimate (Proposition 2); only the **arithmetic** differs.
**Higher moments are not equal.** For $Z=ws^{\top}$ with $i\ne\ell$ and $j\ne k$,
$\mathbb{E}[Z_{ij}Z_{ik}Z_{\ell j}Z_{\ell k}]=\mathbb{E}[w_i^2w_\ell^2s_j^2s_k^2]=1$, where independent Rademacher entries give $0$: every $2\times2$ block of a rank-1 probe is perfectly correlated in this fourth moment. The $\epsilon^2$ bias of Proposition 1 is precisely a fourth-moment quantity, so Proposition 3 establishes equality of the covariance operator, **not** of every moment; at finite $\epsilon$ the higher-order bias of the two families may differ. $\square$

**Arithmetic comparison.** With $T$ tokens, head width $V$, rank $r$, $k$ probes and batch 1:

| Implementation | FLOPs | Working set |
|---|---|---|
| dense probes | $2kTdV$ (+ loss $8kTV$) | $k\cdot T\cdot d$ activations + $kT V$ logits |
| structured probes, separate pass | $2k\,dV+2k\,T(d+r)+8kTV$ | $kV$ accumulators + $rV$ |
| **structured probes, fused into the head pass** | $2k\,dV+2k\,T(d+r)+8kTV$ | $O(kT)$ loss state + one tile |
| mid tap | $k\cdot$(block + head) re-reads | $kTd$ + tail |

On the LLM ($d=896$, $T=256$, $V=32000$, $k=32$) the dense scheme costs **186%** of inference (373% at kernel efficiency 0.5), and fused structured probes cost **2.3%** (4.6% on the same basis). Without structured probes neither "zero bytes" nor "a few percent" survives.

**Why fusion makes it zero bytes.** Both $v_j^{\top}W$ and $q_j^{\top}W$ touch every column of $W$, so evaluating probes separately reads the head a second time (57 MB on the LLM, 5.7% of inference traffic). But the pass that builds the user's answer $y_0=hW$ already sweeps $W$ once. Computing the probes' two inner products inside that column-tile loop, and **updating only the target logit, the running maximum and the running exponential sum per row** instead of materialising logits (online log-sum-exp), removes both the extra read and the extra accumulator. The working set becomes $3kT$ real numbers plus one column tile ($T\cdot n_b$): 1.26 MB on the LLM, inside a smartphone's 8 MB SLC. The implementation reproduces the loss of full $k\times T\times V$ materialisation to **$10^{-15}$, not merely bit-identical** (Section 6.6).

**The shape of the head decides everything.** The derivation holds only when the head uses the same $W$ for every token. In a model whose head spans the token axis and eats $Td\to V$ in one shot (our 16×16 vision toy), the perturbation does not separate along the token axis, each probe must push the whole head through again, and structured and dense probes cost the same. In that case the ghost branch spends **1× the inference arithmetic (i.e. $k$ head passes)** (Section 5.3). With a CLS-pooled ViT the same probes cost 1.2%.

**"Zero bytes" is a conditional theorem.** The claim of zero extra DRAM holds under three conditions: (i) the head is shared across tokens, (ii) probes are fused into the head pass, (iii) the working set fits in SLC. We state the conditions and record in Table 4 which domain meets which.

**What "already paid" means for an autoregressive model.** An LLM's serving pass is two different things. In **prefill** — a prompt, or a chunked prompt evaluation — the model pushes $T\gg1$ tokens through the shared head in parallel; that pass is bound by reading $W$ once, and the ghost losses of Eqs. 5–6 ride inside it. In **autoregressive decode** it serves one token at a time ($T=1$) and brings $W$ up again for each token; the head is then $2dV$ and the probe set $4kdV$, i.e. $2k=64\times$ the head at $k=32$, because every probe needs its own $BW$ and $Z_BW$ for that single token. **IP-ZOA therefore applies to prefill and is switched off during decode**: learning resumes at the next prompt or chunk evaluation, and $W$ is never read a second time for the sake of learning. The same rule fixes the unit of a request throughout this paper — every experiment uses a $T=16$ to $256$-token window, so a "request" is a prefill, and the number of learning steps is counted in prefills. For an assistant that receives one 200-token prompt a minute and then streams 300 tokens, the step budget of Section 2.4 is set by prompts, not by generated tokens; a user who chats in single-word turns gets few learning steps, and that is a limit of the framework, not an accounting choice.

### 2.6 Heat: the gap between requests is the cooling

The first-order thermal circuit is

$$
C_{\text{th}}\frac{dT}{dt} = P_{\text{inf}} + p_{\text{learn}}\Delta P_{\text{piggy}} + P_{\text{leak}}(T) - \frac{T-T_{\text{amb}}}{R_{\text{th}}},
\quad P_{\text{leak}} = P_{L0}e^{\beta(T-T_{\text{ref}})}
\tag{7}
$$

with $R_{\text{th}} = 6$ K/W, $C_{\text{th}} = 8$ J/K, $P_{L0}=0.18$ W and $\beta = \ln 3/55$ K$^{-1}$. The capacitive time constant $R_{\text{th}}C_{\text{th}}=48$ s matches the "hot after a minute or two" that is observed on real devices.

**Steady state.** If requests arrive every $\Delta t_{\text{user}}$ and cost $E_{\text{inf}}$, $E_{\text{piggy}}$ each, the average extra power is $\Delta\bar P = E_{\text{piggy}}/\Delta t_{\text{user}}$ and the steady state $T^\ast$ solves

$$
T^\ast - T_{\text{amb}} = R_{\text{th}}\big(P_{\text{inf}} + p\Delta\bar P + P_{L0}e^{\beta(T^\ast-T_{\text{ref}})}\big).
\tag{8}
$$

Linearising the leakage around $T$ gives $\Delta T_{\text{piggy}} \approx \dfrac{R_{\text{th}}\Delta\bar P}{1-\eta}$ with
$\eta := R_{\text{th}}P_{L0}\beta e^{\beta(T-T_{\text{ref}})}$, and $\eta\to1$ is the thermal runaway point. For these device constants $\eta(45\,^\circ\text{C})=0.032$ and $\eta(54\,^\circ\text{C})=0.039$, both tiny. The heat contributed by user requests is therefore an almost pure thermal-resistance problem, and leakage is a 3–4% correction.

**The gate's invariant.** The gate divides the remaining thermal headroom by $\Delta P$.

$$
p_{\text{learn}}(T) = \mathrm{clip}\!\left(\frac{(T_{\text{env}}-\delta)-T}{R_{\text{th}}\Delta P_{\text{piggy}}},\,0,\,1\right),
\qquad \delta = 0.5\ \text{K}.
\tag{9}
$$

Under continuous use (duty 1) with a fixed baseline load, $T^\ast(p)=T^\ast(0)+\frac{R_{\text{th}}p\Delta P}{1-\eta}$, so the gate selects the largest $p$ whose $p=1$ steady state does not exceed $T_{\text{env}}-\delta$ (exactly so under the linearisation). Two conditions make the invariant hold: (i) the baseline load varies more slowly than $R_{\text{th}}C_{\text{th}}=48$ s, so the gate reads a quasi-steady temperature, and (ii) $\eta<1$. Where condition (i) fails, during fast transients, the gate closes late; in the 600 s ramp measurement of Section 5.5 the peak overshoot is 0.49 K (53.92 °C with the gate, 55.07 °C without it, and the overshoot beyond the envelope is entirely the user's baseline load).

---

### 2.7 The direction-echo probe

Successive requests do not have unrelated gradients. When the same user continues the same task, the direction the socket should move in persists for several steps. Drawing $k$ fresh probes every time throws that information away and leaves variance at $O(P/k)$. There is one way to use what is left for free: **assign one probe slot to the direction of the previous estimate's exponential moving average.**

Maintain $m_{t-1} = \beta m_{t-2} + (1-\beta)\hat g_{t-1}$ as two matrices $(M_A, M_B)$ shaped like the socket, and let $w s^{\top}$, $s'v^{\top}$ be its leading rank-1 components. Let $e_t$ be the unit vector formed by normalising their sum ($\|e_t\|=1$). The probe set for request $t$ is then

$$
\mathcal{Z}_t = \{\,e_t\,\} \cup \{\,z_1,\dots,z_{k-2}\,\},\qquad z_j \sim \text{Rademacher},
\tag{10}
$$

and the estimate is

$$
\hat g_t = D_e\,e_t + \Big(\frac{1}{k-2}\sum_{j=1}^{k-2} D_j z_j\Big) - \Big\langle \frac{1}{k-2}\sum_j D_j z_j,\; e_t\Big\rangle e_t .
\tag{11}
$$

$D_e, D_j$ are the symmetric two-point directional derivatives along each direction. The last two terms project the random estimate onto the orthogonal complement of $e_t$.

**Proposition 4 (unbiasedness).** If $e_t$ is independent of the current request's probe noise, then $\mathbb{E}[\hat g_t \mid e_t] = g_t$.

*Proof.* $\mathbb{E}[D_e e_t \mid e_t] = \langle g_t, e_t\rangle e_t$, and by isotropy of the random probes ($\mathbb{E}[zz^{\top}]=I$), $\mathbb{E}[\hat g_{\text{rand}}]=g_t$, hence
$\mathbb{E}[P_\perp \hat g_{\text{rand}}] = P_\perp g_t$. The sum of the two terms is
$\langle g,e\rangle e + g - \langle g,e\rangle e = g$. $\square$

Since $e_t$ is built only from past estimates it is independent of the current request's noise. There is thus no bias and **variance alone** changes. The component along $e$ is estimated with zero error, and the orthogonal component keeps $k-2$ probes. Writing $a=\langle g_t,e_t\rangle/\|g_t\|$ for the alignment between $e$ and the true gradient, the expected one-step cosine is

$$
\cos(\hat g_t, g_t) \approx \Big(1 + (1-a^2)\frac{P-2}{k-2}\Big)^{-1/2},
\qquad\text{random: } \Big(1+\frac{P-1}{k}\Big)^{-1/2}
\tag{12}
$$

At $a=0$ the two are nearly equal (0.171 against 0.173 at $k=32$, $P=1024$), and the echo pulls ahead as $a$ grows (0.210 at $a=0.6$, 0.360 at $a=0.9$). The extra arithmetic is nil: the probe count stays at $k$, and the number of ghost rows even drops from $2k$ to $2(k-1)$. The extra memory is the two matrices $M_A, M_B$, which at $d=896$, $r=8$, fp16 come to **28 KB**. The failure mode is equally clear. If successive gradients are orthogonal then $a\approx0$ and there is no gain, and right after a task switch $e_t$ is stale and wastes two slots. Section 5.12 measures how large those effects are.

## 3. Method

### 3.1 Algorithm 1 — serving one request

```
Algorithm 1  IP-ZOA fused inference-learning step (one request)

input   x (request), y (signal: next token / user label / 1-bit feedback), A∈R^{d×r}, B∈R^{r×d}, T (temperature)
const   ε (perturbation radius), k (probes), n_b (output column tile), β (EMA), T_env (envelope)
output  user answer y_main, updated (A,B)

 1  h ← P_prefix(x)                                    ▷ the only backbone pass, paid by inference anyway
 2  u ← h A ;  y_main ← P_tail(h + u B)                 ▷ user answer: no perturbation (zero contamination)
 3  p ← clip( ((T_env−δ) − T) / (R_th ΔP_piggy), 0, 1 )   ▷ thermal gate (Eq. 9)
 4  if no signal or rand() ≥ p:  return y_main          ▷ inference only
 5  (optional) m ← β m + (1−β) ĝ_{t−1};  e ← lead-rank1(m)/‖·‖  ▷ echo slot (Sec. 2.7); omit if β=0
 6  for j = 1..k:  (w_j, s_j, s'_j, v_j) ← Rademacher   ▷ with echo, j=1 is (w_1 s_1^T, s'_1 v_1^T)/‖·‖ = e
 7  a_j[t] ← h_t·w_j ;  b_j[t] ← u_t·s'_j               ▷ T values each, d-dimensional inner products
 8  (m₀, ℓ₀, ρ₀)[t] ← (−∞, 0, 0)                       ▷ online LSE state of the user logits
 9  (m_j^±, ℓ_j^±, ρ_j^±)[t] ← (−∞, 0, 0)               ▷ online LSE state of the ghost logits, O(kT)
10  for column tile c = 1..⌈V/n_b⌉:                    ▷ γ: the very head pass that builds the user answer
11      W_c ← W[:, c]                                  ▷ head tile loaded once (never re-read)
12      for j = 1..k:
13          σ_j ← (s_j^T B) W_c ;  ν_j ← v_j^T W_c       ▷ 2·d·n_b, once per tile
14      for token t:
15          z₀ ← h_t · W_c                             ▷ 2·d·n_b, user logits
16          (m₀, ℓ₀)[t] ← online-LSE( (m₀, ℓ₀)[t], z₀ )
17          if y_t ∈ c:  ρ₀[t] ← z₀[y_t]
18          for j = 1..k:
19              δ ← ε ( a_j[t] σ_j + b_j[t] ν_j )      ▷ rank-1 contribution, no k×T×d materialisation
20              (m_j^+, ℓ_j^+)[t] ← online-LSE( ·, z₀ + δ )
21              (m_j^−, ℓ_j^−)[t] ← online-LSE( ·, z₀ − δ )
22              if y_t ∈ c:  ρ_j^±[t] ← z₀[y_t] ± δ[y_t]
23  L_main ← mean_t( m₀[t] + log ℓ₀[t] − ρ₀[t] )      ▷ user loss (control variate)
24  L_j^±   ← mean_t( m_j^±[t] + log ℓ_j^±[t] − ρ_j^±[t] )
25  if echo:   D_e ← (L_1^+ − L_1^−)/(2ε);  ĝ_rand ← (1/(k−2)) Σ_{j≥2} (…)    ▷ Eq. 11
26            ĝ ← D_e e + ĝ_rand − ⟨ĝ_rand, e⟩ e          ▷ unbiased, Table 16
27  else:      ĝ ← (1/k) Σ_j (L_j^+ − L_j^−)/(2ε) · (w_j s_j^T, s'_j v_j^T)   ▷ Tables 1 and 13
28  (A,B) ← Adam( (A,B), ĝ )                            ▷ coordinate-wise normalisation
29  if anchor monitor (Sec. 3.3) violated:  (A,B) ← window minimum,  lr ← 0.85 lr
```

A request that does not execute step 4 (no signal, gate closed) is served and nothing else. The framework therefore **does not change one line of the inference path**. Lines 10–22 finishing inside a single tile is the whole cost argument: γ is the loop that builds the user's answer, and the ghost losses add three scalars ($m,\ell,\rho$) per token update inside that loop. So $W$ is never re-read and no $k\times T\times V$ logits are materialised. The implementation (`piggyback.ghost_step_stream`) confirms this to **$10^{-15}$, not merely bit for bit**, in Section 6.6.

### 3.2 Signal sources

We use three.

- **Self-supervision**: the next token for an LLM (the user's own input is the label), the noise-prediction target for diffusion.
- **User feedback**: the corrected label or the accept/reject decision, in classification domains. In experiments the signal is the label, modelled with arrival probability $p_{\text{signal}}$ and corruption probability $p_{\text{noise}}$.
- **Mixed**: requests without a signal skip learning and only infer (the step-4 branch).

### 3.3 Drift guard

An anchor is the hidden state of a sample whose **self-consistency has been confirmed**: on a request that carries a signal, if the current socket's prediction matches the label, we push $h$ and $y$ into an SRAM ring buffer (32–256 entries). Because $h$ is stored, monitoring runs with the socket and head alone, without the backbone. Two monitors run on that buffer and a third reads the raw inputs; Section 6.4 measures all three. A **loss monitor** compares the anchor loss with a baseline and rolls back when it rises past a tolerance. A **correctness monitor** (v5) counts how many of 64 anchors the socket now predicts wrong, compares that count with a rolling baseline of the last twelve checks, and, when it exceeds the rolling minimum by 2 for two consecutive checks, rolls the socket back to the least-error state inside that twelve-check window and multiplies the learning rate by 0.85. The rollback is bounded (it never returns to a state further back than the window) and the learning rate recovers by 2% a step. Neither monitor sees a label; both need only $h$ and $y$ of confirmed samples.

**The third monitor (v6): the input distribution.** Both monitors above watch the *served decision*, so both answer a genuine change of task exactly as they answer damaged feedback, by rolling back. The two causes are separable without touching a label, because a change of task moves the input distribution and label damage does not. v6 therefore adds a monitor that reads the raw input $x$ alone — not the label, not the model's output — at a cost of a few dozen bytes per request and no extra pass, since the request already carries $x$: a ring of the last 128 feature vectors, characterised for token inputs as the bigram co-occurrence histogram of an adjacent pair (32×32 bins) over the 16-token sequence, compared by total variation $\tfrac{1}{2}\sum|p-q|$, and for continuous inputs (the 13 formants of the speech domain) as the raw feature vector, compared by the mean-shift Hotelling $T^2$ of each dimension. The reference is a pool of the first 384 requests (3×128), collected before any threshold exists, and the null distribution is a bootstrap **inside that pool only** (400 draws of 128 requests against the remaining 256), which sets $\text{thr}=\max(\text{mean}+6\,\text{sd},\,1.45\,\text{mean})$; no constant is tuned on the test stream. A statistic over the last 128 requests above the threshold in two consecutive audits (one audit every 25 requests) is a shift. The response to a shift is the opposite of a rollback: the guard **releases** it — anchors and the twelve-check window are dropped, the reference is replaced by the new stream, the threshold is re-calibrated, and anchors are re-collected from the new stream under the unchanged self-consistency rule (only samples the current socket predicts correctly), so a damaged label stream cannot refill the buffer while a genuine new task can. When accuracy falls with the input distribution intact, the v5 rule runs unchanged. Because the monitor is inert until $P(x)$ actually moves, v6 is a strict superset of v5 rather than a replacement, and Section 6.4 measures that it loses nothing on the way.

---

## 4. Experimental setup

- **Four domains** (all procedurally generated offline corpora; no server, no external data):
  - Vision: 16×16 8-way stroke classification. Base `clean` → target `thinInvert` (inverted thin strokes, a large distribution shift), OOD `blurWide`. **The head spans the token axis** (16×64 → 8), which matters for how the cost is read.
  - LLM: vocabulary 32, length 16, a family of token-transition permutations. Base `L1` → target `L5` (nine permuted variants, new knowledge), OOD `L6` (18 variants). The head is shared across tokens (64→32).
  - Diffusion: two-dimensional 8-ring → `tight` (radius 0.55), 60-step DDPM, MMD (lower is better), OOD `tworing`.
  - Speech: 13th-order formants, six-phoneme speaker mixture. Base `S1` → target `S4` (mixing coefficient 1.35), OOD `S7` (2.30).
- **Common**: $d=64$ (diffusion 128), $r=8$ ($P=1024$/$2048$), late tap, batch 1, 2,000 requests, $k=32$ probes, $\epsilon=10^{-2}$. The Adam learning rate is chosen per domain and per method (vision 0.1, LLM 0.01, diffusion 0.003, speech 0.003–0.01) from **the same grid** $\{3\cdot10^{-3},10^{-2},3\cdot10^{-2},10^{-1}\}$ for every method.
- **Seeds**: the learning rate is selected on two separate development seeds (98, 99); we report mean ± standard deviation and the 95% confidence interval ($t$ distribution) over **seven** seeds, 0–6. With three seeds the vision socket-backpropagation ceiling appeared to be 0.921; with seven it is 0.869 ± 0.086. Had we not added seeds we would have discussed the gap against an inflated ceiling.
- **Baselines**: No-Adapt (inference only), one-point with control variate ($k=64$, so that the row count matches), **two-point (ours, $k=32$)**, socket backpropagation (the exact socket gradient per request, the ceiling for the estimator), full backpropagation (offline batches of 32, 300 steps = 9,600 samples, the expressivity ceiling), MeZO (whole backbone, two forward passes per request, 2,000 requests).
- **One real-model run**: separately from the four generated domains, Section 5.13 puts the same two-point estimator on frozen distilgpt2 (82M parameters, $d=768$, $V=50257$) served through onnxruntime, on real text, with the self-supervised next token as the only signal.

---

## 5. Results

### 5.1 Learning from the request stream in four domains

**Table 1. Performance after 2,000 requests (mean ± standard deviation over 7 seeds)**

| Domain | Metric | No-Adapt | 1-point | **2-point (ours)** | Socket BP | Full BP | MeZO |
|---|---|---|---|---|---|---|---|
| Vision | accuracy ↑ | 0.109 | 0.776 ± 0.064 | **0.706 ± 0.090** | 0.869 ± 0.086 | 1.000 | 0.109 |
| LLM | accuracy ↑ | 0.656 | 0.868 ± 0.003 | **0.864 ± 0.002** | 0.871 ± 0.001 | 0.872 | 0.019 ± 0.025 |
| Diffusion | MMD ↓ | 0.108 | 0.051 ± 0.003 | **0.055 ± 0.005** | 0.054 ± 0.007 | 0.048 ± 0.001 | 0.191 |
| Speech | accuracy ↑ | 0.486 | 0.485 ± 0.006 | **0.474 ± 0.017** | 0.441 ± 0.040 | 0.514 ± 0.002 | 0.269 ± 0.017 |

**Table 2. Out-of-distribution performance under the same conditions (mean ± standard deviation over 7 seeds)**

| Domain | No-Adapt | 1-point | 2-point | Socket BP | Full BP |
|---|---|---|---|---|---|
| Vision (`blurWide`) | 0.199 | 0.058 ± 0.055 | 0.041 ± 0.019 | 0.039 ± 0.022 | 0.270 ± 0.022 |
| LLM (`L6`) | 0.337 | 0.280 ± 0.004 | 0.277 ± 0.002 | 0.287 ± 0.002 | 0.291 |
| Diffusion (`tworing`) | 0.077 | 0.051 ± 0.002 | 0.054 ± 0.003 | 0.060 ± 0.009 | 0.065 ± 0.001 |
| Speech (`S7`) | 0.197 | 0.233 ± 0.011 | 0.226 ± 0.009 | 0.230 ± 0.013 | 0.307 ± 0.002 |

The half-width of the 95% confidence interval ($t$ distribution) for the proposed method is 0.083 on vision, 0.002 on the LLM, 0.005 on diffusion and 0.016 on speech. The LLM and diffusion are very stable across seeds (standard deviation at or below 0.01); vision and speech are dominated by the variance of the request stream itself (socket backpropagation on vision has 0.086 as well, so the variance there belongs to the task, not to the method).

Four readings.

1. **On the LLM and diffusion the proposed method reaches the socket-backpropagation ceiling** (0.864 against 0.871, with 95% intervals of 0.002 and 0.001, so the difference is significant but 0.007 wide; 0.055 against 0.054). What remains comes from the expressivity of the tap, not from the estimator, and the distance to full backpropagation is under one point. This is reached from the request stream alone, with no bundle shipped from a server.
2. **On vision, two points score below one point** (0.706 against 0.776; the 95% intervals overlap). With three seeds the difference was 0.033 and with seven it widened to 0.069, yet the two intervals still overlap. What matters is that both are **probe-starved**: Section 5.2 shows that doubling the rows lifts two points to 0.830 and one point to 0.793. The vision numbers in Table 1 are a limit of budget, not of the estimator.
3. **Speech does not learn.** Every method lands near the baseline. That socket backpropagation (0.441) sits below no-adaptation (0.486) says the socket has nothing to do in this domain; Section 5.7 separates the causes.
4. **MeZO's collapse reproduces.** The LLM ends at 0.019 ± 0.025 (0.004–0.072 depending on seed), effectively random, exactly as Corollary 2 of Proposition 2 predicts.

**Convergence (requests).** The LLM is already at 0.84 by request 200 (97% of its final value), diffusion reaches 0.072 by request 600 (final 0.055), and vision plateaus around request 1,200. A user who runs 300 inferences a day finishes LLM adaptation **within a day**.

![Learning curves](figures/curves.png)

*Figure 1. Accuracy against the number of requests (MMD for diffusion). Thick lines are the 7-seed mean, bands the 95% interval. On vision the bands of two points and one point overlap heavily, and the socket-backpropagation band is wide too: the request stream in this domain is itself noisy.*

### 5.2 Vision: the gap was probe count, not the estimator

The "0.70 against 0.92" gap on vision invites the reading that the estimator is limited. Re-measuring with seven seeds and widening the grid split the cause into three parts: probe count, $\epsilon$ bias and optimizer smoothing.

**Table 3. Vision configuration grid (2,000 requests, $r=8$, $\epsilon=10^{-2}$, $\mathrm{lr}=0.1$ unless stated)**

| Configuration | Ghost rows/request | Accuracy | OOD | Seeds |
|---|---|---|---|---|
| 2-point $k=32$ | 65 | 0.706 ± 0.090 | 0.041 | 7 |
| **2-point $k=64$** | **129** | **0.830 ± 0.059** | 0.031 | 7 |
| 2-point $k=128$ | 257 | 0.774 ± 0.165 | 0.043 | 7 |
| 2-point $k=256$ | 513 | 0.790 ± 0.092 | 0.046 | 3 |
| 2-point $k=128$, $\epsilon=10^{-3}$ | 257 | 0.816 ± 0.109 | 0.016 | 7 |
| 2-point $k=64$, $\epsilon=10^{-3}$ | 129 | 0.794 ± 0.038 | 0.037 | 7 |
| 2-point $k=32$, $\epsilon=10^{-3}$ | 65 | 0.635 ± 0.108 | 0.089 | 5 |
| 2-point $k=128$, $\beta_1=0.99$ | 257 | 0.822 ± 0.112 | 0.054 | 5 |
| 2-point $k=128$, $\beta_1=0.999$ | 257 | 0.757 ± 0.038 | 0.041 | 3 |
| 2-point $k=128$, $\mathrm{lr}=0.03$ | 257 | 0.784 ± 0.092 | 0.038 | 5 |
| 2-point $k=128$, orthogonal frame | 257 | 0.835 ± 0.016 | 0.067 | 3 |
| 2-point $k=128$, $r=16$ | 257 | **0.846 ± 0.061** | 0.023 | 5 |
| 2-point $k=32$, 16 requests accumulated | 65 | 0.656 ± 0.087 | 0.069 | 5 |
| 1-point $k=64$ | 65 | 0.761 ± 0.068 | 0.060 | 5 |
| 1-point $k=128$ | 129 | 0.793 ± 0.165 | 0.038 | 5 |

Readings.

1. **Row count dominates.** Going from 65 to 129 rows takes 0.706 to 0.830 (intervals separate). At 129 rows the score is 96% of the socket-backpropagation ceiling of 0.869. Beyond 257 rows seed variance grows and the mean stops rising (at $k=128$ one seed collapses to 0.418).
2. **$\epsilon$ and $k$ interact.** At small $k$, $\epsilon=10^{-2}$ is better (0.706 against 0.635); at large $k$, $10^{-3}$ lowers the mean slightly but is steadier ($k=128$: 0.816 ± 0.109 against 0.774 ± 0.165, worst seed 0.654 against 0.418). Once variance falls, the curvature bias shows, and then $\epsilon$ must come down, exactly as Proposition 1 predicts.
3. **Smoothing is not free.** $\beta_1=0.99$ removes the worst seed at $k=128$ and lifts the mean from 0.774 to 0.822, but $0.999$ puts it back to 0.757 (updates become too slow). $\mathrm{lr}=0.03$ brings no gain.
4. **Accumulating 16 requests hurts.** It cuts 2,000 requests down to 125 updates and ends at 0.656. The variance reduction does not buy enough updates. At the same budget, more probes is the better buy.
5. **An orthogonal frame reduces variance without raising the mean.** 0.835 ± 0.016 over three seeds, far more reproducible than independent Rademacher at the same $k$ (±0.165). Frame orthogonalisation leaves a bias in the rank-1 family (it is unbiased only over the frame average), so the theoretical gain is capped at $O(k/P)\approx3\%$; what we obtained is stability rather than mean.
6. **Raising the rank is better.** At $k=128$, $r=16$ gives 0.846 ± 0.061, the best cell in this grid. The socket dimension doubles and the cosine drops by $\sqrt2$, but the expressivity ceiling rises with it and the net is a gain.

![Vision grid](figures/vision_sweep.png)

*Figure 2. Left: accuracy against ghost rows per request (95% intervals); at 129 rows it reaches 96% of the ceiling. Right: direction cosine. The dotted line is the prediction of Proposition 2 (six repeats per request, $P=1024$); vision measures below it because of $\epsilon$ bias, and recovers from 0.323 to 0.490 at $\epsilon=10^{-3}$.*

### 5.3 Cost: the corrected accounting

Every number in this section was re-derived from scratch with exp2b_cost.py. Two mistakes are easy to make when costing this scheme: (i) charging nothing for the head re-read that an unfused structured probe needs, and (ii) costing a dense probe as a single row of the head ($2dV$). In fact (i) without fusion the head is read once more (57 MB on the LLM, 5.7%), and (ii) a dense probe pushes $k\cdot T$ rows through the head, which is 186% (373% at kernel efficiency 0.5). The table below carries the corrected values.

**Table 4. Extra cost per request (structured probes, $k=32$, late tap, fp16, kernel efficiency 0.5)**

| Domain | Head | Inference traffic | Ghost extra DRAM | Extra FLOP | Extra time | Extra energy | Working set |
|---|---|---|---|---|---|---|---|
| LLM (494M) | token-shared | 999 MB | **0 B** | +4.6% | +4.3% | +4.1% (15.3 mJ) | 1.26 MB |
| Diffusion (300M) | token-shared | 610 MB | **0 B** | +0.04% | +0.04% | +0.04% (0.33 mJ) | 4.52 MB |
| Speech (8M) | token-shared | 16.3 MB | **0 B** | +0.90% | +0.21% | +0.57% (0.01 mJ) | 0.32 MB |
| Vision (22M) | **spans tokens** | 45.8 MB | 0 B (fused) / 24 MB (unfused) | **+112.9%** | +80.1% | +99.5% (13.4 mJ) | 19.4 MB |
| Vision (CLS assumed) | token-shared | 45.8 MB | **0 B** | +1.17% | +0.83% | +1.00% (0.13 mJ) | 55 KB |

Under the same conditions we costed three more implementations.

- **Dense probes (LLM)**: $k\cdot T$ rows pass through the head for **+373% FLOP** and a 59.9 MB working set (seven times the SLC), spilling 50.3 MB to DRAM. Structured probes are the device that turns that 373% into 4.6%.
- **Unfused structured probes (LLM)**: one more read of the head, **+5.74% traffic**. Without fusion there are no zero bytes.
- **Mid tap (LLM)**: 131 MB per request (+13.1%) re-read. Tap position is the trade between expressivity and bytes (Section 6.3).

The vision row is the only warning in this table. The 16×16 toy spans the token axis at the head, so structured probes do not apply, and the accuracy of Section 5.2 is therefore **bought with twice the inference arithmetic** (+226% at 129 rows). The same accuracy from a CLS-pooled head would cost +1.2%. The cost of that domain is a property of the model's head, not of the algorithm, and we do not use vision as evidence for "free".

### 5.4 Heat: intermittent and continuous use

**Table 5. Extra steady-state temperature $\Delta T$ by request interval (gate off, $k=32$)**

| Request interval | LLM | Diffusion | Speech | Vision (spanning head) |
|---|---|---|---|---|
| 1 hour | 0.03 mK | 0.0 mK | 0.0 mK | 0.02 mK |
| 10 min | 0.16 mK | 0.0 mK | 0.0 mK | 0.14 mK |
| 2 min | 0.78 mK | 0.02 mK | 0.0 mK | 0.69 mK |
| 30 s | 3.14 mK | 0.07 mK | 0.0 mK | 2.74 mK |
| 5 s | 18.8 mK | 0.40 mK | 0.02 mK | 16.5 mK |
| 2 s | 47.1 mK | 1.01 mK | 0.04 mK | 41.1 mK |

Running the heaviest model (the LLM) every 30 seconds costs 3.1 mK, and every 2 seconds 47 mK. Both are below a tenth of what a user can feel (0.5 K). Vision is a different order of magnitude because of its spanning head (2.7 mK at 30 s), but still in mK. The problem there is arithmetic, not temperature.

Conversely, **continuous generation at duty 1** turns the relative overhead directly into heat.

**Table 6. Extra temperature under continuous generation (duty 1; energy overhead from Table 4)**

| Domain | Overhead | 1 W base | 2 W | 3 W | 4 W | 5 W |
|---|---|---|---|---|---|---|
| LLM | 4.08% | 0.251 K | 0.505 K | 0.760 K | 1.018 K | 1.280 K |
| Vision (spanning head) | 99.5% | 6.14 K | 12.35 K | 18.66 K | 25.11 K | 31.74 K |
| Speech | 0.57% | 0.035 K | 0.070 K | 0.106 K | 0.142 K | 0.178 K |
| Diffusion | 0.04% | 0.002 K | 0.005 K | 0.007 K | 0.010 K | 0.012 K |

### 5.5 The gate

The gate responds linearly to the remaining headroom. On the LLM (4.08% overhead) with a 1 W or 2 W baseline it sits at $p_{\text{learn}}=1$ (headroom to spare); by a 3 W baseline $T_{\text{base}} = 46.8\,^\circ$C has already crossed the envelope, so $p=0$. The gate thus closes **only when the heat it adds would push past the envelope**.

**Table 7. Gate by baseline load (LLM, $k=32$)**

| Baseline power | Extra power | $T_{\text{base}}$ | Gate off | $\Delta T$ | $p_{\text{learn}}$ | Gate on |
|---|---|---|---|---|---|---|
| 1.0 W | 40.8 mW | 34.40 °C | 34.65 °C | 251 mK | 1.00 | 34.65 °C |
| 2.0 W | 81.6 mW | 40.57 °C | 41.08 °C | 505 mK | 1.00 | 41.08 °C |
| 3.0 W | 122.4 mW | 46.77 °C | 47.53 °C | 760 mK | 0.00 | 46.77 °C |
| 4.0 W | 163.2 mW | 52.99 °C | 54.01 °C | 1.02 K | 0.00 | 52.99 °C |
| 4.6 W | 187.7 mW | 56.74 °C | 57.91 °C | 1.17 K | 0.00 | 56.74 °C |

A scenario in which the baseline rises from 1 W to 4.5 W over ten minutes (900 s integration, $\delta=0.5$ K):

**Table 8. Peak temperature and learning fraction in the ramp scenario**

| Domain | Gate | Peak temperature | Learning fraction ($\bar p$) | First close |
|---|---|---|---|---|
| LLM | off | 55.07 °C | 1.00 | — |
| LLM | on | 53.92 °C | 0.40 | 350 s |
| Speech | off | 54.08 °C | 1.00 | — |
| Speech | on | 53.92 °C | 0.43 | 384 s |
| Vision (spanning head) | off | **82.24 °C** | 1.00 | — |
| Vision (spanning head) | on | 53.92 °C | 0.16 | 61 s |

The honest reading: in all three cases the device ends up near 54 °C **regardless of the gate**. That heat is produced by the user's baseline work, and all we can remove is our own 0.5 K. What the gate actually guarantees is the invariant "no added heat near the envelope", and the price is that in an already hot stretch it forgoes learning opportunities (a learning fraction of 0.40). In the normal operating range ($T \le 42\,^\circ$C) $p=1$, so nothing is lost.

The vision row shows why the gate exists. In a configuration with 100% energy overhead, without the gate the ramp peaks at **82 °C** (and what the user feels there is the heat of learning), while with the gate it closes at 61 s and stops at 53.92 °C. The learning fraction falls to 0.16, and that is what the design means by "a configuration that is not free does not pretend to be".

### 5.6 OOD retreat: can it be undone?

The socket loses OOD accuracy as it adapts to the target task. To separate (i) runaway of the socket from (ii) an inevitability of adaptation, we applied two regularisers and drew the ID–OOD plane. Weight decay applies $A\leftarrow(1-\lambda)A$ at every update; the norm cap projects $AB$ onto a ball of radius $\tau$ (with a spectral cap alongside).

**Table 9. ID–OOD frontier (vision $k=64$, LLM $k=32$, 4 seeds)**

The ID values in Table 9 come from a different run than Table 3 (evaluation every 200 requests, four seeds). They differ from Table 3 by about 0.02 at the same setting, and both lie inside the seed standard deviation of 0.06.

| Domain | Regulariser | ID | OOD | $\|M\|_F$ |
|---|---|---|---|---|
| Vision | none | 0.853 | 0.028 | 4637 |
| Vision | decay $10^{-4}$ | 0.698 | 0.065 | 4259 |
| Vision | decay $10^{-3}$ | 0.631 | 0.053 | 1993 |
| Vision | $\|\cdot\|_F\le400$ | 0.234 | 0.076 | 400 |
| Vision | $\|\cdot\|_F\le100$ | 0.190 | 0.167 | 100 |
| Vision | $\|\cdot\|_F\le25$ | 0.166 | 0.257 | 25 |
| Vision | spectral $\le20$ | 0.141 | 0.219 | 42.8 |
| Vision | spectral $\le5$ | 0.127 | 0.330 | 9.8 |
| LLM | none | 0.865 | 0.276 | 32.2 |
| LLM | decay $10^{-3}$ | **0.866** | **0.283** | 18.9 |
| LLM | decay $10^{-2}$ | 0.852 | 0.297 | 8.9 |
| LLM | $\|\cdot\|_F\le12$ | 0.863 | 0.290 | 12.0 |
| LLM | $\|\cdot\|_F\le4$ | 0.793 | 0.297 | 4.0 |
| LLM | spectral $\le4$ | 0.841 | 0.305 | 7.3 |
| LLM | spectral $\le1$ | 0.664 | 0.337 | 1.3 |

- **Vision's frontier is steep.** Restoring OOD to the no-adaptation level (0.199) costs ID down to 0.19. Vision's OOD loss is therefore not runaway but **adaptation itself** (the displacement it needs is $\|M\|_F\approx4600$).
- **The LLM has a free improvement.** Decay $10^{-3}$ and $\|M\|_F\le12$ hold ID and raise OOD. The LLM socket needs only a small displacement (32), so trimming the norm a little improves generalisation.
- Conclusion: regularisation should be set **after looking at the displacement a domain needs**. Where the displacement is small (LLM) it can be applied unconditionally; where it is large (vision) the frontier is too steep to leave a choice.

![ID–OOD frontier](figures/pareto.png)

*Figure 3. The ID–OOD plane. Dotted lines mark the no-adaptation level. On the LLM (right), decay $10^{-3}$ and $\|\cdot\|_F\le12$ sit above and to the right of the baseline.*

### 5.7 Speech: why it fails, and what an input tap costs

The speech target multiplies the input by a speaker matrix $S=(1-\lambda)I+\lambda\,\mathrm{MIX}$ ($\lambda=1.35$), after which noise $\sigma=0.22$ is added. Prototype norms are 0.55, so the noise norm is 0.79, larger than the signal. The task sits **next to the regime where observation noise dominates**.

**Table 10. Ceilings and costs of each position on speech (2,000 requests; socket backpropagation uses exact gradients over 1,500 requests)**

| Configuration | Parameters | Forward passes per learning step | Tail re-read | Accuracy | OOD |
|---|---|---|---|---|---|
| No-Adapt | — | 1 | 0 | 0.486 | 0.197 |
| late socket, 2-point $k=32$ | 1,024 | 1 | 0.75 KB | 0.474 | 0.226 |
| late socket, exact gradient | 1,024 | 1 | 0.75 KB | 0.409 | 0.224 |
| mid socket, exact gradient | 4,480 | 1+ | 8.75 KB | 0.433 | 0.244 |
| full fine-tuning (9,600 samples) | 8M | offline | — | **0.514** | 0.307 |
| input tap $r=1$, exact gradient | 26 | 1 | 16.3 MB | 0.486 | 0.232 |
| input tap $r=4$, exact gradient | 104 | 1 | 16.3 MB | 0.445 | 0.277 |
| input tap $r=13$, exact gradient | 338 | 1 | 16.3 MB | 0.429 | 0.271 |
| input tap $r=8$, 2-point $k=1$ (3 forward passes) | 208 | 3 | 49 MB | 0.488 | — |
| input tap $r=8$, 2-point $k=4$ (9 forward passes) | 208 | 9 | 147 MB | 0.476 | — |
| input tap diagonal $r=1$, 2-point $k=1$ | 13 | 3 | 49 MB | 0.471 | — |

Readings.

1. **The ceiling of this domain is 0.514.** Fine-tuning the whole model on 9,600 samples buys +2.8 points. "The late socket reaches 0.474" is therefore not a failure but **a gain near zero in a domain whose ceiling is three points**.
2. **The input tap does not buy those three points.** Even a full-rank ($r=13$) correction that inverts the speaker matrix, given **with the exact gradient**, scores 0.429, below no-adaptation. The inverse amplifies the noise by 5.3$\times$, not by 1.4–2$\times$ as an earlier draft estimated ($\|\mathrm{inv}(S)\|_2 = 5.29$; Table 11 measures it). Undoing the speaker shift does not restore the signal; it amplifies the noise.
3. **Random estimation does worse.** Input-tap probes are full forward passes, so $k=1$ costs three passes and $k=4$ costs nine (49–147 MB of extra DRAM). Paying that still yields 0.471–0.488, indistinguishable from the baseline. With the learning rate of the $k=1$ era ($10^{-2}$) the run rose to 0.516 early on and then collapsed to 0.31: driving Adam on a cosine-0.07 estimate in 208 dimensions accumulates noise, just as the cosine law says.
4. **Conclusion.** We hold to the late tap for economy as much as for geometry. When an input-side shift is suspected, first measure (i) whether that shift destroyed information (the full fine-tuning ceiling), and (ii) only pay 3–9 forward passes when the ceiling is high enough. This domain fails at (i) already.

**The cause, measured.** The speaker matrix has singular values from 0.730 down to 0.189 (condition number 3.86), so its inverse has $\|S^{-1}\|_2 = 5.29$ ($\|S^{-1}\|_F = 10.66$, $\det S = 8.5\times10^{-6}$): in the worst direction a *perfect* correction multiplies the observation noise by 5.3 ($28\times$ in variance). The correction and the noise amplification are the same operator, which is why no amount of fitting recovers the signal. Table 11 separates the two.

**Table 11. Speech: accuracy against observation noise (4,000 samples, identical backbone; $\sigma=0.22$ is the task's own level)**

| $\sigma$ | No correction | $S^{-1}$ (algebraic inverse) | MMSE (population-optimal linear) | Base speaker S1, same noise |
|---|---|---|---|---|
| 0.00 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.11 | 0.744 | 0.652 | 0.785 | 0.989 |
| **0.22 (actual)** | **0.448** | **0.393** | **0.474** | 0.820 |
| 0.31 | 0.358 | 0.319 | 0.370 | 0.662 |

1. **With no noise the input correction is exact** (1.000). The warp is not the problem; the noise is.
2. **The algebraic inverse is 5.5 points worse than doing nothing** (0.393 against 0.448). Undoing the shift costs more than leaving it, as the Table 10 readings above already showed.
3. **Even the best linear correction has no room.** The population-optimal (MMSE) map, which no one-shot estimator can beat in expectation, adds **+2.6 points** (0.448 → 0.474). So "learn the warp better" is bounded at 0.474, against 0.514 for full fine-tuning of the whole model: the input side is structurally blocked in this domain, not under-trained.
4. **Rank truncation does not help either.** Keeping the leading $r = 1, 2, 4, 6, 8, 10, 13$ singular directions scores 0.182, 0.194, 0.229, 0.266, 0.293, 0.345 and 0.409. The inverse needs all thirteen ranks, and those are exactly the ranks that amplify the noise.
5. **No hyperparameter recovers it.** Input-tap zero-order learning at 1,500 requests and three seeds stays inside **0.455–0.461** for every combination of $\epsilon\in\{3\cdot10^{-4},10^{-3},3\cdot10^{-3},10^{-2}\}$, $k\in\{1,4,16\}$, $\mathrm{lr}\in\{3\cdot10^{-4},10^{-3},3\cdot10^{-3}\}$, echo alignment and 4-request accumulation (0.4567). Capacity is worse, not better — late $r=8,16,32$: 0.409, 0.401, 0.355; mid $r=16,32$: 0.396, 0.345; input $r=8,13$: 0.428, 0.429 — because a single-sample update's variance grows with the parameter count. Overfitting is excluded (final train accuracy 0.432–0.517 against test 0.419–0.452), and unsupervised whitening with recolouring scores 0.4485 against 0.4605 for doing nothing: matching second moments does not align class means.
6. **What this settles.** The input tap fails because the operator that removes the speaker warp is the operator that amplifies the noise, by a factor fixed by the data-generating process and not by the optimiser. That is why this section reports a diagnosis instead of a tuning table, and it tells the next user when an input tap is worth 3–9 forward passes: only for a warp whose $\|S^{-1}\|_2$ is small against the noise it will meet.

### 5.8 Measured time and memory

Separately from the model-based costing we profiled the reference implementation (peak tracemalloc, `perf_counter`, averages over 25–60 runs per request).

**Table 12. Time per request and peak memory of the reference implementation (LLM, $T=16$, $d=64$, $V=32$, $k=32$)**

| Implementation | Time | Time ratio | Peak memory | Memory ratio |
|---|---|---|---|---|
| Inference only | 0.41 ms | 1.00 | 215 KB | 1.00 |
| Dense probes | 2.70 ms | 6.6 | 2156 KB | 10.0 |
| Structured probes ($k\times V$ accumulators) | 2.87 ms | 7.0 | 375 KB | 1.74 |
| Fused streaming ($O(kT)$) | 4.06 ms | 9.9 | **215 KB** | **1.00** |
| Socket backpropagation | 1.37 ms | 3.3 | — | — |

- **Memory behaves as designed.** Dense probes use 2156 KB ($=k\cdot T\cdot d\cdot V$ logits) while fused streaming uses 215 KB, the same as inference. The $k\times V$ accumulator variant sits at 375 KB, also as expected.
- **Time does not show the design.** In the numpy implementation the Python loop per probe costs more than the arithmetic, so the structured and fused paths are slower than dense. We checked the arithmetic advantage separately on a synthetic benchmark: at a head of $d=256$, $V=4096$, $T=64$, $k=32$, dense needs 8.72 GFLOP and structured 0.14 GFLOP (**63.7×**), yet wall-clock is 116.4 ms against 80.5 ms (1.4×). BLAS runs 8.7 GFLOP at 75 GFLOPS while the structured path is bound by Python calls. **The arithmetic saving is real, but it only becomes time when the kernel is fused** — the limit of this section, which Section 5.9 removes with a C kernel (fusion beat non-fusion at every grid point).
- **The transferable number is the marginal cost per row.** One LLM tail row costs 6.5 µs, i.e. 0.4 µs for a token to pass through the head (1.8% of the 22 µs a token of inference costs). Running 65 rows densely makes that 1.2× and 129 rows 2.4×, the same order as the dense cost in Table 4.

---

### 5.9 C kernel wall-clock: past the limit of Python overhead

The timings in Section 5.8 were tied to numpy calls and did not show the design. We therefore rewrote the kernel in C (`fused_bench.c`, 507 lines). Four paths perform **the same arithmetic**: inference alone, head-fused (accumulating $2k$ ghost losses by online LSE inside a column tile), unfused two-pass ($W$ twice, logits materialised), and dense ($k\cdot T$ rows through the head). Numerical error was checked against a direct double-precision evaluation of the definition; over 30 grid points the maximum absolute error is $4.7\times10^{-7}$ (against a target of $10^{-6}$).

**Compiler.** This environment has no gcc, so we gave the LLVM-based `zig cc` (Clang 22.1.8) the same `-O3 -march=native`. The exponential was measured in two builds: libm `expf` (exact) by default, and a variant with a degree-6 polynomial plus bit assembly (relative error at most $4\times10^{-6}$, loss error held at or below $5\times10^{-7}$ as above).

**Table 13. Wall-clock of the head stage (single core, Xeon 8488C, minimum over repeated runs)**

| $d$ | $V$ | $T$ | $k$ | Infer (ms) | Fused (ms) | Ratio | Unfused (ms) | Ratio | Dense (ms) | Ratio | FLOP model | Measured/model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1,000 | 32 | 32 | 1.0 | 7.7 | 7.56 | 10.0 | 9.73 | 48 | 46.8 | 3.97 | 1.91 |
| 256 | 32,000 | 32 | 32 | 61.9 | 347.6 | 5.61 | 425.4 | 6.87 | 3,916 | 63.2 | 3.49 | 1.61 |
| 512 | 32,000 | 32 | 32 | 134.9 | 554.5 | 4.11 | 665.8 | 4.93 | 10,149 | 75.2 | 3.24 | 1.27 |
| 512 | 32,000 | 32 | 16 | 134.7 | 355.6 | 2.64 | 377.4 | 2.80 | 4,572 | 33.9 | 2.12 | 1.24 |
| 512 | 32,000 | 32 | 64 | 135.0 | 943.3 | 6.99 | 1,158.7 | 8.58 | — | — | 5.49 | 1.27 |
| 512 | 32,000 | 128 | 32 | 533.4 | 1,486.9 | 2.79 | 1,761.3 | 3.30 | — | — | 1.75 | 1.59 |
| **896** | **32,000** | **256** | **32** | **1,944.0** | **3,841.3** | **1.98** | **4,580.6** | **2.36** | — | — | **1.39** | **1.42** |
| 896 | 32,000 | 256 | 16 | 1,943.2 | 3,087.2 | 1.59 | 3,286.0 | 1.69 | — | — | 1.20 | 1.33 |

![C kernel benchmark](figures/c_bench.png)

*Figure 4. Left: head-stage time ratio by probe count at $d=512$, $V=32000$. Right: measured against the FLOP model over the 30 grid points. Every point lies above the diagonal: the model has the direction right but underestimates the size by a factor of 1.24–1.97 (median 1.58).*

Four readings.

1. **Fusion is always faster than the two-pass path.** It wins at all 30 grid points, and the margin grows with $V$ ($d=512,V=32000$: 554 against 666 ms). The unfused path reads $W$ twice and materialises $T\times V$ logits in DRAM, and at $V=32000$ that cost swallows the arithmetic saving. Section 2.5's "fusion is what makes it zero bytes" is confirmed in time as well.
2. **Dense is as bad as the paper feared.** Pushing $k\cdot T$ rows through the head costs 24–127× inference. The 373% of Table 4 is a model value at kernel efficiency 0.5, and measurement is far worse (the model is optimistic). Without structured probes the framework does not stand up at all.
3. **The FLOP model underestimates.** Measurement is 1.24–1.97× the model (median 1.58×). The excess is the exponential of the online LSE: once per token, vocabulary, probe and side, so $2kTV$ times per request. Comparing libm `expf` with the polynomial approximation, the latter was 1.35–2.27× faster. The model's $8kTV$ term counts an exponential as one flop, while on a scalar core it costs 10–20.
4. **How far the paper's claim survives.** At the LLM shape ($d=896,V=32000,T=256,k=32$) the head stage costs 1.98×. Since the head is 5.8% of total inference FLOPs, the added cost over full inference is **11.4%** (5.7% without a kernel-efficiency correction), 2.5× the 4.6% of Table 4. The thermal calculation at a 30-second interval scales by the same factor, so 3.1 mK becomes 4.9 mK — still beyond what a user can feel, but **the model's numbers must not be quoted as measurements**, which is the conclusion of this section.

Limits we keep. The measurement is single-core x86, not a mobile NPU or an ARM big.LITTLE cluster. An NPU has a different exponential unit and vector width and, above all, can pin $W$ in VTCM so the DRAM term approaches zero. This benchmark asked **whether a path that does not touch DRAM stands up on arithmetic alone**; it did not predict wall-clock on a phone. Being a shared VM, repeated runs at the same grid point vary by ±20%, which is why every cell is a minimum.

### 5.10 One-sided FZOO against symmetric two-point at equal budget

N-FUSE (Bocha, 2025, under review) is the closest prior work: it shares the invariant weights $xW$ and perturbs in activation space. What differs is the estimator — N-FUSE uses a one-sided loss difference. We measured what that choice costs under identical conditions.

**Table 14. Same stream, same socket, same learning-rate grid, 7 seeds**

| Domain | Metric | One-sided FZOO ($k=32$, 32 rows) | Symmetric 2-point ($k=32$, 64 rows) | Symmetric 2-point ($k=16$, 32 rows) |
|---|---|---|---|---|
| Vision | accuracy ↑ | 0.702 ± 0.098 | 0.706 ± 0.090 | 0.531 ± 0.105 |
| LLM | accuracy ↑ | 0.8659 ± 0.0018 | 0.8656 ± 0.0024 | 0.8567 ± 0.0029 |
| Diffusion | MMD ↓ | 0.0568 ± 0.0020 | 0.0565 ± 0.0026 | 0.0600 ± 0.0023 |
| Speech | accuracy ↑ | 0.4760 ± 0.0205 | 0.4782 ± 0.0198 | 0.4763 ± 0.0129 |

**Direction cosine (against the exact socket gradient, $k=32$, averaged over 60 requests)**

| $\epsilon$ | LLM 1-sided | LLM 2-point | Vision 1-sided | Vision 2-point | Diffusion 1-sided | Diffusion 2-point | Speech 1-sided | Speech 2-point |
|---|---|---|---|---|---|---|---|---|
| $10^{-3}$ | 0.174 | 0.172 | 0.163 | 0.164 | 0.124 | 0.125 | 0.170 | 0.168 |
| $10^{-2}$ | 0.173 | 0.172 | 0.133 | 0.148 | 0.123 | 0.125 | 0.170 | 0.168 |
| $10^{-1}$ | 0.129 | 0.166 | 0.109 | 0.146 | 0.107 | 0.125 | 0.157 | 0.166 |

Readings.

1. **At the same probe count there is no difference.** All four domains have overlapping 95% intervals. The one-sided estimate gets the user's loss as a free control variate, so despite its per-direction curvature error it captures the large component of the direction; the two-point estimate removes that error but costs twice the probes. Adam's coordinate-wise normalisation absorbs the scale difference, so almost none of it reaches final accuracy.
2. **At equal ghost rows the one-sided wins.** Vision 0.702 against 0.531, LLM 0.8659 against 0.8567. Two points' doubled cost does not pay for itself at this scale.
3. **The difference is in direction error.** At $\epsilon=10^{-1}$ the one-sided cosine falls to 0.129 on the LLM and 0.109 on vision, while two points hold 0.166 and 0.146. Two points earn their keep only where $\epsilon$ must be raised (vision, whose loss is small or saturates quickly). This is the same fact as the 15–450× spread in directional-derivative error in Section 6.1.
4. **So what should one use?** Where the loss is smooth and $\epsilon$ can be kept small (LLM, diffusion), one-sided is better: same accuracy at half the ghost rows. Where $\epsilon$ must be raised, use two points. We do not leave this choice to the reader but state it in a table (Appendix B). Within the range of this experiment N-FUSE's one-sided choice was **reasonable, not a loss**.

### 5.11 Where the signal comes from: labels, sparse labels, one bit

The first question a reviewer asks is where the correct answer comes from during inference. For LLM next-token prediction the input context is the label, so it is self-evident; in classification it is not. What users supply is usually not a label but **a single right/wrong bit**, and not on every request. We measured whether learning survives that channel.

One bit is used as follows. A "correct" bit is the label itself, since the predicted class is the answer. A "wrong" bit gives no label, so that request is used with an **unlikelihood** objective on the predicted class ($-\log(1-p_{\hat y})$). Probability-based objectives saturate when the logit scale is large, so we normalised rows by their mean and standard deviation (the device EVA-0 uses for the same reason). In the LLM each of the 16 tokens per request is itself a prediction, so feedback is given per token.

**Table 15. Final performance by feedback channel (2,000 requests, 5 seeds, $k=32$)**

| Domain | Label every request | 50% labels | 20% labels | 50% one-bit | 20% one-bit | No-Adapt |
|---|---|---|---|---|---|---|
| Vision | 0.655 ± 0.102 | 0.548 ± 0.064 | 0.363 ± 0.106 | 0.130 ± 0.017 | 0.132 ± 0.011 | 0.109 |
| LLM | 0.862 ± 0.002 | 0.854 ± 0.005 | 0.826 ± 0.011 | 0.726 ± 0.047 | 0.716 ± 0.047 | 0.656 |

- **Labels survive sparsity.** With 20% of labels the LLM reaches 0.826 (96% of the 0.862 it gets with all of them) and vision 0.363 (55%).
- **A bit is worth as much as the number of predictions.** About 65% of the LLM's 16 per-request predictions are right from the start, so feedback on 20% of requests still yields a bit over two labels per request. 0.716 is six points above the 0.656 of no-adaptation. In 8-way vision, by contrast, the starting accuracy is 10.9%, so 89% of bits are "wrong" and a wrong bit does not say what the answer was. 0.132 is essentially unmoved.
- **Honest reading.** "One bit is enough" holds only for the LLM. In classification a user who has only a bit is better off giving labels 20% of the time (0.363 against 0.132). This difference is a limit of **information, not of the method**, and we write the boundary in numbers.

### 5.12 The echo probe and task switching

We measured what the echo probe of Section 2.7 does in three settings, at the same budget ($k=32$) and the same five seeds.

**Table 16. Random probes against echo probes**

| Setting | Random | Echo | Note |
|---|---|---|---|
| Vision style transfer, 1,600 requests | 0.638 ± 0.150 | **0.653 ± 0.037** | mean +0.015 (intervals overlap), standard deviation down 4× |
| LLM, 20% labels | 0.836 ± 0.016 | 0.836 ± 0.012 | no difference |
| LLM task switch, 800+800 | 0.867 ± 0.002 | 0.866 ± 0.002 | recovery after the switch 400 against 310 requests |

**Why only on vision.** On a warmed socket the cosine between the EMA direction $e_t$ and the true gradient is 0.306 on vision, $-0.001$ on the LLM and 0.006 on speech. The vision style shift asks for the same direction as requests change, while LLM next-token gradients are effectively orthogonal from one request to the next. As Eq. 12 predicts, $a\approx0$ gives no gain, and at $a=0.31$ the cosine should rise from 0.145 to 0.177; measurement gives 0.145 against 0.135, slightly lower (about one standard error). The loss of the two slots the echo consumes and the heavy tail of the vision estimator (its estimate norm is 57× the true gradient's) break the Gaussian assumption behind the theory.

**Honest conclusion.** The echo probe is unbiased and costs nothing extra, but it did not raise mean accuracy. What it bought is **reproducibility** on vision (standard deviation 0.150 → 0.037). The result points the same way as what N-FUSE reported about its own scheme, that the information basis obtained from probes gives "negligible gain over a random orthogonal basis in fused execution". We note without hiding it that two implementations arrived independently at the same negative result. The 90-request faster recovery right after a task switch is not significant over five seeds (250, 350, 400, 350, 650 against 350, 350, 250, 350, 250).

### 5.13 The estimator on a real pretrained model: distilgpt2 reading source code

Every domain in Sections 5.1–5.12 is generated, so the obvious question is what the estimator does when $h$ comes from a trained transformer and the text is real. We ran the same two-point estimator on frozen **distilgpt2** (82M parameters, six layers, $d=768$, $V=50257$), served through onnxruntime, with the last hidden state — the input of the LM head — as the tap. There is no synthetic data anywhere: the base domain is the text of *Pride and Prejudice* and the target is the concatenation of five CPython standard-library modules (argparse, difflib, json/encoder, random, textwrap), a distribution shift into source code. The learning signal is the self-supervised next token, so the user supplies nothing and the answer is untouched by construction.

**Setup.** A request is a 32-token window that yields 24 predictions (positions 8–30 predict 9–31), which keeps the $T\gg1$ prefill regime of Section 2.5. A full late socket on $d=768$ has $P=2dr=12{,}288$, and Proposition 2 puts the $k=32$ cosine at 0.051; we therefore use the bottleneck of Section 8.1(ii): a fixed orthonormal $Q\in\mathbb{R}^{768\times64}$ onto the leading 64 principal directions of the base-domain hidden states (98.7% of their variance), with the socket living in that subspace and writing back through $Q^{\top}$,

$$
\text{logits} = \big(h + (hQ)ABQ^{\top}\big)W^{\top},\qquad A\in\mathbb{R}^{64\times8},\;B\in\mathbb{R}^{8\times64},
\tag{13}
$$

so $P=2\cdot64\cdot8=1024$, the same dimension as Section 4, and the served answer at $B=0$ is **exactly** the pretrained model's. The learning rate is chosen on a separate dev stream from the same grid $\{3\cdot10^{-3},10^{-2},3\cdot10^{-2}\}$; both methods chose $3\cdot10^{-3}$, and $3\cdot10^{-2}$ diverged for the estimator (CE 17.3, $\|M\|_F=58$), as the cosine of 0.17 predicts it should. We report seven seeds over 300 requests at $k=32$ and at $k=64$; the later runs use the driver, the hidden-state cache and the protocol of the original, and reproduce its two $k=64$ seeds to the digit reported (2.240 and 2.158).

**Table 17. distilgpt2 on source code: 300 requests, mean ± standard deviation over 7 seeds (socket backpropagation: 3 seeds)**

| Method | Target CE ↓ | Target top-1 ↑ | Base CE ↓ | Seeds |
|---|---|---|---|---|
| No-Adapt (frozen model) | 2.641 | 0.648 | 4.694 | — |
| **IP-ZOA $k=32$ (ours)** | **2.221 ± 0.020** | **0.684** | 5.189 ± 0.224 | 7 |
| IP-ZOA $k=64$ | 2.177 ± 0.030 | 0.693 | 5.109 ± 0.143 | 7 |
| Socket BP (same tap, exact gradient) | 1.883 ± 0.006 | 0.719 | 5.264 ± 0.009 | 3 |

![Real pretrained model](figures/real_model.png)

*Figure 5. Left: held-out next-token cross-entropy on CPython source against requests served. Thin lines are the three seeds, thick lines their mean, bands one standard deviation, the dotted line no adaptation. Right: the direction cosine of the estimate against the exact socket gradient, request by request, with the Proposition 2 prediction at $P=1024$, $k=32$.*

Six readings.

1. **It learns on a real model, from real text, with no backpropagation.** Held-out next-token cross-entropy on source code falls 2.641 → 2.221 nats at $k=32$ (0.42 nats, 16%) and to 2.177 at $k=64$ (0.46 nats, 18%), while top-1 rises 64.8% → 68.4% → 69.3%. That is 55% and 61% of the 0.758-nat gain the exact socket gradient obtains at the same tap, and it is obtained inside the ordinary pass, with the head read once.
2. **The variance law survives real hidden states.** The estimate's direction cosine against the exact socket gradient, averaged over twelve requests, is 0.172 ± 0.034 against 0.174 predicted by Proposition 2 at $P=1024$, $k=32$. The law was derived for Rademacher probes on an arbitrary vector and confirmed on generated tasks (Tables 21–22); it holds unchanged when the vector is a trained transformer's gradient on code.
3. **Probe count is not saturated at this size.** Doubling to $k=64$ moves 2.221 → 2.177: a paired difference of −0.044 nats over the same seven seeds, $t=-6.7$, $p=5.2\times10^{-4}$, better at $k=64$ on 7 seeds out of 7 (Δ from −0.020 to −0.067). The two-seed comparison of the first run could not see this, because with two seeds the gap sat inside one standard deviation; the paired test over seven makes it visible. So both terms are live at $P=1024$ — the cosine 0.17 of the rank-8 socket and the number of rows — and the remaining 0.34 nats to exact gradients is not a probe-count artefact alone.
4. **The gap to exact gradients is real and honest.** 0.34 nats of cross-entropy, 3.5 points of top-1. On the permuted-transition toy with $P=1024$ and 2,000 requests the estimator reaches 99% of its ceiling; here 300 requests reach 55% at $k=32$ and 61% at $k=64$. A next-token gradient on code is smaller relative to its own noise than the toy's, and 300 steps at cosine 0.17 buy exactly what the law says they buy.
5. **The OOD retreat reproduces, and extra probes do not deepen it.** Base-domain cross-entropy rises 4.694 → 5.189 ± 0.224 at $k=32$ and 5.109 ± 0.143 at $k=64$ (base top-1 over the three seeds of the first run: 23.4% → 17.8%), so doubling the probe budget buys target accuracy without buying extra forgetting. The effect is not the estimator's noise: the exact gradient retreats by the same amount (5.264). On a real model the adaptation is bought from general accuracy, but the trade is not made worse by probing harder — the ID–OOD frontier of Table 9 is steep for the vision toy, whose socket needs a displacement $\|M\|_F\approx4600$ against 1.07 here.
6. **The arithmetic share is larger than at the paper's LLM shape.** distilgpt2's 50257×768 head is 47% of a token's inference FLOPs, so a fused $k=32$ ghost pass costs 36.6% of the head, i.e. 17.2% of inference, against 4.6% in Table 4 (34.4% at $k=64$). The scaling is $12kV$ against $2P_{\text{model}}$: a 494M model absorbs it, an 82M model whose vocabulary is half its parameters does not. The zero-DRAM claim is untouched — the head is still read once — but "a few percent" is a property of the model's parameter-to-vocabulary ratio and has to be quoted with it.

**What this establishes, and what it does not.** It establishes that the estimator works on a real pretrained transformer's hidden states over real text, at the socket dimension of the paper, with a measured gain, a measured ceiling gap and a direction cosine that matches theory. It does not establish the cost on a phone: the run is CPU (two cores, onnxruntime), the model is 82M parameters, the tap is a 64-dimensional principal subspace rather than the full 768, and there is no full fine-tuning ceiling because the environment has no deep-learning framework. The socket-backpropagation arm is the only intended optimum we measured, and it is one point on the scale axis, not a scaling law (Section 9, item 11).

### 5.14 Mixture of experts: the socket rides the experts the request already routed to

Every domain above keeps all weights resident, which is not how a mixture of experts (MoE) runs on a phone. There, each token is routed to a few experts, only their blocks are prefetched into SRAM or L2, and the serving pass reads exactly those blocks. IP-ZOA's zero-byte claim needs its weights to be **already resident**, so the MoE case asks two questions. (i) Does the framework hold unchanged when the adapted weights are the shared ones (embedding, attention, shared head) rather than a private socket? (ii) Is it better to put a socket on each expert and update only the experts this request actually routed to, and what does a prefetch miss cost the learner?

**Backbone.** A synthetic MoE language model of 104,448 parameters: $d=64$, $V=32$, $L=16$ context, two layers, $E=8$ experts with top-2 routing and expert hidden width 96, trained 2,500 steps on the same Markov task family as Section 4 ($L1$ base: 0.853; $L5$ target: 0.615; $L6$ far target: 0.296). The hand-written backward pass was checked against finite differences (relative error $10^{-9}$ to $10^{-2}$ on near-zero gradients).

**Two placements, one budget.** The *global* socket of Section 2 (rank 8 on the final hidden state, 1,024 parameters) is plain IP-ZOA. *SEP-ZOA* puts a rank-1 socket on the output of each expert of the last MoE layer ($8\times128=1{,}024$ parameters, the same budget); its contribution to the logits includes the router weight $g_e$, so a request updates only the sockets of the experts it used. A prefetch miss is modelled conservatively: an update is applied with probability $p$, so a missed expert simply forgoes its learning opportunity instead of fetching anything. $p=0.9241$ is the prefetch precision of the on-device MoE screen this extension came from; $p=0.75$ is a stress level.

**Table 18. Easy transfer ($L1 \to L5$), 2,000 requests, 5 seeds, learning rate $3\cdot10^{-3}$**

| Variant | Target accuracy ↑ | Requests to reach 0.80 (median) | Parameters | Update coverage |
|---|---|---|---|---|
| No adaptation | 0.615 | — | 0 | — |
| Global socket (IP-ZOA) | **0.849 ± 0.004** | **500** | 1,024 | — |
| SEP-ZOA $r=1$, $k=4$ | 0.827 ± 0.008 | 750 | 1,024 | 100% |
| SEP-ZOA $r=1$, $k=8$ | 0.838 ± 0.008 | 750 | 1,024 | 100% |
| SEP-ZOA $r=2$, $k=4$ | 0.838 ± 0.008 | 750 | 2,048 | 100% |
| SEP-ZOA $r=1$, $k=4$, $p=0.9241$ | 0.831 ± 0.010 | 1,000 | 1,024 | 92.6% |
| SEP-ZOA $r=1$, $k=4$, $p=0.75$ | 0.827 ± 0.008 | 1,000 | 1,024 | 75.4% |

**Table 19. Far transfer ($L1 \to L6$), 2,000 requests, 5 seeds**

| Variant | $L6$ accuracy ↑ | Base $L1$ accuracy (forgetting) ↑ | Parameters |
|---|---|---|---|
| No adaptation | 0.296 | 0.853 | 0 |
| Global socket | **0.693 ± 0.010** | 0.410 ± 0.038 | 1,024 |
| SEP-ZOA, $p=1$ | 0.615 ± 0.009 | **0.594 ± 0.033** | 1,024 |
| SEP-ZOA, $p=0.9241$ | 0.615 ± 0.009 | 0.593 ± 0.035 | 1,024 |
| SEP-ZOA, $p=0.75$ | 0.612 ± 0.007 | 0.618 ± 0.013 | 1,024 |

**Proposition 5 (router invariance at the last layer).** If the socket is attached to the output of the last MoE layer, or to the final hidden state, then no adapted quantity reaches a router input, so every routing decision of the adapted model equals the frozen model's **bit for bit**; expert load, load balance and any prefetch schedule derived from them are therefore invariant under adaptation.

*Why.* The router reads the layer input, and the socket writes after the gate. Its weight $g_e$ appears in the socket's own contribution but the socket never writes back into $g_e$; with the socket on the final hidden state there is no router downstream at all. The measurement agrees: in every SEP-ZOA run the load vector before and after 2,000 requests is identical to the last bit, e.g. [0.091, 0.145, 0.137, 0.084, 0.000, 0.131, 0.138, 0.274]. Full fine-tuning of the same backbone on the same stream moves that vector by a Kullback–Leibler divergence of **1.447 nats** (max load 0.274 → 0.275). Routing collapse, the usual failure of MoE fine-tuning, therefore cannot occur in IP-ZOA at this placement; a socket on an *earlier* layer's experts would change the hidden state later routers read, and the guarantee would not survive that.

Readings.

1. **The framework transfers to MoE unchanged.** With the shared weights and head already resident, the global socket takes $L5$ from 0.615 to **0.849 ± 0.004**, which is 99.6% of what offline full fine-tuning reaches on the same stream (0.853 with 6,400 samples and 104k trainable parameters), with 1% of the parameters, and it reaches 0.80 in 500 requests.
2. **Per-expert sockets are not a free improvement.** At the same parameter budget they converge more slowly (median 750–1,000 requests against 500) and end no more accurate (0.827–0.838 against 0.849), because each expert's socket sees only the requests routed to it. The rank-2 variant doubles the budget to 2,048 parameters and still does not catch the global socket.
3. **They localise forgetting, which is the reason to use them.** On the far target the global socket adapts better (0.693 against 0.615) but keeps less than half of the base domain (0.853 → 0.410), while the expert sockets keep 0.594 — the forgetting lands on the experts the new requests used, not on all of them. For a product where a personalisation socket must not ruin general conversation, that is the trade to take; where adaptation speed matters, the global socket wins.
4. **Prefetch precision is a bandwidth variable, not a learning one.** Dropping 7.4% of update opportunities costs 0.5 points on the easy target and nothing measurable on the far one (0.615 against 0.615); at 75% it costs 0.3 points. A rank-1 socket has enough samples per request to absorb the drop. Whatever the prefetch ratio costs the device, it is not paid by the learner.
5. **The limits are the simulation's.** The backbone is 10$^5$ parameters, not a Gemma-class model; the eight experts are computed densely and only the update is masked, so no sparse kernel or prefetch hardware timing was measured; and $p=0.9241$ maps a screenshot's prefetch precision onto update coverage, which is conservative (a real miss delays data, it does not delete a sample). The routing-invariance proposition is structural and survives scale; the accuracy numbers are the simulation's own and do not transfer as absolute values.

## 6. Red team: where it breaks

### 6.1 One point against two points: per-step direction error

We obtained the exact socket gradient $\nabla\mathcal{L}$ by backpropagation (for diagnosis only, not as a method) and compared directional derivatives on the same $z$. The number is the average of $|\hat D - \langle\nabla\mathcal{L},z\rangle| / |\langle\nabla\mathcal{L},z\rangle|$ over 60 directions.

**Table 20. Relative error of the directional derivative (ratio, lower is better)**

| $\epsilon$ | Vision 1-pt | Vision 2-pt | LLM 1-pt | LLM 2-pt | Diffusion 1-pt | Diffusion 2-pt | Speech 1-pt | Speech 2-pt |
|---|---|---|---|---|---|---|---|---|
| $10^{-3}$ | 0.081 | 0.0069 | 0.027 | 0.00006 | 0.030 | 0.00008 | 0.012 | 0.00004 |
| $3\cdot10^{-3}$ | 0.308 | 0.027 | 0.058 | 0.00028 | 0.083 | 0.0007 | 0.020 | 0.0001 |
| $10^{-2}$ | 1.11 | 0.764 | 0.209 | 0.0033 | 0.226 | 0.015 | 0.138 | 0.0040 |
| $3\cdot10^{-2}$ | 285 | 227 | 0.916 | 0.042 | 0.499 | 0.064 | 0.254 | 0.016 |
| $10^{-1}$ | $8.4\times10^{8}$ | $5.4\times10^{8}$ | 42.0 | 2.25 | 1.67 | 0.484 | 0.984 | 0.275 |

- At $\epsilon=10^{-2}$ two points are 63× more accurate than one point on the LLM, 34× on speech and 15× on diffusion, and 1.5× on vision. At small $\epsilon$ the gap widens further (450× on the LLM at $10^{-3}$).
- The two-point error grows as $\epsilon^2$; the one-point error grows roughly linearly in $\epsilon$ (Corollary 1).
- The point where both collapse on vision ($\epsilon \ge 3\cdot10^{-2}$) is where the loss saturates (saturated cross-entropy) and the Taylor expansion itself breaks. This domain allows only a narrow choice of $\epsilon$.
- This is also why one and two points finish close in Table 1: the **cubic term** and the **rank-1 projection error**, which both share, dominate. The gain of two points appears where $\epsilon$ has to be raised (vision at $\epsilon=0.1$: 0.68 for one point against 0.81 for two, two seeds), and in practice the side that can lower $\epsilon$ (by adding probes) wins (Section 5.2).

### 6.2 Dimension: why the socket must be small

**Table 21. Direction cosine by probe count (LLM, $\epsilon=10^{-2}$, six repeats averaged)**

| $k$ | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| 1-point | 0.0734 | 0.1613 | 0.2888 | 0.5194 |
| 2-point | 0.0739 | 0.1620 | 0.2897 | 0.5213 |
| Proposition 2 prediction | 0.0765 | 0.162 | 0.293 | 0.522 |

The $\sqrt{k}$ law holds to within 4%. That the cosines of one and two points coincide is a direct confirmation of Proposition 3 (the rank-1 family has the same covariance operator as dense probes) and of Proposition 1 (the two estimators share one expectation); at this level of $\epsilon$ nothing in the mean tells them apart, which is what the variance law of Proposition 2 assumes when it writes the estimate as $\langle g,z\rangle z+O(\epsilon^2)$.

**Table 22. Cosine by socket dimension $P=2dr$ ($k=4$, six repeats averaged)**

| $r$ | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| LLM $P$ | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
| $\cos$ | 0.385 | 0.299 | 0.190 | 0.149 | 0.097 | 0.070 |
| Prediction | 0.400 | 0.267 | 0.169 | 0.118 | 0.084 | 0.059 |

This is the $1/\sqrt{P}$ law (a 32× increase in $P$ cuts the cosine 5.5×, and $\sqrt{32}=5.7$). Since the total probe count needed is $k_0\ge (P-1)\rho^2/(1-\rho^2)$, reaching $\cos\approx0.3$ at $P=1024$ requires the product of probes per request and number of requests to be of order $10^2$. That is why the "a few hundred times a day" frame holds, and where it ends. Applying the same scheme to the whole backbone ($P\approx10^5$) needs probes of order $10^4$, impossible at two forward passes per request. This is why MeZO collapses on every domain (Table 1).

### 6.3 Tap position and expressivity

**Table 23. By tap position (socket BP 1,500 steps / 2-point 2,000 steps, common learning rate $3\cdot10^{-3}$, one seed)**

| Domain | late | mid | late tail | mid tail |
|---|---|---|---|---|
| Vision | 0.725 / 0.281 | **0.846 / 0.395** | 16 KB | 112.5 KB |
| LLM | 0.871 / 0.869 | 0.872 / 0.864 | 4 KB | 100.5 KB |
| Diffusion (MMD ↓) | 0.069 / 0.054 | 0.077 / **0.048** | 0.5 KB | 32.5 KB |
| Speech | 0.420 / 0.469 | 0.408 / 0.465 | 0.75 KB | 8.75 KB |

- **Only vision gains from the mid tap** (0.725 → 0.846). A style shift is a shift of representation, which requires touching deeper layers. The price is a tail seven times larger (16 KB → 112 KB) and, on LLM proportions, 131 MB of re-reads.
- **Tap position is meaningless for the LLM** (0.871 against 0.872). The token-transition rule already sits linearly in the hidden state, so a last-layer socket suffices.
- **No tap works on speech** (Section 5.7). Geometrically the speaker transform happens before the first nonlinearity, so no additive rank-$r$ correction after that point can undo it. The real reason, though, is the ceiling: full fine-tuning including the input side is also 0.514.

### 6.4 Noise and the drift guard

The guard of Section 3.3 is the one component of the framework whose first version made things worse, and the repair is the clearest example in this paper of a measurement changing a design. On seven seeds and 2,000 requests the original guard (32 anchors, relative tolerance 15%, patience 1, learning rate halved on rollback) reproduces its earlier numbers: the healthy LLM stream falls to 0.8579 against 0.8679 without any guard (**98.8%**), and at 20% label corruption it *lowers* the score to 0.7846 from 0.8591, rolling back 31 times per run. On speech at 80% corruption it does what it was built for, 0.3292 → 0.4810, but at **46 rollbacks** per run.

**Why it failed.** Two defects, neither of them the threshold value. (i) *The baseline was the running minimum.* One low reading became the reference for ever, so the cost of a false alarm was not "25 steps ago" but "hundreds of steps ago", and a healthy stream could not recover. (ii) *The monitored quantity was the loss.* At 20% corruption the anchor cross-entropy rises 10–20% while the true accuracy moves half a point (0.8679 → 0.8591); a loss monitor therefore reads a label attack as damage that is not there. Changing the threshold does not help, because the two cases are indistinguishable *in that statistic*: v2 with tolerance 5% and patience 3 keeps only 94.4% of the healthy stream.

**The repair (v5).** Audit **correctness, not loss**: keep 64 anchors whose labels were confirmed, and count how many the socket now predicts wrong. Compare that count with a **rolling** baseline of the last twelve checks rather than a running minimum, and roll back only to the least-error state *inside* that twelve-check window (a bounded rollback), when the error count exceeds the rolling minimum by 2 for two consecutive checks. The learning rate is multiplied by 0.85 rather than 0.5, so a false alarm costs a brief 15% slowdown and 2% of the steps recover it. The extra arithmetic is 64 head evaluations on cached hidden states, i.e. no backbone pass.

**Table 24. Label corruption: accuracy by corruption rate, 2,000 requests, 7 seeds (healthy column = no corruption)**

| Domain | Guard | 0% | 20% | 40% | 80% | Healthy retention | Rollbacks at 80% |
|---|---|---|---|---|---|---|---|
| LLM | none | **0.8679** | **0.8591** | **0.8523** | 0.7705 | 100% | 0 |
| LLM | v1 (loss, patience 1) | 0.8579 | 0.7846 | 0.7736 | 0.7741 | 98.8% | 10.1 |
| LLM | v2 (loss, patience 3) | 0.8192 | 0.7792 | 0.7736 | 0.7759 | 94.4% | 6.9 |
| LLM | v4 (rolling loss) | 0.8654 | 0.8329 | 0.8158 | 0.7798 | 99.7% | 2.9 |
| LLM | **v5 (correctness audit)** | **0.8679** | **0.8586** | **0.8516** | **0.7817** | **100.0%** | 3.7 |
| LLM | **v6 (audit + input monitor)** | **0.8679** | **0.8586** | **0.8516** | **0.7817** | **100.0%** | 3.7 |
| Speech | none | 0.4738 | — | 0.4381 | 0.3292 | 100% | 0 |
| Speech | v1 | 0.4774 | — | 0.4782 | 0.4810 | — | 46.0 |
| Speech | v2 | 0.4799 | — | 0.4802 | 0.4810 | — | 19.4 |
| Speech | **v5** | 0.4768 | — | 0.4752 | **0.4763** | 100.6% | **9.7** |
| Speech | **v6** | 0.4768 | — | 0.4752 | **0.4763** | 100.6% | 9.7 |

The reading, in three parts.

1. **On the strong-signal domain the guard now costs nothing.** v5 reproduces the unguarded healthy stream exactly (0.8679, zero rollbacks) and is within 0.001 of it at 20% and 40% corruption (Δ −0.0005, p = 0.36; Δ −0.0006, p = 0.63). At 80% it *helps*: 0.7817 against 0.7705, a paired gain of +0.0112 (t = 3.70, p = 0.010) for 3.7 rollbacks. The v1 and v2 rows are the same stream with the same probes and differ only in the decision rule, so the 8–34 point gaps in those rows are the decision rule.
2. **On the weak-signal domain it keeps its job at a fifth of the price.** Speech at 80% corruption goes 0.3292 → **0.4763** (+0.147, p < 1e-4), which is 100.6% of the undamaged stream, and reaching it costs 9.7 rollbacks instead of 46. On the healthy speech stream it is harmless (+0.003, p = 0.57).
3. **A label attack and a genuine change of task are now separable.** This is what v6 adds, and the two rows it contributes to Table 24 are the same numbers on purpose. The label-free monitor reads only $x$, which a corrupted label stream does not touch: on the clean stream the statistic stays at 0.137–0.149 against a threshold of 0.202–0.215, on a damaged stream it does not move by construction (same generator, only $y$ replaced), and the decision path is then bit-identical to v5 — per-seed scores equal to four decimals on the clean stream and at 20%, 40% and 80% corruption, in both domains. v6 is therefore v5 plus something that never fires when it should not. It fires when the task really changes.

   With the target switched from $L5$ to $L3b$ at request 1,000 (7 seeds, evaluated on $L3b$), the unguarded run ends at 0.8645 ± 0.0004; v1 at 0.6076, v3m at 0.6942, the variant that re-anchors after four consecutive rollbacks at 0.6263 and **v5 at 0.7418** with 10.7 rollbacks — the anchors are the old task's, so the new task reads as drift and every guard protects the past. **v6 recovers the unguarded accuracy**: 0.8646 ± 0.0003, a paired difference of +0.0001 from unguarded ($p=0.69$) and +0.1228 from v5 ($p=6.9\times10^{-8}$).

**Table 24b. A genuine task change ($L5 \to L3b$ at request 1,000): accuracy on the new task, 7 seeds**

| Variant | Accuracy on $L3b$ | Δ vs unguarded (paired) | Δ vs v5 (paired) | Rollbacks |
|---|---|---|---|---|
| Unguarded | 0.8645 ± 0.0004 | — | — | 0 |
| v1 (loss, patience 1) | 0.6076 ± 0.0168 | −0.2569 ($p=1.8\times10^{-8}$) | — | 6.6 |
| v3m | 0.6942 ± 0.0537 | −0.1703 ($p=1.6\times10^{-4}$) | — | 8.3 |
| v3r (re-anchor after 4 rollbacks) | 0.6263 ± 0.0380 | −0.2382 ($p=3\times10^{-6}$) | — | 8.7 |
| v5 (correctness audit) | 0.7418 ± 0.0103 | −0.1227 ($p=6.5\times10^{-8}$) | — | 10.7 |
| **v6 (audit + input monitor)** | **0.8646 ± 0.0003** | **+0.0001 ($p=0.69$)** | **+0.1228 ($p=6.9\times10^{-8}$)** | 0.3 |
| v6a (release, no re-anchoring) | 0.8635 ± 0.0026 | −0.0010 ($p=0.31$) | +0.1218 ($p=3.9\times10^{-8}$) | 2.1 |
| v6m (input monitor only) | 0.8645 ± 0.0004 | same in all 7 seeds | +0.1227 ($p=6.5\times10^{-8}$) | 0 |
| v6h (threshold $2.25$ sd) | 0.8646 ± 0.0003 | +0.0001 ($p=0.69$) | +0.1228 ($p=6.9\times10^{-8}$) | 0.3 |
| v6l (threshold $9$ sd) | 0.8645 ± 0.0003 | +0.0000 ($p=1$) | +0.1227 ($p=6.6\times10^{-8}$) | 0.6 |
| v6d (release, learning rate ×0.3) | 0.8311 ± 0.0265 | −0.0334 ($p=0.016$) | +0.0894 ($p=3.3\times10^{-5}$) | 0.3 |

   **What the change looks like from inside.** The monitor does not need the full replacement to be visible: a window in which one fifth of the requests are the new task already gives 0.203–0.247, over the threshold in five seeds and just under it in two; one audit later, with two fifths new, it gives 0.318–0.356 and the two-consecutive rule releases. Across every switching run in the study the first audit over threshold comes 25 requests after the change in 63 runs and 50 requests in the other 49, so the guard holds on to the old rule for at most 75 of the 2,000 requests (3.75%) before it lets go. The re-calibrated threshold on the new reference is 0.263–0.273, and the score trajectory is the unguarded one: on seed 0, 0.638, 0.783, 0.827 and 0.842 on the old task, 0.590 at the switch, then 0.749 and 0.859, ending at 0.8649.

   **What carries the gain, and what does not.** The two sensors split the work exactly. The monitor alone (v6m) recovers the whole change (0.8645) but at 80% corruption sits at 0.7705, the unguarded value, because nothing audits the anchors; the accuracy audit alone (v5) protects the damaged stream and destroys the change (0.7418). The result does not rest on a tuned constant: at 2.25 sd and at 9 sd ($\sqrt{6}$ times more conservative) the answer is unchanged (0.8646 and 0.8645). Re-anchoring adds little to the release itself (v6a, 0.8635 ± 0.0026, Δ −0.0010, $p=0.31$, for 2.1 rollbacks against 0.3) but it is what keeps the guard able to work later (below). Slowing the socket inside the release window is worse (v6d, learning rate ×0.3, 0.8311 ± 0.0265, Δ −0.0334, $p=0.016$): the same lesson as the first guard's — adaptation denied is accuracy lost. This also settles the contradiction left by v3r: re-anchoring after four rollbacks was worse than not re-anchoring because the fresh anchors were collected from a state already damaged by fighting a drift it had not detected. v6 re-anchors only after confirming a shift, in a window where no rollback runs, so the anchors it collects are the new task's.

   **Where it stops, measured.** (i) *A relabelling that leaves the inputs untouched is invisible in principle.* With $x$ drawn from $L5$ as before and only the label map replaced by $L3b$ at request 1,000, v6 is exactly v5: 0.6631 ± 0.0068 for both, zero shift events, because no function of $x$ can separate two situations in which $P(x)$ is identical. The graceful part is that the conservative fallback is not a loss here — 0.6631 is far above the unguarded 0.5191 (Δ +0.144, $p=1.3\times10^{-8}$), since 1,000 requests are not enough to learn the new map and keeping the old one is the better bet. (ii) *Damage that arrives together with the change meets an unguarded release window*, at least 384 requests while the new reference is collected: the score falls to the unguarded level, 0.7450 ± 0.0187 against 0.7454 ± 0.0175 ($p=0.77$), still above v5's 0.7202 (+0.0248, $p=0.0043$), which loses by rolling back to protect a task that is gone. Nothing new is lost and nothing is defended, and the mitigation we tried (v6d) made it worse. (iii) *The guard does re-arm after the change*: with the switch at request 1,000 and corruption starting at 1,500, v6 reaches 0.8274 ± 0.0384 against 0.7983 ± 0.0243 unguarded (+0.0291, $p=0.034$) and 0.7244 ± 0.0147 for v5 (+0.1030, $p=10^{-4}$); it does not reach the 0.864 of an undamaged run because 500 requests of damage and 50–100 requests of detection leave little room. A change whose new input distribution resembles the old one (overlapping permutations) can be detected late or not at all — this benchmark's $L5$/$L3b$ differ in 14 of 32 positions — the reverse direction and repeated changes were not measured, and the continuous-feature path of the monitor was checked for false alarms only, since no task change was run in the speech domain. No shift event was recorded in any of the 126 runs that never change task (105 of them of the 15-condition clean/damaged grid, 63 of the 105 carrying the monitor at 60 decisions each, from request 525 every 25 requests); of the 147 runs that do change task, all 112 that carry the monitor record one and the 35 without a monitor cannot.

### 6.5 The limit of the gate

The gate reduces **only its own share**. In the Table 7 scenario with a 3 W baseline, $T_{\text{base}} = 46.8\,^\circ$C is already past the envelope and stays at 46.8 °C with the gate shut; all we prevent is 47.5 °C. The mechanism is a device that guarantees "learning does not become a source of heat", not a remedy for heat. A baseline workload that exceeds the envelope calls for less inference, and that is outside our remit.

### 6.6 Integrity checks

- **Zero contamination of the answer**: with $M=0$ the maximum difference between the output routed through the socket and the original backbone output is **exactly 0.0** in all four domains. A trained socket does change the output (vision 100.0, LLM 6.38, speech 1.01, diffusion 0.23 — the intended adaptation).
- **Batch harmlessness**: putting the main row into a batch of three for the ghost branch leaves the output equal to the standalone computation. The LLM, diffusion and speech are **bit-identical**; vision differs by at most $3.3\times10^{-14}$ (fp64 rounding from BLAS blocking in the flattened head), which is no semantic change.
- **Algebra of structured probes**: for the same $Z$, the gap between the direct and rank-1 computations is proportional to $\epsilon^2$ (relative $1.3\times10^{-3}$ at $\epsilon=10^{-2}$, $1.3\times10^{-5}$ at $10^{-3}$).
- **Fused streaming against structured probes**: with the same probes the losses and gradients agree to within $3\times10^{-15}$ across four domains ($2.8\times10^{-15}$ on the LLM, exactly 0 elsewhere). Online loss accumulation therefore gives the same value as materialising the logits.
- **Exhaustive check of Proposition 1**: the table in Section 2.3 — one prediction for both estimators at cosine 0.979 or better, and $\mathbb{E}[\hat g_1]-\mathbb{E}[\hat g_2]$ at machine zero.

---

## 7. Relation to prior work

**What this paper does and does not claim.** The claim is not that adaptation is free. It is narrower and checkable: (i) the *serving* answer is produced by exactly the pretrained computation (bit-identical at $B=0$, Section 6.6); (ii) the *extra* memory traffic of one learning step is zero bytes when the head is token-shared and the probes are fused into it; (iii) the extra arithmetic is a few percent of the model's inference exactly when the head is a small part of a token — 4.6% at the 494M shape of Table 4, but 17.2% for an 82M model whose 50257×768 head is 47% of inference (Section 5.13); and (iv) the heat that follows is smaller than the headroom the gap between requests buys (3.1 mK at a 30-second interval). Where any of these fails — a head that spans the token axis, a socket too large for its probe budget, a signal too thin, a decode-only stream — we report the number instead of the claim, and Section 9 lists them.

### 7.1 Coordinate system: what counts as already-paid cost

The literature divides on "what is paid extra for learning". Most pay **backpropagation and a separate learning forward pass** (ZO family, TTA family), some pay **memory** (CCE, Liger), and some **reuse hidden states** (TIDE). This paper aims at the intersection of four conditions: zero backpropagation, riding on the serving forward pass, zero-DRAM head fusion, and a learning schedule subordinate to a thermal budget.

**Table 25. Difference from the closest prior work (✓ present, △ partial or conditional, ✗ absent)**

| Work | Learning signal | Separate learning forward | Serving fusion | Head fusion $0$B | Thermal gate | Validation scale |
|---|---|---|---|---|---|---|
| MeZO (2023) | label/self-sup. | 2 passes | ✗ | ✗ | ✗ | OPT, Llama |
| MobiZO (EMNLP 2025) | label | multiple (parallel) | ✗ | ✗ | ✗ | TinyLlama-1.1B, Llama2-7B |
| N-FUSE (2025, under review) | label | 1-sided FZOO batches | ✗ | △ (own fusion) | ✗ | 360M–4B |
| EVA-0 (NeurIPS 2026) | unlabeled TTA objective | 2 passes replace inference | △ | ✗ | ✗ | ViT-B, ResNet50 |
| AR1-ZO (2026) | label | 2 passes | ✗ | ✗ | ✗ | OPT-2.7B, Qwen3 |
| GRZO (Findings EMNLP 2026) | label | 2 passes | ✗ | ✗ | ✗ | Llama3-8B, OPT-13B |
| LOZO+ / ZO-Muon (ICML·NeurIPS 2026) | label | 2+ passes | ✗ | ✗ | ✗ | 7B–66B, ViT |
| FOA/FOX, FOZO, ZOTTA (2024–2026) | unlabeled TTA | 2 or more passes | ✗ | ✗ | ✗ | ViT, ResNet |
| Cut CE / Liger (ICLR 2025, 2024) | backprop training | (backprop) | ✗ | ✓ | ✗ | GPU, 2B–8B |
| TIDE (SC 2026) | hidden-state reuse | draft training (separate GPU) | △ | ✗ | ✗ | server |
| River Learning (Zenodo 2026) | toy tasks | 0 passes | ✓ (in words) | ✗ | ✗ | AND/OR/XOR |
| **IP-ZOA (this paper)** | self-sup.·label·1-bit | **0 passes** | ✓ | ✓ (conditional) | ✓ | 4 domains, small models |

### 7.2 By area

**Lightweight adaptation and ZO.** LoRA and adapters shrink the trained parameters but leave activation traffic untouched, and the descendants of MeZO, SPSA and evolution strategies learn from forward passes alone at the cost of two or more dedicated forward passes per request. Recent work treats that budget itself as a design variable: EVA-0 cuts to two forward passes per sample and uses those same two for inference (its answer is the average over two perturbations, hence an $O(\mu^2)$ approximation, and no separate serving remains); AR1-ZO reduces the effective dimension with rank-1 atomic queries; GRZO lowers variance to $1/B$ with per-example perturbations; LOZO+ selects a greedy low-rank subspace from the loss, and ZO-Muon attacks the same problem with subspace orthogonalisation. On device, MobiZO reuses the inference engine for fine-tuning, N-FUSE fuses multi-query slots on top of invariant 4-bit weights, and MeBP and MeSP cut backpropagation memory with low-rank recomputation of LoRA. All of them **pay a forward pass (or backpropagation) for learning separately from the user's serving**.

**Test-time adaptation.** Tent, CoTTA and SAR update normalisation statistics or affine parameters by backpropagation; FOA/FOX, FOZO and ZOTTA adapt prompts or parameters without it. TinyTTA runs TTA in 512 KB of MCU memory with early-exit ensembles; OD-TTA adapts only when a domain shift is detected; SNAP lowers update frequency to 1% of samples. The problem setting overlaps with ours, but these methods **consume an additional forward pass on the test stream** (FOA two), and none of them addresses head fusion or a thermal budget. SNAP's "1% sparse updates" shares a goal with our sparse feedback in Section 5.11, but SNAP asks **when to update** where we ask **how many bits the signal has**.

**Head fusion.** Cut Cross-Entropy and Liger FLCE compute log-sum-exp without materialising vocabulary logits and cut training memory from 24 GB to 1 MB. The purpose differs: theirs is VRAM for backpropagation training, ours is to evaluate the user's answer (uncontaminated) and $2k$ ghost-branch losses inside a single inference pass so that **no byte of the head is read again from DRAM**. Online LSE is not itself new — CCE and FlashAttention (Dao et al., 2022) established the kernel technique — and our contribution is to apply it to random probes ($2k$ losses) so that gradients arrive **without an extra forward pass**.

**Learning during inference and hidden-state reuse.** TIDE trains the draft model of speculative decoding on the target model's hidden states, but that training runs asynchronously on a separate GPU and is not adaptation of the served model. River Learning was the first to put the sentence "learning and inference happen in the same forward pass" on record, and its goal is the closest to ours. Its evidence, however, is AND/OR/XOR gates and MNIST at 90.4%, and it does not address the serving cost, DRAM or heat of a pretrained backbone. We build that premise on **a pretrained model, a device-level cost account and a thermal budget**.

**Thermal management.** Thermal-aware DVFS and scheduling aim to keep inference under an envelope. Lee et al. (2018) collected the equivalent RC thermal model of mobile devices and the 40–45 °C skin-temperature limit, and Sahin and Coskun (2015) measured how leakage grows with temperature and squeezes available power (a 32% drop in peak power from 33 to 49 °C). Our first-order RC model and its $P_{L0}e^{\beta(T-T_{\text{ref}})}$ term follow those forms. We found no work that **subordinates a learning schedule to a thermal budget**.

### 7.3 Quantifying the gap

In December 2026 we collected raw records with 54 OpenAlex queries and 35 arXiv queries: 12,216 records, 9,878 after deduplication, 5,337 passing relevance vetting. Conditions were defined as "A zero backpropagation", "B riding on serving inference", "C head-fused online loss", "D inter-arrival thermal gate" and tagged at abstract level. Singly, A has 607 papers, B 200, C 59 and D 23; A+B has 21, A+C has 1 (a false positive), and the remaining pairwise intersections and **every triple and quadruple intersection is empty**. We read all 21 abstracts in A+B, and only three actually claim B: River Learning, plus two papers that claim "without an extra forward pass" in wording while their perturbation evaluation is a separate pass. These counts are a snapshot of the collection range, not an exhaustive census (the top 200 per query), and the A tag is an upper bound. They are nonetheless enough to support the statement that **no prior work satisfies all four conditions at once**.

## 8. Anticipated objections and answers

### 8.1 "Synthetic data and small models — does it hold at scale?"

What the estimator sees is not the backbone dimension but the socket dimension $P=2dr$. The backbone only produces $h$, and the cosine of Proposition 2 is a function of $P$ and $k$ alone. We therefore moved $P$ from 128 to 4,096 in Table 22 and confirmed the $1/\sqrt{P}$ law, and we priced the cost in Section 5.9 at a real vocabulary head shape ($d=896$, $V=32000$). At scale, however, **statistics break before cost does**. At 7B scale ($d=4096$, $V=128000$) with $r=8$, $P=65{,}536$ and the $k=32$ cosine is $1/\sqrt{1+65535/32}=0.022$; with that value even hundreds of requests a day cannot find the direction. In the same model the fused cost is 28% of the head ($4kdV=6.7\times10^{10}$ against a head of $2.68\times10^{11}$), which is affordable, so the bottleneck is not arithmetic. There are three options. (i) Grow $k$ with $dr$: the cosine rises as $\sqrt{k}$ but so does the cost. (ii) Narrow the tap: inserting a bottleneck representation with small $d$ (pooling, a low-dimensional head) drops $P$ to a few hundred. (iii) Train part of the head weights instead of a socket: $P$ grows and $r$ shrinks, the same problem. We consider (ii) the realistic route. Not being able to validate on a 7B model is a limitation (Section 9, item 7).

**And on a real model.** Section 5.13 answers the data half of this objection: a real 82M-parameter transformer, real text, a real distribution shift, and the self-supervised next token as the only signal, at $P=1024$ through the bottleneck tap this paragraph recommends. It learns (2.641 → 2.221 nats at $k=32$ and 2.177 at $k=64$, seven seeds) and the direction cosine matches the law (0.172 against 0.174). What is still missing is scale: 82M parameters and a 64-dimensional tap, not 7B and $d=4096$. The statistics-versus-cost argument above is unchanged by the measurement, but the scale axis now has a point on it between the toys and the estimate.

### 8.2 "Where does the correct label come from during inference?"

Three cases. **LLM next-token is self-supervised**: the input context is the label, and the user supplies nothing. **Classification relies on user feedback**, a far narrower channel. Section 5.11 measured its width: 20% labels give 0.826 on the LLM and 0.363 on vision; 20% one-bit gives 0.716 and 0.132. The objection "there is no label" therefore does not apply to the LLM, and for classification our answer is that **labels are usable down to 20% and one bit alone is not enough**. Requests without a signal are served and nothing else (line 4 of Algorithm 1), so a user who gives no feedback cannot damage the model.

### 8.3 "What about vision models that are not CLS-pooled?"

Honestly: there the framework is not free. In a model whose head spans the token axis the perturbation does not separate along tokens, every probe must pass through the head again, and the cost is the +112.9% of Table 4 (24–127× dense in measurement). The same accuracy from a CLS-pooled head costs +1.2%. We therefore do not use vision as evidence for "free", and offer two things instead. (i) Inserting one pooling tap into the served model fixes $P$ at $dr$ and drops the cost to 1.2%. (ii) In a model where that is impossible, the gate closes at 61 s and stops 82 °C (Table 8), so learning happens only where the cost can be paid. If neither applies, this method should not be used.

### 8.4 "Isn't the gain small?"

On the LLM, 0.656 → 0.864 is 99% of the socket-backpropagation ceiling of 0.871 at the same tap, and it is obtained with no server bundle, no backpropagation and no extra forward pass. Diffusion moves from MMD 0.108 to 0.055 (ceiling 0.054). Where the signal thins, as with one-bit feedback or the echo probe, the gain shrinks (Sections 5.11 and 5.12). Writing that boundary in numbers is how this paper argues.

### 8.5 "Does it learn while the model is generating?"

Only during prefill. A single-token decode step brings $W$ up again for that token, so the ghost probes would cost $4kdV$ against the head's $2dV$ — $2k=64\times$ at $k=32$ — and that pass is not "already paid" in the sense this paper means. IP-ZOA therefore runs at prompt and chunk evaluation and is switched off during decode (Section 2.5); a user whose every interaction is a one-token continuation gives the socket few steps. Every experiment here respects the rule, because a request is a $T=16$–$256$ window rather than a single token.

## 9. Limitations

1. **The cost on vision.** Because its head spans the token axis, the ghost branch spends twice the inference arithmetic. Accuracy reaches 96% of the ceiling, but we cannot call that free on a phone. With a CLS-pooled head it would be 1.2% (Table 4), so the limitation lies in the head shape of the experimental model, not in the algorithm.
2. **Variance on vision.** At $k=128$ one seed collapses to 0.418. Smaller $\epsilon$, $\beta_1=0.99$ or an orthogonal frame all mitigate it, but a stable optimum is still found only by grid search.
3. **The speech domain.** With a ceiling of +2.8 points the task cannot validate the method, and Section 5.7 now says why in numbers rather than geometry: the inverse of the speaker warp has $\|S^{-1}\|_2=5.29$, so the correction that removes the warp multiplies the observation noise by 5.3; the algebraic inverse is 5.5 points worse than doing nothing, the population-optimal linear correction is worth +2.6 points, and every step size, probe count, tap and capacity choice we tried stays inside 0.455–0.461. The input tap is structurally blocked in this domain, not under-tuned.
4. **OOD retreat.** On vision the frontier is too steep to return (0.199 → 0.041; restoring it costs ID 0.19). On the real model it shows too (base CE 4.694 → 5.189), and there extra probes do not deepen it (5.109 at $k=64$).
5. **The guard's reach ends where a label-free sensor cannot see.** The correctness-auditing guard keeps 100.0% of a healthy LLM stream and repairs speech at 80% corruption (0.329 → 0.476) with 9.7 rollbacks. With a label-free input-distribution monitor beside it (v6, Section 6.4) it also stops mistaking a genuine change of task for an attack, recovering the unguarded accuracy on $L5\to L3b$ at request 1,000 (0.8646 against 0.8645; +0.1228 over the audit alone) with the change detected 25–50 requests after it happens and no false alarm in the runs that never change task. What it cannot see is a drift that redefines the labels while the inputs stay put: there v6 is exactly v5 (0.6631, above the unguarded 0.5191, but a fallback and not a solution), and when damage arrives together with the change the release window is unguarded (0.7450 against 0.7454 unguarded, still above v5's 0.7202). Reverse and repeated changes, and a change whose new input distribution overlaps the old one, are untested or detected late.
6. **Cost is not yet measured on a device.** Section 5.9 removes the Python-overhead limit (C kernel, $d$ up to 896, $V$ up to 32,000), but that measurement is single-core x86, not a mobile NPU or ARM. DRAM and energy are still values computed from architecture constants, and thermal figures such as 3.1 mK at a 30-second interval follow that computation. Applying the measured 1.24–1.97× factor gives 4.9 mK: the conclusion does not change, but model numbers must not be quoted as device measurements.
7. **No validation at large scale.** As computed in Section 8.1, $d=4096$, $r=8$ gives a $k=32$ cosine of 0.022. The cost is affordable but the statistics fail first, so we do not claim the method transfers as is to 7B-scale models.
8. **The boundary of one-bit feedback.** It lifts the LLM to 0.716 but leaves 8-way vision, which starts from a low accuracy, at 0.132. We have not overcome with method the fact that what matters is not the quantity of information but *how much of it is right* (Section 5.11).
9. **The echo probe's negative result.** It cut seed variance 4× on vision but did not raise the mean, and had no effect on the LLM or speech (Section 5.12). Prediction and measurement of Eq. 12 differ by about one standard error on vision, and we have not isolated the cause.
10. **The adapter's expressivity is bounded by rank $r$ and the tap.** Our claim is that "a restricted socket still produces meaningful adaptation from the user's stream", not that it replaces full fine-tuning.
11. **The real-model experiment is small.** Section 5.13 runs distilgpt2 (82M parameters) on one base and one target domain, on CPU through onnxruntime, with a fixed 64-dimensional PCA tap and no full fine-tuning ceiling, since the authors' environment has no deep-learning framework. Its 0.42-nat gain (55% of the socket-backpropagation ceiling at $k=32$, 61% at $k=64$) is one point on the scale axis, not a scaling law, and its arithmetic share (17.2% of inference) is larger than the paper's 4.6% because the model is small relative to its vocabulary.
12. **The MoE extension is a simulation.** Section 5.14 runs a 104,448-parameter synthetic MoE with eight experts and top-2 routing. Its routing-invariance proposition is structural and survives scale, but its accuracy numbers (0.849 global against 0.827–0.838 per-expert; base retention 0.410 against 0.594) are the simulation's own, the eight experts are computed densely with only the update masked, and no sparse kernel or prefetch timing was measured. The prefetch precision of 92.41% is mapped onto update coverage as an assumption.

## 10. Conclusion

Instead of making on-device learning cheap, we **placed it on inference cost that had already been paid**. The user's answer is untouched (bit-identical), the extra DRAM is zero bytes for token-shared heads (a conditional theorem; 1.26 MB working set in the model, 215 KB in the reference implementation), the extra arithmetic is 0.04–4.6%, and the extra heat at a 30-second request interval is 3.1 mK. Measuring the head stage directly with a C kernel shows the model is optimistic by 1.24–1.97× (median 1.58×), and that the fused path is 1.98× inference-only at the LLM shape, so the added cost over full inference is 5.7–11.4%. The symmetric two-point estimator cuts direction error 15–450× relative to one point, yet at the same probe count its final accuracy is indistinguishable from one-sided FZOO, and at the same ghost-row count one-sided is better; two points are therefore used where $\epsilon$ must be raised. Labels arriving 20% of the time lift the LLM to 0.826, while one bit alone leaves 8-way vision at 0.132. In exchange, learning is tied to the request stream, the socket dimension and tap bound expressivity, and on a hot device it steps back by itself. On the LLM and diffusion the method reaches the socket-backpropagation ceiling at the same tap (99% on the LLM; 0.055 against 0.054 on diffusion); on vision, doubling the probes brings it to 96% of the ceiling at twice the arithmetic; and on speech the ceiling itself is three points, so the method could not be validated there, and we diagnosed why with the same care (the warp's inverse amplifies the observation noise 5.3×, so even the optimal linear correction is worth +2.6 points). On a real pretrained transformer reading source code, the same estimator cuts held-out cross-entropy by 0.42 nats in 300 requests at $k=32$ and 0.46 nats at $k=64$ — 55% and 61% of what exact socket gradients achieve at the same tap — with a mean direction cosine the variance law predicts to 0.002 (0.172 measured against 0.174 predicted), and with a probe-count effect the original two-seed budget could not resolve (a paired $\Delta$ of −0.044 nats, $p=5.2\times10^{-4}$, better at $k=64$ on 7 seeds out of 7).

Two additions close the thinnest edges of that story. A guard that audits the **correctness** of a fixed anchor set rather than its loss keeps a healthy stream untouched (100.0%, zero rollbacks), repairs a stream corrupted at 80% (0.329 → 0.476) with a fifth of the rollbacks the loss-based guard needs, and with a label-free monitor of the input distribution beside it, keeps that protection bit for bit while it lets a genuine change of task through (0.8646 against 0.8645 unguarded, where the audit alone gives 0.7418). Guarding the past and noticing that the task has moved are then two sensors rather than one threshold; what remains outside both is the drift that redraws the labels and leaves the inputs alone. And on a mixture of experts the same socket rides on the experts the request has already routed to: because it never writes to a router, every routing decision, the load balance and any prefetch schedule are bit-identical to the frozen model's, which is the property that makes adapting a sparsely served model safe at all. The price of going per-expert is slower adaptation (0.849 → 0.827) bought with localised forgetting (base retention 0.410 → 0.594).

---

## Appendix A. Reproduction

| File | Contents |
|---|---|
| `pb_core.py` | backbone and taps (late, mid, input), socket, numpy forward pass, tape path (exact gradients) |
| `piggyback.py` | one-point / two-point / structured / fused streaming probes, Adam, stream driver, anchor guard, norm cap |
| `prep_models.py` | pretraining and caching of the four backbones (`models/`) |
| `exp1_learn.py` | learning-rate grid and the basic learning run |
| `exp4_multiseed.py` | Tables 1 and 2 (seeds 0–6, mean, standard deviation, 95% CI) |
| `exp5_vision.py` | Table 3, Figure 2, exhaustive verification of Proposition 1 |
| `exp6_earlytap.py` | Table 10 (input tap and tail oracle) |
| `exp7_ood.py` | Table 9, Figure 3 (weight-decay and norm-cap frontier) |
| `exp2b_cost.py` | Tables 4–6 (corrected DRAM/FLOP/energy/temperature) |
| `exp2c_gate.py` | Tables 7–8 (gate recomputed on the corrected overhead) |
| `exp8_profile.py` | Table 12 (tracemalloc, perf_counter, synthetic benchmark) |
| `exp3_redteam.py` | Tables 20–23 (directional error, dimension, taps) |
| `exp9_nfuse_ablation.py` | Table 14 and direction cosines (one-sided FZOO against two points, `results_nfuse.json`) |
| `exp10_weak_feedback.py` | Table 15 (labels, sparse labels, one bit, `results_weak.json`) |
| `exp11_echo_probe.py` | Table 16 and echo alignment (`results_echo.json`) |
| `exp12_real_gpt2.py` | Table 17, Figure 5 (distilgpt2 on real text; `prep`, `lrgrid`, `run`, `cos`, `cost`; `results_real.json`) |
| `run_k64_seq.py` | the seven-seed extension of Table 17 at $k=64$ (`run_k_seq.py` for $k=32$, `summarize_k64.py` for the summary and the paired test; `results_k64_7seed.json`, parts in `k64_parts/`) |
| `exp13_drift_v2.py` | Table 24 (nine guard variants over corruption levels and a task-switch stream; grid runner `exp13_grid.py`, analysis `analyze_drift.py`; `results_drift_v2.json`) |
| `exp14_audio_diag.py` | Table 11 and the speech diagnosis (warp geometry, MMSE ceiling, rank and capacity sweeps, overfitting check; `results_audio_diag.json`) |
| `exp15_moe_prefetch.py` | Tables 18–19 and Proposition 5 (synthetic MoE, per-expert sockets, prefetch coverage, routing invariance; driver `exp15_driver.py`; `results_moe.json`, `moe_model.npz`) |
| `exp16_drift_v6.py` | Table 24b and the v6 guard (label-free input-distribution monitor, release and re-anchoring, ablation variants v6a/m/h/l/d/s; `summarize` merges the per-run parts; `results_drift_v6.json`, `results_drift_v6_summary.json`) |
| `make_fig_real.py` | Figure 5 (`real_model.png`) |
| `pig_extra.py` | estimator for arbitrary losses and prescribed probes (shared by exp10 and exp11) |
| `fused_bench.c` | Table 13 (C kernel, libm and polynomial builds, `results_bench*.json`) |
| `summarize_bench.py` | C benchmark → `results_bench.json` (ratios against the model) |
| `make_fig_bench.py` | Figure 4 (`c_bench.png`) |
| `lit_survey.py` · `lit_analyze.py` | literature collection and tagging for Section 7.3 (`lit_analysis.json`) |
| `results_*.json` | raw data, one file per experiment: `results_summary`, `results_cost2`, `results_vision`, `results_ood`, `results_earlytap`, `results_profile`, `results_redteam`, `results_gate2`, `results_real`, `results_nfuse`, `results_weak`, `results_echo`, `results_k64_7seed`, `results_drift_v2`, `results_drift_v6`, `results_audio_diag`, `results_moe` |
| `make_figs2.py` | Figures 1–3 (7-seed bands, vision grid, ID–OOD Pareto) |
| `verify_numbers.py` | cross-check of every number in the text and tables against the JSON raw data (758 checks at the time of writing, over every table and every number quoted in the text) |

Run order:

```
python prep_models.py
python exp1_learn.py tune <domain>
python exp1_learn.py run <domain> <method>
python exp4_multiseed.py <domain> <method> <seed>
python exp5_vision.py cos|bias|train <config>
python exp6_earlytap.py oracle|run <config> <seed>
python exp7_ood.py <domain> <variant> <seed>
python exp2b_cost.py
python exp2c_gate.py
python exp8_profile.py
python exp3_redteam.py <stats|clean|dim|taps|guard>
python make_figs2.py
python exp12_real_gpt2.py prep
python exp12_real_gpt2.py lrgrid bp 0.003 180 99
python exp12_real_gpt2.py run zoa 0.003 0 300
python exp12_real_gpt2.py cos 12 32
python run_k64_seq.py <seed>          # seeds 2..6 at k=64
python run_k_seq.py 32 <seed>         # seeds 2..6 at k=32
python summarize_k64.py
python exp13_drift_v2.py <domain> <guard> <noise> <seed> [switch]
python exp16_drift_v6.py llm v6 0.0 0 1000   # one run of the task change
python exp16_drift_v6.py summarize           # -> results_drift_v6.json + summary
python exp14_audio_diag.py
python exp15_moe_prefetch.py pretrain
python exp15_driver.py 2400 global:0.003 expert1:0.003 expert1p:0.003
python make_fig_real.py
python verify_numbers.py
```

The public archive of this reproduction is at https://github.com/heok0308hth-glitch/Research_paper/tree/main/papers/18-inference-piggyback-learning/reproduce — the estimator and probe families, the exhaustive bias check of Proposition 1 (`exp5_vision.py bias`), the scripts of Sections 5.9–5.12, the raw JSON behind every table, the typesetting pipeline and `verify_numbers.py`. The other experiment scripts listed above belong to the same working tree; what they produced is in `results_*.json` here.

## Appendix B. Hyperparameters and reproduction conditions

The learning settings on which Tables 1 and 2 depend come from a single grid, and the new experiments (exp9–11) reuse that learning rate.

| Item | Tables 1–2 (exp1, exp4) | exp9 (one-sided against two points) | exp10 (feedback) | exp11 (echo, switching) |
|---|---|---|---|---|
| Requests | 2,000 | 2,000 | 2,000 | 1,600 (switch: 800+800) |
| Probes $k$ | 1-point 64, 2-point 32 | 32 / 32 / 16 | 32 | 32 |
| $\epsilon$ | $10^{-2}$ | $10^{-2}$ | $10^{-2}$ | $10^{-2}$ |
| Socket $r$, $P$ | 8, 1024 (diffusion 2048) | 8, 1024 | 8, 1024 | 8, 1024 |
| Learning rate | grid $\{3\cdot10^{-3},10^{-2},3\cdot10^{-2},10^{-1}\}$ | chosen from the same grid | same | 0.1 vision, 0.01 LLM |
| Adam $(\beta_1,\beta_2)$ | 0.9, 0.999 | same | same | same |
| Batch | 1 request | 1 request | 1 request | 1 request |
| Seeds | 7 (0–6), rate chosen on 98·99 | 7 (0–6) | 5 (0–4) | 5 (0–4) |
| EMA $\beta$ (echo) | — | — | — | 0.9 |

| Item | Value |
|---|---|
| C benchmark | `fused_bench.c`, 30 grid points, $T$ 32 (grid), 128 and 256 (large) |
| Compiler | `zig cc` (Clang 22.1.8), `-O3 -march=native`; gcc not installed |
| Exponential | libm `expf` / degree-6 polynomial (+ bit assembly), loss error of the latter $\le 4.7\times10^{-7}$ |
| CPU | Xeon Platinum 8488C, single core, shared VM (run-to-run variation ±20%) |
| Figure 4 | `make_fig_bench.py` → `c_bench.png` |
| Figure 5 | `make_fig_real.py` → `real_model.png` (needs `results_real.json`) |

**The real-model run (Section 5.13).**

| Item | Value |
|---|---|
| Backbone | distilgpt2, fp32 ONNX export (Hugging Face `Xenova/distilgpt2`), onnxruntime 1.31, CPU, 2 threads |
| Tap | last hidden state (the input of the LM head), projected onto 64 principal directions of the base-domain hidden states (98.7% of variance) |
| Socket | $A\in\mathbb{R}^{64\times8}$, $B\in\mathbb{R}^{8\times64}$, $P=1024$; $B=0$ at start, $A$ Gaussian $/\sqrt{64}$ |
| Streams | base: first 400k characters of *Pride and Prejudice* (Gutenberg 1342); target: first 400k characters of CPython `argparse`, `difflib`, `json/encoder`, `random`, `textwrap` |
| Request | 32-token window, 24 predictions (positions 8–30) |
| Length | 300 requests; learning rate chosen on a separate 180-request dev stream (seed 99) |
| Probes, $\epsilon$ | $k=32$ and $k=64$, $\epsilon=10^{-2}$, two-point |
| Learning rate | grid $\{3\cdot10^{-3},10^{-2},3\cdot10^{-2}\}$; both methods chose $3\cdot10^{-3}$ |
| Seeds | 0–6 at $k=32$ and at $k=64$ (the $k=64$ seeds 0–1 reproduce the first run to the digit) |
| Evaluation | 30 held-out target windows (690 predictions); 24 base windows (552 predictions) |

Code layout: exp9 is `exp9_nfuse_ablation.py` (results `results_nfuse.json`), exp10 is `exp10_weak_feedback.py` (`results_weak.json`), exp11 is `exp11_echo_probe.py` (`results_echo.json`), exp12 is `exp12_real_gpt2.py` with `results_real.json`, the shared estimator is `pig_extra.py`, and the C kernel is `fused_bench.c` (`results_bench.json`).

The strengthening runs: exp13 is `exp13_drift_v2.py` (guards, `results_drift_v2.json`), exp14 is `exp14_audio_diag.py` (speech diagnosis, `results_audio_diag.json`), and exp15 is `exp15_moe_prefetch.py` (MoE, `results_moe.json`). Every experiment ran on two workers, and each run is stored as an individual part file (`results_parts/`) so that repeated runs are avoided.

**The strengthening runs (Sections 5.7, 5.13, 5.14 and 6.4).**

| Item | Value |
|---|---|
| Table 17 extension | driver, hidden-state cache and protocol of exp12; 300 requests, lr $3\cdot10^{-3}$, $\epsilon=10^{-2}$, two-point, seeds 0–6 at $k=32$ and $k=64$; single-threaded BLAS to hold memory; 122–141 s per run |
| Table 11 (speech) | S4 stream, 4,000 samples per cell, seeds 5/7/8, identical backbone; MMSE computed in closed form from the population moments of the corrupted features |
| Table 24 (guards) | 2,000 requests, 7 seeds (0–6), identical stream, probes, learning rate and socket per row; only the decision rule changes; task switch at request 1,000 ($L5 \to L3b$, evaluated on $L3b$) |
| guard v5 constants | 64 anchors, rolling window 12 checks, error margin +2, patience 2, rollback to the least-error state in the window, lr $\times$ 0.85 (2% recovery per step) |
| Tables 18–19 (MoE) | synthetic MoE of 104,448 parameters ($d=64$, $V=32$, $L=16$, 2 layers, $E=8$, top-2, expert width 96), pretrained 2,500 steps on $L1$; 2,000 requests, 5 seeds (0–4), lr $3\cdot10^{-3}$; full fine-tuning contrast 200 steps $\times$ 32 samples at lr $10^{-3}$ |

## Appendix C. Device constants

$T_{\text{amb}} = 25\,^\circ$C, $T_{\text{env}} = 45\,^\circ$C, $R_{\text{th}} = 6$ K/W, $C_{\text{th}} = 8$ J/K,
$P_{\text{idle}} = 0.35$ W, $P_{L0} = 0.18$ W, $\beta = \ln 3/55$ K$^{-1}$, DRAM 5 pJ/bit, fp16
0.2 pJ/FLOP, bandwidth 30 GB/s, effective 8 TFLOPS, SLC 8 MB, ghost kernel efficiency 0.5, output tile $n_b=1024$.

## References

Horowitz, M. (2014). Computing's energy problem (and what we can do about it). *IEEE International Solid-State Circuits Conference (ISSCC)*, 10–14.

Spall, J. C. (1992). Multivariate stochastic approximation using a simultaneous perturbation gradient approximation. *IEEE Transactions on Automatic Control*, 37(3), 332–341.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*. arXiv:2106.09685.

Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). Fine-tuning language models with just forward passes. *NeurIPS 2023*. arXiv:2305.17333.

Gao, L., Ziashahabi, A., Niu, Y., Avestimehr, S., & Annavaram, M. (2025). MobiZO: Enabling efficient LLM fine-tuning at the edge via inference engines. *EMNLP 2025*, 20206–20223. doi:10.18653/v1/2025.emnlp-main.1022.

Bocha, A. (2025). N-FUSE: A fused-execution framework for fast, backprop-free LLM training on mobile NPUs. Technical report, under review. https://anirudh1023.github.io/projects/n-fuse.

Park, J., Hong, Y., Kim, S., & Lee, J. (2026). Memory-efficient structured backpropagation for on-device LLM fine-tuning. *ACL 2026 (Industry Track)*, 906–916. doi:10.18653/v1/2026.acl-industry.62. (The MeBP baseline is Apple Machine Learning Research, 2024.)

Chen, G., Niu, S., Li, G., Zhang, Y., Shan, S., Miao, C., & Yang, J. (2026). EVA-0: Test-time model evolution with only two forward passes per sample. *NeurIPS 2026*. arXiv:2605.18867.

Chen, Z., Lin, H., Zhang, C., Yan, X., Yang, Y., & Shu, Y. (2026). AR1-ZO: Topology-aware rank-1 zeroth-order queries for high-rank LoRA fine-tuning. arXiv:2605.19767.

Tan, L., Zhao, Y., Yang, Y., Zhang, R., Yu, X., & Zhang, Z. (2026). GRZO: Group-relative zeroth-order optimization for large language model fine-tuning. *Findings of EMNLP 2026*, 36551–36581. doi:10.18653/2026.findings-emnlp.1711.

Fang, J., Jin, C., Man, T., Chang, Y., & Gu, B. (2026). LOZO+: Provably efficient zeroth-order fine-tuning via greedy low-rank subspace selection. *ICML 2026*, PMLR 306.

Lang, Y., Wang, C., Zhang, Y., Hong, M., & Zhang, Z. (2026). Powering up zeroth-order training via subspace gradient orthogonalization (ZO-Muon). *NeurIPS 2026*. arXiv:2602.17155.

Cynn, Y. (2026). River learning: Forward-only path carving without backpropagation. Zenodo preprint. doi:10.5281/zenodo.19200560.

Snell, C., Lee, J., Xu, K., & Kumar, A. (2026). TIDE: Temporal incremental draft engine for self-improving LLM inference. *SC26*. arXiv:2602.05145.

Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS 2022*. arXiv:2205.14135.

Wijmans, E., Huval, B., Hertzberg, A., Koltun, V., & Krähenbühl, P. (2025). Cut your losses in large-vocabulary language models. *ICLR 2025*. arXiv:2411.09009.

Hsu, P.-L., Dai, X., Kothapalli, V., Song, Q., Tang, S., Zhu, S., Shimizu, S., Sahni, S., Ning, H., & Chen, Y. (2024). Liger Kernel: Efficient Triton kernels for LLM training. arXiv:2410.10989.

Niu, S., Miao, C., Chen, G., Wu, P., & Zhao, P. (2024). Test-time model adaptation with only forward passes (FOA). *ICML 2024*. arXiv:2404.01650.

Wang, X., & Wang, T. (2026). FOZO: Forward-only zeroth-order prompt optimization for test-time adaptation. *CVPR 2026*, 7936–7945.

Zhang, R., Niu, S., Deng, Q., Dong, Y., Chen, J., & Zeng, R. (2026). ZOTTA: Test-time adaptation with gradient-free zeroth-order optimization. arXiv:2603.14254.

Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). Tent: Fully test-time adaptation by entropy minimization. *ICLR 2021*. arXiv:2006.10726.

Wang, Q., Fink, O., Van Gool, L., & Dai, D. (2022). Continual test-time domain adaptation. *CVPR 2022*.

Niu, S., Wu, J., Zhang, Y., Chen, Y., Zheng, S., Zhao, P., & Tan, M. (2023). Towards stable test-time adaptation in dynamic wild world (SAR). *ICLR 2023*. arXiv:2302.12400.

Jia, H., Kwon, Y. D., Orsino, A., Dang, T., Talia, D., & Mascolo, C. (2024). TinyTTA: Efficient test-time adaptation via early-exit ensembles on edge devices. *NeurIPS 2024*, 43274–43299.

Ma, X., Kwon, Y. D., & Ma, D. (2025). EmbodiTTA: Resource-efficient test-time adaptation for embodied visual systems (OD-TTA). arXiv:2505.00986.

Cha, H., Kim, D. M., Chung, H. W., Gong, T., & Lee, S.-J. (2025). SNAP: Low-latency test-time adaptation with sparse updates. *NeurIPS 2025*. arXiv:2511.15276.

Lee, K. M., Im, Y., Huh, J. H., & Han, T. H. (2018). Adaptive thermal property control technique for holistic thermal management of mobile devices. *IEICE Electronics Express*, 15(10), 1–7. doi:10.1587/elex.15.20180187.

Sahin, O., & Coskun, A. K. (2015). On the impacts of greedy thermal management in mobile devices. *IEEE Embedded Systems Letters*, 7(2), 55–58. doi:10.1109/LES.2015.2420664.

The collectors used for the literature count are `lit_survey.py`, with tagging and intersection scanning in `lit_analyze.py`; results are in `lit_analysis.json` (9,878 papers, 5,337 core, intersection table). Every cited item carries a bibliography verified by search.
