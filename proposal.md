# Sparse Superposition Decoding for Recurrent Memory: A Controlled Empirical and Theoretical Study

**Research proposal — independent study**  
**Author:** Surya Manoj, International Institute of Information Technology, Hyderabad  
**Date:** 13 December 2026  
**Status:** Independent study.

---

## Abstract

Recurrent state models compress history into a fixed-size state. A fixed-size matrix state is a superposition of many key–value associations, and a single linear query exposes only a \(d\)-dimensional projection of it. The readout can be the binding constraint even when the state is sufficient; this study quantifies that bottleneck. This is an independent study of a quantitative question: **how much readout capacity does a fixed-size state support, and at what compute?**

This proposal turns the readout bottleneck into a quantitative **capacity–compute** problem. We treat a matrix state as a sparse superposition code,

\[
S=\sum_{i=1}^{C} v_i k_i^\top,
\]

where each key–value atom \((k_i,v_i)\) is sparse. A single linear query \(S q\) exposes only \(O(d)\) associations because of superposition interference. \(T\) probes plus a sparse decoder can expose up to \(O(Td)\) associations, bounded by the state’s bit capacity \(d^2/s\). We will:

1. prove a one-probe lower bound, a multi-probe upper bound for structured/sparse codes, and a bit-capacity upper bound;
2. introduce **decoder-aware training** of sparse keys and values;
3. compare **atom-level decoding** against **slot-level attention** at equal state size and compute; and
4. map the regime where atom-level readout beats slot selection.

The result is a capacity–compute frontier for recurrent memory, with a practical diagnostic for when to spend compute on decoding rather than on a larger state or a KV cache. This is a controlled empirical and theoretical study: it does not claim language-model-scale performance. Focus/protected writes are treated as a complementary write-side extension, not the headline.

---

## 1. Executive summary

**Problem.** A fixed-size recurrent state is the only way to get \(O(1)\) memory at long context, but it is a lossy superposition. The readout can be the bottleneck even when the state is sufficient, yet the field lacks a quantitative account of how much readout capacity a fixed state supports. This study asks: *how much can readout buy, and at what compute?*

**Key idea.** A matrix state is not a single vector; it is a set of \(d^2\) measurements of many rank-one atoms. The standard readout uses one query and gets one \(d\)-dimensional projection. A decoder can use \(T\) probes and sparse recovery to demix atoms that a single query cannot separate. Capacity scales with probes until the state’s bit capacity is reached:

\[
C_{\text{capacity}}(T,s)\;\approx\;\min\!\left(Td,\;\frac{d^2}{s}\right)
\]

up to logarithmic factors and constants. For one-hot/addressing codes \((s=1)\), \(T=d\) reaches the \(d^2\) table limit. For dense atoms \((s=d)\), capacity is \(O(d)\) and extra probes improve accuracy but not the number of storable associations.

**Method.** Sparse key/value heads, a matrix or block-sparse state, a cheap linear default readout, and a sparse decoder that fires only when a trigger detects interference. The decoder is trained with a reconstruction loss on stored atoms, and the code heads are trained to be decodable (“decoder-aware” sparse coding).

**Experiments.** A synthetic phase diagram first (no training), then a state-size-matched MQAR benchmark that separates **slot selection** from **within-slot superposition**, with attention-over-state, gated linear, HOLA/SeKV-style, and full-KV baselines at equal bytes and FLOPs. The headline models are small (roughly \(0.1\)M–\(1\)M parameters); a \(2\)M–\(5\)M robustness check is optional, not a gate.

**Bet.** In the regime where the state is sufficient and the readout is the bottleneck, atom-level decoding can buy capacity that slot attention cannot, at a compute cost paid only on trigger. If the decoder cannot beat attention at equal compute in the within-slot regime, the idea is falsified and we pivot to a theory/diagnostic paper or to the write-side focus extension.

**Scope.** This is a controlled empirical and theoretical study, not a language-model-scale demonstration. The experiments use the same small-scale regime as the readout-bottleneck pilot work (1–2 layers, roughly \(10^5\)–\(10^6\) parameters), because that regime isolates the mechanism. The claims are about the capacity frontier and the readout mechanism; we make no frontier-LM claims. This makes the paper a natural fit for TMLR, where correctness and controlled evidence matter more than scale.

---

## 2. Background and gap

### 2.1 The readout-bottleneck hypothesis

A recurrent layer raises two separable questions:

- **Readout class:** what function of the state can be computed at a given time?
- **State-tracking class:** what the recurrence computes over time.

The distinction matters because a readout can be expressive at a fixed state without changing the recurrence's asymptotic power. A related unpublished manuscript (Manoj, 2026) develops this distinction qualitatively and reports controlled pilot experiments. **This proposal is independent**: it does not rely on that manuscript's results, and it does not re-claim the qualitative separation. We use the distinction only to motivate a quantitative question.

The pilot evidence is summarized below. It is included to make the regime map concrete, not as a premise of the new study.

| Setting | Pilot result | Interpretation |
|---|---|---|
| \(A_5\), block-dense state, length 5120 | attention readout **87.9** vs linear **40.0** | state is sufficient; readout is the bottleneck |
| \(A_5\), diagonal state, length 5120 | attention **1.7**, linear **1.7** | state is insufficient; readout cannot rescue it |
| MQAR 16 pairs / 16 distractors | attention **37.6** vs gated linear **23.6** | interference regime; attention helps |
| MQAR 16 pairs / 0 distractors | attention **10.6** vs gated linear **15.3** | easy regime; attention can hurt |
| Cascade state, random init | initialization can dominate the readout gap | optimization is a third axis |

These are small-scale synthetic results (1–2 layers, roughly \(10^5\) parameters). They motivate the capacity question but are not the evidence for it. The accompanying diagnostic is: compare a linear and an attention readout **at fixed state**. A zero gap suggests spending on the transition or initialization; a positive gap suggests the readout is the bottleneck, subject to checks on interference, state content, attention commitment, and slot geometry. The new study asks whether a decoder can beat both in the regime where the state is sufficient.

### 2.2 The quantitative gap

The qualitative separation motivates a quantitative question that stands on its own. Existing work does not:

- quantify how many associations a fixed state can support;
- distinguish **slot-level selection** from **atom-level decoding** inside a slot;
- compare readout mechanisms at equal state size, parameters, and FLOPs;
- provide a theory of readout capacity as a function of probes and sparsity;
- test at a scale beyond \(\sim 10^5\) parameters.

This proposal is an **independent study** of that gap. It does **not** re-claim “readout is not recurrence.” It asks: *given that the state is sufficient, how much readout capacity can we buy, and with what compute?*

### 2.3 Related work

The proposal sits at the intersection of five literatures.

**Associative memory capacity and sparse recovery.**
- Cabannes, Dohmatob & Bietti, *Scaling Laws for Associative Memories* (ICLR 2024): dense associative memory capacity and scaling laws; capacity is \(O(d)\) for dense codes.
- Mazumdar & Bartlett, *Associative Memory via a Sparse Recovery Model*: sparse recovery as associative memory.
- Joseph & Barron, *Sparse Superposition Codes*: sparse superposition for communication; near-optimal decoding, but not a sequence-memory/query model.
- *Towards a mathematical theory of superposition* (2026): support recovery for low-coherence dictionaries.
- CS-VLM (2025): compressed sensing at the attention output, not in a recurrent state.

**Adaptive-resolution and KV compression.**
- HOLA (2026): delta-rule state plus a bounded exact KV cache; residual-triggered writes.
- SeKV (2026): resolution-adaptive KV cache; trained zoom-in restores spans at decode.
- DART (2026): differentiable associative recollection for dense long-context retrieval.
- DMC (ICML 2024): learned online KV merging.
- StreamingLLM / attention sinks, H2O, SnapKV, landmark attention, memorizing transformers: keep or retrieve important tokens.

**State compression and efficient sequence models.**
- SinkState (2026): low-rank SVD of recurrent states.
- Nazari & Rusch (2026): state reduction in linear attention.
- DeltaNet, Gated DeltaNet, Mamba-2, Titans, ATLAS, TTT: gated/surprise-based state updates and test-time memory.
- Integral DeltaNet (2026): fast delta state plus integral history state.

**Binding and structured memory.**
- PAM (2026): phase-associative memory with complex states.
- HRR / Hrrformer / Kathleen Remembers: circular-convolution binding, superposition, unbinding, cleanup.
- Product-key memory / memory layers: large addressing tables, not superposition decoding.

**Theory of expressivity.**
- Merrill et al., *The Illusion of State*; Barrington (1989): circuit-complexity limits; a fixed-depth readout cannot enlarge the state-tracking class.

### 2.4 The gap

No existing work provides all of:

1. a **capacity–compute frontier** for a fixed-size recurrent state;
2. an **atom-level decoder** that goes beyond slot selection;
3. **decoder-aware training** of sparse keys and values;
4. an **equal-state, equal-compute** comparison against attention-over-state and KV-compression baselines;
5. a clean statement of when the frontier collapses to addressing/table lookup.

That is the slot this proposal targets.

---

## 3. Research questions and hypotheses

| ID | Question | Hypothesis | Experiment | Kill signal |
|---|---|---|---|---|
| RQ1 | Does a single linear query saturate at \(C=O(d)\), independent of sparsity? | Yes: interference variance \(\approx C/d\), so constant error requires \(C=O(d)\). | Synthetic phase diagram, \(T=1\). | A decoder recovers \(C\gg d\) from one probe. |
| RQ2 | Can \(T\) probes extend capacity to \(O(Td)\)? | Yes for structured/sparse codes; random sparse codes may be harder. | Synthetic, \(T\in\{2,4,8,d\}\); structured vs random. | No improvement over \(T=1\) at any \(T\). |
| RQ3 | Does decoder-aware training improve the frontier over random codes + OMP? | Yes: lower coherence, better support F1, better recall at equal state. | MQAR with learned sparse codes vs fixed random codes. | Learned codes are less decodable than random codes. |
| RQ4 | Does atom-level decoding beat slot-level attention at equal state size and compute? | Only in the within-slot superposition regime, not on slot-selection tasks. | MQAR slot-vs-atom benchmark. | Decoder never beats attention at equal compute. |
| RQ5 | Can a trigger capture most of the gain at a fraction of the compute? | Yes: residual/variance triggers approach oracle at low trigger rates. | Trigger ablations; oracle vs residual vs learned. | Trigger must fire always to win. |
| RQ6 | Does focus/protected write allocation help in the state-bottleneck regime? | Only with protected slots and a capacity-allocation theorem. | Optional extension; diagonal/state-limited tasks. | Scalar importance gives no gain over gating. |

---

## 4. Formal model

### 4.1 State and atoms

Let \(d_m\) be the **memory dimension** and \(d_{\text{model}}\) the hidden width. The state is a matrix

\[
S_t=\sum_{i=1}^{C_t} v_i k_i^\top\in\mathbb{R}^{d_m\times d_m},
\]

with keys \(k_i\in\mathbb{R}^{d_m}\) and values \(v_i\in\mathbb{R}^{d_m}\). We assume:

- \(\|k_i\|_2=\|v_i\|_2=1\);
- \(\|k_i\|_0\le s\), \(\|v_i\|_0\le s\) (sparse atoms);
- \(C_t\) atoms in the state at time \(t\);
- optional normalization vector \(z_t=\sum_i k_i\);
- optional delta-rule or gated update (Section 5.3).

A **slot state** is the special case where keys are one-hot slot identities. A **dense superposition state** is the case \(s=d_m\). The sparse distributed regime is \(1<s<d_m\).

### 4.2 Readout modes

| Mode | Computation | Cost | Use |
|---|---|---|---|
| Direct | \(y_t=S_t q_t\) | \(O(d_m^2)\) | default, cheap |
| Multi-probe | \(Y_t=S_t Q_t\), \(Q_t\in\mathbb{R}^{d_m\times T}\) | \(O(Td_m^2)\) | decoder input |
| Full state | \(Y_t=S_t\) | \(O(d_m^2)\) memory | analysis / upper bound |
| Decode-and-select | \(D_\theta(S_t,Q_t,q_t)\to\{(\hat k_i,\hat v_i,\hat c_i)\}\) | \(O(Td_m^2)\) + decoder | retrieve one atom |
| Decode-and-correct | \(y_t=S_t q_t+\Delta_\theta(S_t,Q_t,q_t)\) | \(O(Td_m^2)\) | language-model readout |

The decoder is a **nonlinear** function of the state. This is the crucial difference from standard linear/gated readouts and from slot attention: attention selects or mixes slots; a decoder can demix atoms inside a superposition.

### 4.3 Interference and the capacity trilemma

For a query \(q=k_1\),

\[
S q=v_1+\underbrace{\sum_{i\ge 2}(k_i^\top k_1)v_i}_{z}.
\]

For random unit keys, \(\mathbb{E}[k_i^\top k_1]=0\) and \(\operatorname{Var}(k_i^\top k_1)\approx 1/d_m\), so

\[
\mathbb{E}\|z\|_2^2\approx \frac{C-1}{d_m}.
\]

Thus a single probe has constant error only when \(C=O(d_m)\), independent of \(s\). Query sparsity does not help: the interference from the other \(C-1\) atoms is dense even if each value is sparse.

The state has \(b d_m^2\) bits. An \(s\)-sparse key–value pair costs approximately

\[
2s\log(d_m/s)+2sb
\]

bits. Therefore

\[
C_{\max}\approx \frac{b d_m^2}{2s(\log(d_m/s)+b)}.
\]

This gives three regimes:

1. **Addressing** \((s=1\), one-hot/disjoint blocks\()\): capacity \(d_m^2\), \(O(1)\) table lookup. This is the slot-state limit.
2. **Dense superposition** \((s=d_m)\): capacity \(O(d_m)\), linear readout. This is standard linear attention / DeltaNet.
3. **Sparse distributed** \((1<s<d_m\), random supports\()\): capacity between \(O(d_m)\) and \(d_m^2/s\); requires sparse factorization or a learned decoder. This is the open, hard regime.

The uncomfortable fact: **the \(d^2\) capacity lives in the addressing regime, where “decoding” is a table lookup.** Random sparse codes do not automatically give \(d^2\). The paper must map exactly where the frontier leaves the table regime.

### 4.4 Target theorems

We distinguish **established results**, **target theorems**, and **open problems**.

**T1 — One-probe lower bound (target; proof sketch in Appendix B).**  
Any decoder that sees only \(y=S q\) has minimax error \(\Omega(\sqrt{C/d_m})\) for recovering \(v_1\). Constant error requires \(C=O(d_m)\), independent of \(s\).

**T2 — Multi-probe upper bound (target, structured/sparse codes).**  
With \(T\) probes \(Y=S Q\) and a polynomial decoder, the error for a target atom is

\[
O\!\left(\sqrt{\frac{C}{d_m T}}\right)
\]

up to constants and logarithmic factors, provided \(C\) is below the bit-capacity bound. Reliable recovery is possible for

\[
C=O(Td_m).
\]

The bound is tight for structured codes; extending it to random sparse codes is open. This is the central theoretical risk and the central empirical question.

**T3 — Bit-capacity upper bound (established by counting).**  
Any state with \(b d_m^2\) bits stores at most

\[
C\le \frac{b d_m^2}{2s(\log(d_m/s)+b)}
\]

\(s\)-sparse pairs. This caps T2. For \(s=d_m\), the cap is \(O(d_m)\); for \(s=1\), it is \(O(d_m^2)\).

**T4 — Structured-code achievability (target; straightforward).**  
For disjoint \(s\times s\) block supports, there is a block-lookup decoder that recovers all

\[
C=\frac{d_m^2}{s^2}
\]

atoms exactly in \(O(d_m^2)\) time. This is the table regime.

**T5 — Slot–atom separation (target; structured version provable).**  
A slot state with \(L\) slots and one key/value per slot can recover at most \(L\) atoms exactly with a slot readout. A superposition state of the same number of scalar entries \(B=d_m^2\), with \(s\)-sparse atoms and \(T=d_m\) probes, can recover up to

\[
\min\!\left(d_m^2,\frac{d_m^2}{s}\right)
\]

atoms in the structured/bit-bound regimes. For \(L=d_m\) slots and \(s<d_m\), the atom-level decoder exceeds the slot capacity. If multiple atoms share a slot, attention returns a mixture and cannot demix it without within-slot decoding.

**T6 — Dense-atom negative result (target).**  
For \(s=d_m\), the capacity is \(O(d_m)\); extra probes improve accuracy at fixed \(C\) but cannot increase the number of storable atoms beyond the bit bound. There is no free \(d^2\) for dense history.

**What is not claimed:**

- no polynomial-time guarantee for random sparse factorization at \(C\sim d_m^2/s\);
- no state-tracking gains; the readout cannot change the recurrence class (standard circuit-complexity results; Merrill et al.);
- no replacement for a KV cache at long context;
- no free \(d^2\) for dense atoms;
- no finite-temperature separation result for attention (the hard-attention separation is a function-class statement; the finite-temperature version is not claimed).

### 4.5 The capacity–compute frontier

Combining T1–T3, the working hypothesis is

\[
\boxed{
C_{\text{capacity}}(T,s)\;=\;\Theta\!\left(\min\!\left(Td_m,\;\frac{d_m^2}{s}\right)\right)
}
\]

up to logarithmic factors and constants, with the understanding that:

- \(T=1\): \(C=O(d_m)\), independent of \(s\);
- \(T=d_m\): \(C=d_m^2/s\); for \(s=1\), \(d_m^2\); for \(s=d_m\), \(d_m\);
- increasing \(T\) buys capacity until the bit bound; after that, only sparsity/code structure helps;
- the random sparse regime may require more probes or a learned decoder than the structured regime.

This frontier is the paper’s central object. The experiments will measure it; the theory will bound it; the architecture will try to approach it.

### 4.6 Relation to attention over state

Attention over \(L\) slots computes a convex combination of \(L\) value vectors. It can select a slot or mix slots, but it cannot recover an atom that is a superposition of multiple atoms **within** a slot unless the attention weights happen to isolate it. Slot-level attention therefore has an addressing capacity of at most \(L\) atoms per readout. Atom-level decoding can exceed \(L\) only when the atoms are separable in the superposition (sparse keys/values, low coherence, enough probes).

This is the precise sense in which the new paper goes beyond slot-level attention: **slot selection vs atom decoding**, not “attention vs no attention.”

---

## 5. Method

### 5.1 Architecture overview

```
token x_t
  ├─ sparse key head   k_t = normalize(topk_s(W_k x_t))
  ├─ sparse value head v_t = normalize(topk_s(W_v x_t))
  └─ query head        q_t = W_q x_t
        │
        ▼
state update: S_t = S_{t-1} + v_t k_t^T   (or delta/gated)
        │
        ▼
cheap readout: y_t = S_t q_t
        │
        ├─ trigger? ── no ──► output W_o y_t
        │
        └─ yes ──► probes Y_t = S_t Q_t
                     │
                     ▼
              sparse decoder D_θ(Y_t, q_t)
                     │
                     ▼
              corrected y_t (or selected v_t)
```

The default path is as cheap as linear attention. The expensive path is paid only when the trigger fires.

### 5.2 Sparse code heads

- \(k_t=\operatorname{normalize}(\operatorname{topk}_s(W_k x_t))\);
- \(v_t=\operatorname{normalize}(\operatorname{topk}_s(W_v x_t))\);
- straight-through estimator for the top-\(k\) support;
- anneal \(s\) during training (start dense, anneal to target sparsity);
- optional per-head \(s\);
- optional structured codebook: disjoint blocks, fixed random supports, or learned supports.

Two design choices:

1. **Fixed structured codebook.** Known supports, easy theory, block decoder, less flexible. Recommended first.
2. **Learned sparse codes.** Flexible, data-dependent, harder optimization and theory. Recommended as an ablation, then as the main method if it improves the frontier.

### 5.3 State updates

**Additive:**

\[
S_t=S_{t-1}+v_t k_t^\top.
\]

**Delta rule:**

\[
S_t=S_{t-1}(I-\beta_t k_t k_t^\top)+\beta_t v_t k_t^\top.
\]

The delta rule writes the residual \(v_t-S_{t-1}k_t\), which is a form of surprise-based importance; it helps erase collisions and is compatible with sparse codes. It does not change the capacity analysis, but it changes the empirical frontier.

**Gated:**

\[
S_t=g_t\odot S_{t-1}+(1-g_t)\odot v_t k_t^\top
\]

with a learned gate. This is the write-side “focus” baseline; it is not the headline.

**Block-sparse variant:**

\[
S_t=\operatorname{blockdiag}(S_{t,1},\dots,S_{t,L}),\qquad S_{t,l}\in\mathbb{R}^{d_b\times d_b}.
\]

Each block is a small superposition memory; block attention selects a block, and the decoder operates within the selected block. This is the bridge to slot attention: many small slots vs fewer rich blocks at equal state bytes.

### 5.4 Decoders

| Decoder | Input | Assumption | Cost | Role |
|---|---|---|---|---|
| Linear | \(S q\) | none | \(O(d_m^2)\) | default / lower bound |
| Soft threshold | \(S q\) | \(v\) is \(s\)-sparse | \(O(d_m)\) | fast baseline |
| OMP | \(S q\), value dictionary | low coherence | \(O(k d_m^2)\) | classical sparse recovery |
| Matrix-OMP | \(S Q\) | atoms rank-one, sparse | \(O(k d_m^2 T)\) | multi-probe |
| Amortized \(D_\theta\) | \(S q, S Q, q\) | learned code distribution | \(O(d_m^2 T)\) | fixed inference FLOPs |
| Block decoder | selected block | disjoint supports | \(O(d_m^2)\) | structured/table regime |

The amortized decoder is the architectural contribution: it learns the code distribution and the interference structure, and it can beat OMP on learned codes at fixed inference cost. It is trained on synthetic superpositions first, then fine-tuned end-to-end.

### 5.5 Trigger and adaptive compute

Candidate trigger statistics:

- residual norm \(\|v_t-S_{t-1}k_t\|\);
- probe variance \(\|S_t Q_t\|\) across random probes;
- learned confidence head \(c_\theta(S_t,q_t)\);
- collision score from a key sketch (optional);
- oracle trigger for upper bounds.

Training objective:

\[
\mathcal{L}=\mathcal{L}_{\text{task}}+\lambda_{\text{dec}}\mathcal{L}_{\text{dec}}+\lambda_{\text{sup}}\mathcal{L}_{\text{sup}}+\lambda_{\text{comp}}\mathbb{E}[\text{trigger}].
\]

Use stochastic unfolding during training so the model does not see only clean linear readouts, and so the decoder does not see only OOD states. Calibrate the trigger against an oracle: the gap between learned and oracle trigger is a first-class result.

### 5.6 Training objectives

**Task loss.** Standard next-token / MQAR cross-entropy.

**Decoder reconstruction loss.** On a random subset of stored atoms:

\[
\mathcal{L}_{\text{dec}}=\sum_i\left(\|\hat v_i-v_i\|_2^2+\operatorname{BCE}(\hat{\text{supp}}_i,\text{supp}_i)\right).
\]

**Support loss.** BCE on key and value supports; straight-through.

**Compute penalty.** \(\lambda_{\text{comp}}\mathbb{E}[\text{trigger}]\), annealed.

**Decoder-aware code training.** The key idea: shape the codes so they are decodable. Measure coherence \(\mu=\max_{i\ne j}|k_i^\top k_j|\) and support overlap; add a regularizer or use the decoder loss as the shaping signal. This is “learned compressed sensing,” not just “apply OMP.”

**Two-stage training.** (1) Pretrain the decoder on synthetic superpositions with known atoms; (2) fine-tune end-to-end with the task loss and a small decoder loss. This stabilizes training and gives a strong decoder baseline.

### 5.7 Block-sparse / slot-matched variant

At total state budget \(B\):

- **Slot baseline:** \(L_s\) slots of width \(d_s\), \(B=L_s d_s\); attention over slots; optional per-slot keys.
- **Block-sparse state:** \(L\) blocks of width \(d_b\), \(B=L d_b^2\); block attention + within-block decoder.
- **Single matrix:** \(L=1\), \(d_b=d_m\), \(B=d_m^2\).

This gives a clean comparison at equal bytes:

| State | Parameters/bytes | Readout | Capacity |
|---|---|---|---|
| Slot | \(B=L_s d_s\) | attention over \(L_s\) slots | at most \(L_s\) exact atoms |
| Block | \(B=L d_b^2\) | block attention + decoder | up to \(L\min(T_b d_b,d_b^2/s)\) |
| Matrix | \(B=d_m^2\) | decoder | up to \(\min(Td_m,d_m^2/s)\) |

The block variant is the main architecture if it matches a slot-attention baseline; the single matrix is the clean theoretical case.

### 5.8 Optional focus/protected writes

This is a **write-side complement**, not the headline.

- Scalar importance weighting is gating; it changes SNR but not the capacity exponent.
- Protected slots are a small cache inside the state; without a capacity-allocation theorem they invite “why not a KV cache?”
- The only strong version is: a fixed state budget split between \(P\) protected slots for must-keep facts and a dense superposition for the long tail, with a learned router and a theorem for the optimal \(P\).

Decision gate: include this only if the decoder fails in the **state-bottleneck** regime (e.g., diagonal MQAR where the linear-vs-attention gap is ~0), or if the main paper has room for a clean allocation theorem. Otherwise it is a separate paper.

---

## 6. Experimental plan

### 6.1 Synthetic phase diagram (first; 1–2 days)

No training. Sample \(C\) atoms, form \(S\), run decoders, measure recovery.

**Grid:**

- \(d_m\in\{16,32,64\}\);
- \(C/d_m\in\{0.5,1,2,4,8\}\);
- \(s\in\{1,2,4,8,d_m\}\);
- \(T\in\{1,2,4,8,d_m\}\);
- structured (disjoint blocks) vs random supports;
- keys/values: random signed sparse, Gaussian sparse, block-sparse;
- decoders: linear, soft threshold, OMP, matrix-OMP, amortized (pretrained).

**Metrics:**

- relative value error \(\|\hat v_1-v_1\|/\|v_1\|\);
- support F1 for keys and values;
- exact recall (cosine \(>0.9\));
- success rate vs \(C/d_m\).

**Money figure:** phase transition at \(C\sim Td_m\), second transition at the bit bound \(d_m^2/s\). Overlay T1–T3 curves.

**Go/no-go:**

- If no decoder recovers \(C>d_m\) at \(T=1\), T1 is confirmed and the one-probe regime is closed.
- If \(T=8\) or \(T=d_m\) does not extend recovery beyond \(C\sim d_m\), T2 is false for the tested codes; pivot to structured codes or a theory/diagnostic paper.
- If structured codes reach the bit bound but random codes do not, report the gap as a central result.

### 6.2 MQAR slot-vs-atom benchmark

Adapt an existing MQAR harness. Two task families:

**Task A — slot selection / interference (continuity).**  
16 pairs, 16 distractors, 16 queries; establish the slot-attention baseline. This is the “attention already wins” baseline; the decoder must not hurt.

**Task B — within-slot superposition (new).**  
Fix state budget \(B\); assign \(C>L\) pairs to \(L\) slots/blocks so multiple pairs share a slot. The slot readout selects the slot but returns a mixture; the matrix/block decoder can use the keys to demix. Vary:

- \(C\in\{32,64,128\}\);
- \(s\in\{2,4,8\}\);
- \(L\in\{1,4,16\}\) at fixed \(B\);
- distractors \(D\in\{0,16,64\}\);
- key noise (fuzzy keys).

**Task C — easy control.**  
16 pairs, 0 distractors; attention is not needed; the decoder should not be triggered.

**Task D — many distractors / \(C\gg d_m\).**  
Stress the frontier; expect failure beyond the bit bound; use it to locate the boundary.

**State-size matching:**

- \(B=1024\): matrix \(d_m=32\); slot baseline \(L_s=32,d_s=32\); block variants \(L=4,d_b=16\), \(L=16,d_b=8\).
- \(B=4096\): matrix \(d_m=64\); slot baseline \(L_s=64,d_s=64\); block variants.
- Also include a native \(L=4,d=32\) slot control.

**Baselines:**

- slot linear, slot gated linear, slot attention, slot hybrid;
- matrix linear, matrix gated, matrix + decoder;
- block attention + decoder;
- HOLA-style state + bounded exact window;
- DMC/SeKV-style compressed KV;
- full KV (upper bound);
- oracle keys / oracle decoder (upper bound).

**Metrics:** exact recall, value MSE, support F1, attention entropy, decoder confidence, trigger rate, MACs, wall-clock.

**Protocol:** 3 seeds, paired data, per-seed reporting, no cherry-picking.

### 6.3 Fairness and compute accounting

- **State bytes:** equal \(B\) across state types.
- **Parameters:** match total parameters within \(\pm 5\%\); use parameter-matched adapters where needed; report both matched and natural.
- **FLOPs:** report per-token average with trigger, and worst-case always-decode. Attention over slots is \(O(TL_s d_s)=O(TB)\); decoder is \(O(TB)\) for probes plus decoder cost. At equal \(B\), the comparison is meaningful; the decoder’s constant and \(T\) are the knobs.
- **Data/steps:** identical training data, steps, and tuning budget; use the 24,708-budget protocol from our pilot studies for the small-scale comparison.
- **Seeds:** 3; report mean and per-seed; several pilot cells were seed-sensitive, so per-seed is mandatory.

### 6.4 Controlled robustness checks

Only after the synthetic and MQAR go/no-go gates.

- **Headline scale:** 0.1M–1M parameters, 1–2 layers, \(d_{\text{model}}\in\{128,256\}\), \(d_m\in\{32,64\}\); 3 seeds. This matches the controlled regime and is the main evidence.
- **Optional 2M–5M MQAR robustness check:** 2 layers, \(d_{\text{model}}=256\), \(d_m=64\); 3 seeds; only if the headline gate passes.
- **Length extrapolation:** train 2k, evaluate 8k/32k/64k; state-only vs decoder vs state+window. This is a controlled stress test, not an LM claim.
- **Do not** lead with LRA; it is saturated. Use it only as a sanity check if at all.

### 6.5 Ablations

- sparsity \(s\);
- structured vs random supports;
- decoder type (linear / threshold / OMP / matrix-OMP / amortized);
- trigger (oracle / residual / variance / learned);
- delta rule on/off;
- decoder-aware loss on/off;
- probe count \(T\);
- block count \(L\) / block width \(d_b\);
- codebook fixed vs learned;
- layers 1 vs 2.

### 6.6 Efficiency

- parameter count, state bytes, MACs per token;
- average and worst-case decoder cost;
- wall-clock with and without a fused decoder;
- memory bandwidth;
- trigger rate vs accuracy Pareto.

### 6.7 Statistics and reproducibility

- 3 seeds minimum; 5 for headline cells if compute allows;
- report per-seed and confidence intervals;
- paired comparisons on identical data;
- release configs, seeds, and analysis scripts;
- no test-set tuning beyond a validation split.

---

## 7. Expected contributions and claims

### 7.1 Claims

1. **Capacity–compute frontier.** A fixed matrix state supports \(\Theta(\min(Td_m,d_m^2/s))\) recoverable associations with \(T\) probes and \(s\)-sparse atoms, up to the bit bound. One probe gives \(O(d_m)\); \(T=d_m\) gives \(d_m^2/s\).
2. **One-probe lower bound.** The \(O(d_m)\) saturation of linear attention is not a failure of the state but of the readout; it follows from superposition interference.
3. **Decoder-aware training.** Sparse keys/values can be trained to be decodable; an amortized decoder approaches the frontier at fixed inference cost.
4. **Atom-level vs slot-level separation.** Slot attention selects among \(L\) slots; atom decoding demixes within a superposition. At equal state bytes, atom decoding can exceed slot capacity in the sparse regime, and the boundary is predictable from \(C,d_m,s,T\).
5. **Optional focus/protected allocation.** A write-side capacity-allocation theorem, if the main experiments leave room.

### 7.2 Non-claims

- No state-tracking gains; the recurrence class is unchanged.
- No free \(d^2\) for dense atoms.
- No replacement for KV caches at long context; only a Pareto point.
- No claim that random sparse codes are efficiently decodable at the bit bound.
- No claim that attention is universally worse; attention is the right readout in the slot-selection regime.

### 7.3 Success criteria

**Minimum publishable unit:**

- synthetic phase diagram showing the one-probe transition and a multi-probe extension;
- T1/T3 proofs and T2/T4 for structured codes;
- MQAR within-slot experiment where the decoder beats attention at equal state and compute in at least one clean regime, or a clean negative result that bounds the regime.

**Strong paper:**

- controlled 2M–5M MQAR robustness check;
- decoder-aware training beats random-code OMP;
- equal-byte/equal-FLOP Pareto vs HOLA/SeKV-style and full KV;
- clear regime map and diagnostic.

**Stretch:**

- focus/protected capacity extension;
- hardware-friendly fused decoder;
- optional tiny real-data sanity check (TinyStories at ≤5M parameters).

---

## 8. Novelty and positioning

| Work | What it establishes | What this proposal adds |
|---|---|---|
| Related unpublished manuscript (Manoj 2026) | Qualitative readout class vs state-tracking class; regime diagnostic | **This independent study:** quantitative capacity; atom-level decoding; equal-compute comparison |
| Cabannes et al. 2024 | Dense associative memory capacity \(O(d)\) | Multi-probe frontier; decoder-aware sparse codes |
| Mazumdar & Bartlett | Sparse recovery associative memory | Sequence state, query decoding, \(T\)-probe frontier |
| Joseph & Barron | Sparse superposition codes for communication | Recurrent memory readout; learned codes |
| CS-VLM 2025 | Compressed sensing at attention output | Compressed sensing inside a recurrent state |
| HOLA 2026 | State + bounded exact KV cache; residual writes | State-only decoding; no growing cache; equal-byte comparison |
| SeKV 2026 | Adaptive-resolution KV zoom | Fixed-size state decoding; no per-token KV |
| DART 2026 | Dense long-context retrieval | Recurrent state decoding |
| PAM / HRR | Phase/HRR binding | Sparse decoding frontier; capacity theory |
| DeltaNet / GDN / Mamba-2 | Gated/delta state updates; \(O(d)\) capacity | Readout beyond one linear query |
| Product-key memory | Large addressing tables | Superposition decoding, not table lookup |

**The novelty is the combination:** capacity frontier + decoder-aware code design + atom-level readout + equal-state/equal-compute comparison to attention-over-state. “Apply OMP to a matrix” alone is not the contribution.

---

## 9. Risks, kill criteria, and pivots

| Risk | Likelihood | Mitigation | Kill signal |
|---|---|---|---|
| Random sparse codes are not efficiently decodable | High | Structured/block codes; amortized decoder; report gap | No decoder beats linear at any \(C>d_m\) |
| Attention wins at equal compute | Medium | Block-sparse decoder; trigger; restrict to within-slot regime | Decoder never wins in within-slot task |
| Gains are parameter/compute confounds | Medium | State/param/FLOP matching; ablations; oracle | Gain vanishes under matching |
| Training instability / decoder OOD | Medium | Two-stage training; stochastic unfolding; anneal | Decoder degrades the default path |
| Scale/cost | Low | Controlled 0.1M–1M headline; 2M–5M optional; no LM-scale claim | Mechanism not visible at controlled scale |
| Reviewers: “known compressed sensing” | Medium | Co-design, frontier, negative results, equal-compute empirics | Paper reads as an OMP application |
| Reviewers: “why not a tiny cache?” | Medium | State-only, fixed bytes, no side information; HOLA/SeKV baselines | Cache wins at equal bytes/FLOPs everywhere |
| State-tracking overclaim | Low | Cite Proposition 2; stay out of A5 | Any claim that decoding changes recurrence class |

**Pivots:**

1. **Theory/diagnostic paper:** if the decoder works only in structured/table regimes, write the capacity frontier and the impossibility results; this is still a contribution.
2. **Focus/protected capacity paper:** if the state-bottleneck regime dominates, switch to write-side allocation with a theorem and equal-memory Pareto.
3. **Hybrid paper:** block attention + within-block decoding; if the hierarchical version is the only one that wins, make that the headline.

---

## 10. Timeline and milestones

| Week | Work | Deliverable | Gate |
|---|---|---|---|
| 0 | Finalize proposal; repo; adapt existing MQAR harness | `proposal.md`; code skeleton | Scope locked |
| 1 | Synthetic phase diagram; T1/T3 proof drafts | Phase plots; proof sketches | One-probe transition visible |
| 2 | Synthetic multi-probe; decoder comparison | Money figure; T2/T4 draft | Multi-probe extends \(C\) |
| 3 | MQAR slot-selection replication; decoder integration | 16/16 baseline; decoder runs | No regression on baseline |
| 4 | MQAR within-slot superposition; 16/0 control | Slot-vs-atom figure | Decoder wins in some regime |
| 5 | 2M–5M robustness check; baselines | Robustness curves | Gain survives a modest scale check |
| 6 | Ablations; efficiency; trigger calibration | Ablation tables; compute Pareto | Trigger captures gain |
| 7 | Theory write-up; additional seeds | Full draft of theory + experiments | Claims supported |
| 8 | Paper draft; figures; reproducibility | Complete draft | Internal review |
| 9 | Polish; rebuttal prep; release code | Submission package | Submit |
| 10 | Buffer / workshop fallback | — | — |

**Compute estimate:** 60–160 GPU-hours on the available 4×11 GB Turing GPUs (1080 Ti / 2080 Ti).

- Synthetic: 5–20 GPU-hours.
- Small MQAR: 30–80 GPU-hours (3 seeds × ~10 conditions × 20–90 min on a 1080 Ti/2080 Ti).
- Optional 2M–5M robustness: 20–60 GPU-hours.
- No 100M LM run is planned.
- Baselines and seeds multiply; the estimate assumes disciplined go/no-go and independent workers.

---

## 11. Compute and resources

- **Hardware:** 4×NVIDIA 1080 Ti or 2080 Ti, 11 GB each. The synthetic and 0.1M–1M MQAR phases fit comfortably on one card; the optional 2M–5M check fits on one card with batch 32–64 and gradient accumulation. Use the four cards as independent workers for seeds/conditions; no DDP is needed. If the cards are mixed, train on the 2080 Ti and use the 1080 Ti for synthetic/analysis.
- **Software:** PyTorch 2.x with CUDA 11.8; standard `torch.linalg` in FP32; no custom Triton in the first phase. 2080 Ti can use FP16 AMP; 1080 Ti should use FP32 (no tensor cores). FlashAttention/BF16/TF32 are unavailable on these cards; slot attention is over a small number of slots, so the math backend is fine.
- **Data:** synthetic; MQAR; optional TinyStories sanity check only if time allows.
- **Storage:** small (<50 GB).
- **Personnel:** author + advisor; optional collaborator for theory.

---

## 12. Deliverables and repository plan

**Deliverables:**

- this proposal;
- code for states, codes, decoders, triggers, tasks, training, and analysis;
- synthetic phase diagram;
- MQAR slot-vs-atom benchmark;
- controlled robustness results;
- paper draft with theory and experiments;
- reproducibility package (configs, seeds, scripts).

**Repository layout:**

```
state-uncompress/
  proposal.md
  src/
    states.py          # matrix, block-sparse, slot states
    codes.py           # sparse key/value heads, structured codebooks
    decoders.py        # threshold, OMP, matrix-OMP, amortized decoder
    readout.py         # linear, attention-over-slots, decoder, trigger
    tasks/
      mqar.py          # slot-selection and within-slot superposition
      synthetic.py     # phase-diagram generator
    train.py
    evaluate.py
  experiments/
    synthetic_phase.py
    mqar_slot_vs_atom.py
    robustness.py
  analysis/
    plots.py
    statistics.py
  configs/
  tests/
    test_readout_causality.py
    test_state_size_matching.py
    test_decoder_recovery.py
```

**Engineering invariants:**

- readout sees only the token-encoder output, never the post-layer residual (regression-tested);
- state-size and parameter-matching assertions;
- causal masking for sequence tasks;
- deterministic seeds and config logging.

---

## 13. Open decisions for finalization

1. **Core state:** single matrix, block-sparse, or slot-matched?  
   *Recommendation:* block-sparse as the main architecture, with single matrix (\(L=1\)) as the clean theory case and slot state as the slot-attention baseline.
2. **Codebook:** fixed structured or learned?  
   *Recommendation:* fixed structured first; learned as the main ablation, then promote if it wins.
3. **Decoder:** OMP or amortized?  
   *Recommendation:* OMP/matrix-OMP first for interpretability; amortized decoder as the architectural contribution.
4. **Scale:** 0.1M–1M controlled headline, or add a 2M–5M robustness check?  
   *Recommendation:* keep 0.1M–1M as the headline; add 2M–5M only if the MQAR gate passes. No 100M LM.
5. **Focus extension:** include or defer?  
   *Recommendation:* defer; include as a section only if the decoder fails in the state-bottleneck regime or the allocation theorem is clean.
6. **Venue:** TMLR, with workshop as fallback?  
   *Recommendation:* TMLR as the primary target; the contribution is a controlled theory + mechanism study, not an LM-scale SOTA result.
7. **Timeline:** 10 weeks or 12?  
   *Recommendation:* 10 weeks with a go/no-go at Week 4; extend only if the signal is strong.
8. **Author/affiliation/acknowledgments:** confirm before submission.
9. **Compute:** confirm four 1080 Ti/2080 Ti cards; the 60–160 GPU-hour budget is sufficient.  
   *Recommendation:* run the headline on 4×11 GB cards as independent workers; no LM-scale run.
10. **A5/state-tracking control:** include one small control to show no state-tracking claim, or cite the related unpublished manuscript only?  
    *Recommendation:* add a one-paragraph control; cite the related unpublished manuscript only as related work, not as a premise.

---

## 14. References

Selected references; the paper will include a full bibliography.

1. S. Manoj. *The Readout Is Not the Recurrence: What Attention Over State Can and Cannot Buy.* Unpublished manuscript, 2026. Related conceptual treatment; this proposal is an independent study and does not rely on it.
2. F. Cabannes, E. Dohmatob, A. Bietti. *Scaling Laws for Associative Memories.* ICLR 2024. arXiv:2310.02984.
3. R. Mazumdar, P. Bartlett. *Associative Memory via a Sparse Recovery Model.*
4. A. Joseph, A. Barron. *Sparse Superposition Codes.*
5. *Towards a Mathematical Theory of Superposition.* arXiv:2608.27540, 2026.
6. *CS-VLM: Compressed Sensing for Vision-Language Models.* arXiv:2507.02957, 2025.
7. *HOLA: A Hippocampus for Linear Attention.* arXiv:2607.02303, 2026.
8. *SeKV: Resolution-Adaptive KV Cache.* arXiv:2606.31145, 2026.
9. *DART: Differentiable Associative Recollection for Dense Long-Context Retrieval.* arXiv:2608.02032, 2026.
10. *PAM: Phase-Associative Memory.* arXiv:2604.05030, 2026.
11. *SinkState: Low-Rank Recurrent State Compression.* arXiv:2611.14246, 2026.
12. A. Nazari, T. Rusch. *On State Reduction in Linear Attention.* arXiv:2602.04852, 2026.
13. *Integral DeltaNet.* arXiv:2611.32063, 2026.
14. *Titans: Learning to Memorize at Test Time.* arXiv:2501.00663, 2025.
15. *ATLAS: Optimized Test-Time Memory.* arXiv:2505.23735, 2025.
16. *R³Mem: Reversible Context Compression.* arXiv:2502.15957, 2025.
17. *Kathleen Remembers: Fixed-Key HRR Memory.* arXiv:2608.30376, 2026.
18. *DMC: Dynamic Memory Compression.* arXiv:2403.09636, ICML 2024.
19. *LASP: Linear Attention Sequence Parallelism.* arXiv:2404.02882.
20. *ELSA: Exact Linear-Scan Attention.* arXiv:2604.23798.
21. *Zoology: Measuring and Improving Recall in Efficient Language Models.* arXiv:2312.04927.
22. *Repeat After Me: Transformers Are Better Than State Space Models at Copying.* arXiv:2402.01032, ICML 2024.
23. W. Merrill et al. *The Illusion of State in State-Space Models.* 2024.
24. D. Barrington. *Bounded-Width Polynomial-Size Branching Programs Recognize Exactly Those Languages in NC¹.* 1989.
25. *Gated Delta Networks: Improving Mamba2 with the Delta Rule.* arXiv:2412.06464, ICLR 2025.
26. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length.* NeurIPS 2024.
27. *Mamba-2: Transformers are SSMs.* arXiv:2405.21060, 2024.
28. *StreamingLLM: Efficient Streaming Language Models with Attention Sinks.* arXiv:2309.17453, 2023.
29. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference.* arXiv:2306.14048, 2023.
30. *SnapKV: LLM Knows What You Are Looking For Before Generation.* arXiv:2404.14469, 2024.
31. *Landmark Attention: Random-Access Infinite Context Length for Transformers.* arXiv:2305.16300, 2023.
32. *Memorizing Transformers.* arXiv:2203.08913, 2022.
33. *Vision Transformers Need Registers.* arXiv:2309.16588, 2023.
34. *Test-Time Regression: A Unifying Framework for Linear Attention and TTT.* arXiv:2501.12352, 2026.
35. E. Candès, T. Tao. *Near-Optimal Signal Recovery from Random Projections.* 2006.
36. D. Donoho. *Compressed Sensing.* 2006.
37. J. Tropp, A. Gilbert. *Signal Recovery from Random Measurements via Orthogonal Matching Pursuit.* 2007.

---

## Appendix A: Notation

| Symbol | Meaning |
|---|---|
| \(d_m\) | memory dimension; matrix state is \(d_m\times d_m\) |
| \(d_{\text{model}}\) | hidden width of the sequence model |
| \(d_s\) | slot width in the slot baseline |
| \(L_s\) | number of slots in the slot baseline |
| \(L\) | number of blocks in the block-sparse state |
| \(d_b\) | block width; block state is \(L\) blocks of \(d_b\times d_b\) |
| \(B\) | state budget in scalar entries |
| \(C\) | number of stored atoms |
| \(s\) | key/value sparsity |
| \(T\) | number of probes |
| \(b\) | bits per state entry |
| \(q\) | query |
| \(Q\) | probe matrix, \(d_m\times T\) |
| \(S\) | matrix state |
| \(k_i,v_i\) | key/value atom |
| \(z\) | interference vector |
| \(\mu\) | coherence, \(\max_{i\ne j}|k_i^\top k_j|\) |

---

## Appendix B: Proof sketches

### B.1 T1 — one-probe lower bound

Let \(q=k_1\), \(y=v_1+\sum_{i\ge2}\alpha_i v_i\), \(\alpha_i=k_i^\top k_1\). For random unit keys, \(\alpha_i\) are approximately independent with variance \(1/d_m\). For isotropic values independent of keys, the interference covariance is

\[
\operatorname{Cov}(z)=\sum_{i\ge2}\alpha_i^2\,\mathbb{E}[v_i v_i^\top]\approx \frac{C-1}{d_m}I.
\]

The best estimator of \(v_1\) from \(y\) is \(y\) itself (the prior mean is zero and the interference is isotropic), with error variance \((C-1)/d_m\). A minimax lower bound follows by taking \(v_1\) from a hypercube of side \(\epsilon\) and applying Assouad/Fano: to distinguish \(2^{d_m}\) alternatives, the per-coordinate error must be \(\Omega(\sqrt{C/d_m})\). Query sparsity does not help because the interference vector is dense; thresholding the target support leaves dense noise on the support. This is the target formalization; the appendix will make the constants and the sparse-value case explicit.

### B.2 T2 — multi-probe upper bound (structured codes)

For disjoint \(s\times s\) block supports, each atom occupies a known block. A query selects the block; within the block, the problem is a small \(s\times s\) sparse recovery with \(T\) probes. The block decoder estimates the atom and deflates it. The error per block is \(O(\sqrt{C_b/(sT)})\), and the total error is \(O(\sqrt{C/(d_mT)})\) after summing blocks and using the bit bound. For random supports, the same estimator is not guaranteed; we will measure the gap and use the amortized decoder to close it. This is the main theoretical work item.

### B.3 T3 — bit-capacity bound

Each \(s\)-sparse key/value pair has at most \(2s\) nonzero entries. Encoding the supports costs \(\log\binom{d_m}{s}\) bits per vector; encoding the values costs \(2sb\) bits. The state has \(b d_m^2\) bits. Divide. This is a counting bound; it does not assume a particular decoder.

### B.4 T4 — structured achievability

Partition the \(d_m\) coordinates into \(d_m/s\) blocks of size \(s\). Each atom's key and value live in one block. The state is block-diagonal in the key/value block partition. A query selects the block by its key support; the block is an \(s\times s\) table; read the value. This recovers \(d_m^2/s^2\) atoms exactly. It is a table lookup, not a sparse-recovery miracle, and that is the point: the \(d^2\) regime is addressing.

### B.5 T5 — slot–atom separation

A slot readout returns a convex combination of \(L\) slot values. If each slot contains at most one atom, it can recover at most \(L\) atoms. If a slot contains multiple atoms, the slot value is a sum; attention cannot separate the summands without additional structure. A matrix state of the same size retains the outer-product structure; with \(T\) probes and sparse atoms, the decoder can recover more than \(L\) atoms in the structured regime. The structured version follows from T4; the random version is empirical.

### B.6 T6 — dense-atom negative result

For \(s=d_m\), the bit bound is \(O(d_m)\). T1 already gives an \(O(d_m)\) one-probe capacity; T2 cannot exceed the bit bound. Extra probes improve the error at fixed \(C\) but cannot increase the number of storable atoms. This rules out “free \(d^2\)” claims for dense history.

---

## Appendix C: Experiment configuration defaults

### C.1 Synthetic phase diagram

- \(d_m\in\{16,32,64\}\);
- \(C\in\{0.5d_m,d_m,2d_m,4d_m,8d_m\}\);
- \(s\in\{1,2,4,8,d_m\}\);
- \(T\in\{1,2,4,8,d_m\}\);
- 50 trials per cell;
- keys: random signed \(s\)-sparse, unit norm;
- values: random signed \(s\)-sparse, unit norm;
- decoders: linear, soft threshold, OMP, matrix-OMP, amortized;
- metrics: relative error, support F1, exact recall.

### C.2 MQAR

- \(d_{\text{model}}=128\) for the headline; 256 only for the optional robustness check;
- 1–2 layers for the headline; 2 layers for robustness;
- \(B=1024\) and \(4096\);
- slot baseline: \(L_s=B/d_s\), \(d_s=32\) or \(64\);
- matrix: \(d_m=32\) or \(64\);
- block: \(L\in\{1,4,16\}\), \(d_b=\sqrt{B/L}\);
- pairs \(C\in\{16,32,64,128\}\);
- distractors \(D\in\{0,16,64\}\);
- queries 8/16/32;
- 20k steps, batch 64; AdamW, LR \(10^{-3}\), cosine, grad clip 1.0;
- 3 seeds.

### C.3 Optional robustness check

- 2M–5M params; \(d_{\text{model}}=256\); \(d_m=64\);
- 2 layers; 30k–50k steps; batch 64–128;
- 3 seeds; same data and tuning budget as baselines;
- no 100M LM run.

---

*This is the single working proposal for the project. Finalize the open decisions in Section 13 before starting the implementation sprint.*
