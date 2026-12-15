# Sparse Superposition Decoding for Recurrent Memory: A Controlled Empirical and Theoretical Study

**Author:** Surya Manoj, International Institute of Information Technology, Hyderabad

**Working draft — comments welcome — December 2026**

---

## Abstract

Recurrent memory states compress a sequence into a fixed-size object, typically a matrix $S \in \mathbb{R}^{d \times d}$, and standard linear attention reads a value with a single query $y = S q$. This readout is only a $d$-dimensional projection of a $d^2$-entry state, so superposition interference limits how many associations a single query can recover. We study a concrete question: *how much readout capacity does a fixed state support, and when does atom-level decoding improve over slot-level selection?* We formalize $S = \sum_i v_i k_i^\top$ as a sparse superposition code and separate three issues: a one-probe capacity wall, a bit-capacity ceiling, and structured codes that avoid the wall.

In a random sparse model, a one-probe lower bound shows that the target value is buried once the number of atoms $C$ is of order $d$, independently of atom sparsity, and a counting bound gives $C \lesssim b d^2 / (2s(\log(d/s)+b))$ for $s$-sparse pairs stored in $b d^2$ bits. We do not prove that generic random sparse codes reach this bit bound. In controlled sweeps up to $d=64$, matrix-OMP, column-sparse IHT, and a learned amortized decoder improve on the linear readout at low load but fail to move the practical wall beyond $C \sim d$. Structured codes behave differently: Cartesian block addressing is exact through the predicted $d^2/s^2$ capacity, and a block-diagonal memory with distinct per-key patterns and a block pseudo-inverse (“demix”) is exact through its structured capacity.

In a learned multi-query associative recall (MQAR) harness at equal 1,024 state entries, distinct-pattern block memory with demix reaches 1.000 accuracy through 256 pairs, while the slot-level linear readout on the same random patterns collapses after 64 pairs. A fixed key-bound attention-over-slots baseline reaches exact recall only up to its slot count and degrades when slots overflow. A collision-triggered readout matches always-demix accuracy while triggering on no queries through 64 pairs and on 85.5% of queries at 128 pairs. Dense matrix variants (additive, delta, gated, and sparse-head) all degrade near $C \sim d$; among them, the simple additive state is best at our training budget. We also identify an important boundary: the advantage of demix over the tested linear readout is specific to nonorthogonal random within-block patterns; orthogonalizing patterns within a block would make the linear readout exact. The paper is a controlled mechanism study, not a language-model-scale claim.

---

## 1. Introduction

A fixed-size recurrent state is an appealing alternative to a growing key-value cache: it uses $O(1)$ persistent storage and supports $O(1)$ reads. The state is usually a matrix $S \in \mathbb{R}^{d \times d}$ updated with an outer product, $S_t = S_{t-1} + v_t k_t^\top$, and read with a linear query, $y_t = S_t q_t$ (Katharopoulos et al., 2020; Schlag et al., 2021; Dao and Gu, 2024; Yang et al., 2024a, 2024b). The update is simple and parallelizable, but a matrix of $d^2$ entries is still finite. The central question is what its capacity is, and how the readout class determines what can be extracted from it.

There are two common intuitions. The pessimistic one says that $S q$ is a $d$-dimensional projection of a $d^2$-dimensional state, so one query can expose only $O(d)$ associations; the state is a lossy hash and overlapping keys collide permanently. The optimistic one says that the state contains $d^2$ numbers, so with enough compute a clever readout should recover up to $d^2$ facts, perhaps by treating the state as a compressed-sensing measurement or a superposition code. Both intuitions are incomplete. They differ not only in the state but in the readout: one asks what one linear query sees; the other asks what some decoder could recover from more measurements of the same state.

This paper studies that distinction directly. We write the state as a sparse superposition,
$$
S = \sum_{i=1}^{C} v_i k_i^\top \in \mathbb{R}^{d \times d},
$$
where $k_i$ and $v_i$ are $s$-sparse unit vectors. A standard linear readout returns
$$
y = S q = \sum_{i=1}^{C} (k_i^\top q)\, v_i.
$$
If $q = k_1$, the first term is the target $v_1$ and the remaining $C-1$ terms are interference. A matrix of probes $Q \in \mathbb{R}^{d \times T}$ gives
$$
Y = S Q = \sum_{i=1}^{C} v_i (k_i^\top Q) \in \mathbb{R}^{d \times T}.
$$
The question is whether $T>1$ measurements plus a nonlinear sparse decoder can systematically beat the one-probe wall, and for which *codes* (distributions of keys and values) this is possible.

We separate four regimes:

1. **Random sparse codes.** Keys and values are independently sampled sparse vectors. A one-probe linear readout has a wall at $C \sim d$. We test whether multi-probe sparse recovery (OMP, IHT, and a learned amortized decoder) can move that wall. In our controlled sweep it does not: the practical wall remains near $C \sim d$, far below the bit-capacity bound.
2. **Structured block-addressed codes.** Coordinates are partitioned into disjoint blocks, and keys and values live in designated block pairs. A block-address readout is exact through $d^2/s^2$ atoms. This is a genuine capacity regime, but it is an addressing regime with known structure, not evidence that generic sparse decoding is free.
3. **Block-diagonal recurrent memory with distinct per-key patterns.** A learned MQAR model uses $L$ blocks of width $s$, with a fixed per-key pattern in each block. A linear readout on random patterns suffers cross-talk once keys share a block. A pseudo-inverse (“demix”) decoder recovers all $s$ values in a block and is exact through $L s$ pairs. A collision-triggered version of the decoder matches always-demix accuracy while decoding only when a block overflows.
4. **Slot-level baselines and dense matrix updates.** Fixed key-bound attention over slots is exact up to the number of slots, then degrades. Dense matrix memories with additive, delta-rule, gated, and sparse-head updates all lose recall as $C$ approaches $d$; the simple additive update is the strongest at our training budget.

The contributions are:

- **A one-probe lower bound** for the random sparse model showing that interference scales as $(C-1)/d$ and that constant error requires $C = O(d)$, independent of $s$.
- **A bit-capacity counting bound** $C \lesssim b d^2 / (2s(\log(d/s)+b))$ for $s$-sparse pairs in a $b d^2$-bit state, with the dense special case $C = O(d)$.
- **Structured achievability results** for Cartesian block addressing ($d^2/s^2$) and block-diagonal pseudoinverse demixing ($L s$), with proof sketches.
- **A controlled synthetic phase study** comparing linear, soft-thresholding, top-$k$, OMP, IHT, block-address, and oracle decoders. The random-code wall near $C \sim d$ is robust to 64 probes and to IHT; Cartesian block addressing is exact through $d^2/s^2$.
- **A learned MQAR study** at equal 1,024 state entries. Distinct-pattern block memory with demix is exact through 256 pairs; the slot-level linear readout collapses after 64; fixed key-bound attention over slots is exact only through its slot count; the triggered readout matches demix with low trigger rates at low load.
- **Negative results we consider part of the contribution:** generic random sparse decoding did not reach the bit bound; a learned amortized decoder did not beat IHT; delta, gated, and sparse-head matrix variants did not beat additive recall at our budget.

We also state the boundary of the positive result clearly. In the block-distinct MQAR model, the key patterns within a block are random and not orthogonal. The pseudoinverse decoder inverts that block code; if the patterns were chosen orthogonal, the ordinary linear readout $S_b p_j$ would already be exact. The advantage of demix in our experiments should therefore be read as a statement about *decodability of randomly patterned block states*, not as a universal impossibility result for linear readouts. The broader empirical lesson is that code structure and readout class jointly determine capacity, and that claims of “free $d^2$” require specifying the code.

The rest of the paper is organized as follows. Section 2 reviews related work. Section 3 sets up the model and states the theoretical observations. Section 4 reports the synthetic phase study. Section 5 reports the learned MQAR suite. Section 6 analyzes the triggered readout. Section 7 discusses limitations and implications, and Section 8 concludes. Appendix A records configurations; Appendix B gives proof sketches; Appendix C contains additional tables.

---

## 2. Related Work

**Associative memory and linear attention.** Fixed-state associative memories go back to Hopfield networks and their capacity analyses (Hopfield, 1982; Amit et al., 1985). Linear attention (Katharopoulos et al., 2020) and fast-weight programmers (Schlag et al., 2021) make the state an explicit matrix updated by outer products. Delta-rule variants (Yang et al., 2024a) and gated delta networks (Yang et al., 2024b) add error-correcting or gating updates; Mamba-2 connects structured state-space models to attention-like recurrences (Dao and Gu, 2024). Titans and ATLAS use surprise- or optimization-based test-time memory (Behrouz et al., 2025a, 2025b). Our study does not propose a new state update; it asks what different readout classes can extract from a given matrix state.

**Capacity and superposition.** Cabannes et al. (2024) analyze associative-memory capacity and scaling laws and show a dense-code capacity of order $d$. Sparse-recovery associative memories (Mazumdar and Bartlett, 2017) and sparse superposition codes (Joseph and Barron, 2014) show that sparsity can change the recovery regime when the code or decoder is designed appropriately. Recent work studies support recovery in low-coherence dictionaries (2026). Our one-probe and bit-capacity observations are close in spirit to this literature; our contribution is to connect them to a concrete recurrent-memory readout and to document where natural sparse decoders fail at controlled scale.

**Sparse recovery and iterative decoders.** Classical results establish exact recovery under incoherence or restricted-isometry conditions (Candès et al., 2006; Donoho, 2006). OMP, CoSaMP, and iterative hard thresholding are standard polynomial-time heuristics (Needell and Tropp, 2009; Blumensath and Davies, 2009). We use matrix-OMP and column-sparse IHT as strong generic decoders and also train an amortized neural decoder on the same synthetic distribution. The amortized decoder is a negative control: training does not close the random-code gap.

**KV caches, state compression, and adaptive memory.** A large adjacent literature reduces inference memory by compressing or defending KV caches. StreamingLLM keeps attention sinks (Xiao et al., 2024); landmark attention provides random-access anchors (Mohtashami and Jaggi, 2023); memorizing and compressive transformers keep older context at coarser resolution (Wu et al., 2022; Rae et al., 2020); DMC learns online KV merging (Nawrot et al., 2024); HOLA pairs a linear-attention state with a bounded exact cache (Cui, 2026); SeKV performs resolution-adaptive KV zooming (2026). These methods change the *write-side* memory or keep side information. Our question is read-side: how much can be recovered from a fixed state with a more expressive readout? We do not claim to replace a KV cache or to beat these systems on language modeling.

**Product-key and slot-based memories.** Product-key memories (Lample et al., 2019) exploit factored addressing, and slot attention (Locatello et al., 2020) uses soft attention over a small set of slots. Our slot-attention baseline is a key-bound version of that idea applied to a recurrent state: each slot stores a key and a value, and a query attends softly over slots. It is a useful baseline for slot-level selection, but it is not a full transformer.

**Expressivity and state tracking.** Circuit-complexity arguments show that fixed-depth readouts do not change the state-tracking class of a recurrence (Merrill et al., 2024; Barrington, 1989), and fixed-state models have limits on copying and long-range recall (Jelassi et al., 2024; Arora et al., 2024). We focus on associative recall in the regime where the state *does* contain the needed information, so the readout, not the recurrence class, is the binding constraint. We make no state-tracking claims.

**Benchmarks.** MQAR (Arora et al., 2024), RULER (Hsieh et al., 2024), and BABILong (Kuratov et al., 2024) are common long-context diagnostics. Our experiments use a controlled synthetic MQAR harness and do not make frontier-LM claims.

---

## 3. Problem Setup and Theory

### 3.1 State, atoms, and readout

Let $d$ be the state dimension. The state is
$$
S = \sum_{i=1}^{C} v_i k_i^\top \in \mathbb{R}^{d \times d},
$$
where each $k_i, v_i \in \mathbb{R}^d$ is unit norm and at most $s$-sparse. An atom is a pair $(k_i, v_i)$. A query $q$ returns
$$
y = S q = \sum_i (k_i^\top q) v_i.
$$
In the recovery task, the decoder receives $y$ (and possibly a probe matrix $Y = S Q$, with $q$ as the first column of $Q$) and must estimate the value $v_1$ associated with the target key $k_1$. The decoder may know the candidate key set in oracle-key experiments; the target key is used as the query.

We consider two sparse-code families in the synthetic study:

- **Random codes:** supports are sampled uniformly; keys and values have random signs, scaled by $1/\sqrt{s}$.
- **Cartesian block codes:** coordinates are partitioned into $n=d/s$ blocks of size $s$. Atom $i$ uses key block $i \bmod n$ and value block $\lfloor i/n\rfloor \bmod n$, with full $s$-support and random signs. Block pairs repeat modulo $n^2$.

The learned MQAR study adds a third structure, a **block-diagonal recurrent state**, described in Section 5.

### 3.2 One-probe interference

The first observation is the interference of a single linear query.

**Proposition 1 (one-probe interference in the random sparse model).** *Let $k_1,\dots,k_C$ be independent uniform $s$-sparse random sign vectors with entries $\pm 1/\sqrt{s}$, and let $v_i \sim \mathcal{N}(0, I/d)$ independently. Set $q=k_1$ and $y=S q$. Conditioned on the keys, the noise $z = y - v_1 = \sum_{i\ge 2}(k_i^\top k_1)v_i$ has zero mean and covariance approximately $((C-1)/d)\,(I/d)$; equivalently, $\mathbb{E}\|z\|^2 = (C-1)/d$. Under the Gaussian model, the Bayes-optimal estimator of $v_1$ from $y$ has relative squared error $(C-1)/(d+C-1)$. In particular, constant relative error requires $C=\Omega(d)$, and reliable recovery at constant error requires $C=O(d)$.*

The calculation uses $\mathbb{E}[(k_i^\top k_1)^2]=1/d$ for independent random sign vectors; the cross terms vanish in expectation. The proof sketch is in Appendix B.1. The result is a statement about the random sparse model, not a lower bound for every trained state or every code. It explains why one-probe associative recall naturally saturates around $C \sim d$.

**Remark (multi-probe heuristic, not proved).** With $T$ orthonormal probes, $Y=S Q$ has $Td$ entries and each atom contributes a rank-one term $v_i (Q^\top k_i)^\top$. If the probe signatures were independent isotropic vectors, a signal-to-interference calculation would suggest error $O(\sqrt{C/(dT)})$ and reliable dense recovery for $C=O(Td)$. Sparse codes complicate this picture because the signatures and supports are unknown, and the decoder must search over them. We treat the $O(Td)$ prediction as a heuristic target; Section 4 shows that generic decoders for random sparse codes do not realize it in our controlled regime.

### 3.3 A bit-capacity ceiling

The state has $b d^2$ bits if stored with $b$ bits per entry. A counting bound limits how many independent $s$-sparse pairs it can unambiguously encode.

**Proposition 2 (bit-capacity counting bound).** *Suppose a state of $b d^2$ bits supports unambiguous recovery of $C$ independent ordered $s$-sparse key-value pairs for all queries. Then, up to lower-order terms,*
$$
C \;\le\; \frac{b d^2}{2s\left(\log_2(d/s)+b\right)}.
$$
*For $s=d$, the bound is $C=O(d)$; for $s=O(1)$, it is $C=O(d^2/\log d)$.*

The argument counts the number of possible supports and sign/value patterns for each pair; its proof sketch is in Appendix B.2. The bound is a ceiling, not an achievability statement. For $d=64,s=4,b=32$ it gives roughly 455 pairs; for $d=32,s=4$ it gives roughly 117. Our random-code experiments remain far below these ceilings and still hit a practical wall near $C\sim d$.

### 3.4 Structured block codes

Two structured constructions are central to our experiments.

**Proposition 3 (Cartesian block addressing).** *Partition $d$ coordinates into $n=d/s$ blocks of size $s$. Suppose keys lie in key blocks and values lie in value blocks, and at most one atom occupies each ordered pair (value block, key block). Then for target query $q=k_t$ supported in key block $b_k(t)$, the rows of $Y=S q$ restricted to the target value block $b_v(t)$ equal $v_t$ exactly. The construction therefore stores up to $n^2=d^2/s^2$ atoms with exact one-probe recovery by block lookup.*

Proof sketch (Appendix B.3): if another atom has a different key block, its dot product with $q$ is zero; if it has the same key block but a different value block, its contribution appears in disjoint value rows. The synthetic `block_address` readout in Section 4 is exactly this lookup decoder, with the target value support supplied.

**Proposition 4 (block-diagonal pseudoinverse demix).** *Let a state consist of $L$ disjoint $s \times s$ blocks. In block $b$, suppose fixed key patterns $P_b \in \mathbb{R}^{s \times s}$ are used as columns $p_j$, and all keys written into block $b$ are among those columns. Then the block state is $S_b = V_b P_b^\top$, where column $j$ of $V_b$ is the value written with key $p_j$. If $P_b$ is invertible (or, with fewer than $s$ keys, if $\operatorname{rank}(P_b)=k$), the values are recovered by*
$$
V_b = S_b (P_b^\top)^+,
$$
*where $(P_b^\top)^+$ is the Moore–Penrose pseudoinverse. The construction stores up to $L s$ pairs with exact demixing.*

The proof is immediate from the definition. If $P_b$ is orthogonal, the ordinary linear readout $S_b p_j$ is also exact; our random patterns are deliberately nonorthogonal, and demix measures the cost of inverting that random block code. This caveat matters for interpreting the MQAR results and is revisited in Section 7.

### 3.5 What is not claimed

We do not claim that random sparse superposition codes are efficiently decodable at the bit-capacity bound. We do not claim that a fixed-depth attention readout enlarges the state-tracking class of a recurrence. We do not claim that a block-addressed memory is a replacement for a KV cache on language modeling. The positive structured-capacity results are statements about known code families and specific decoders; the negative random-code results are boundary conditions on the broader “free $d^2$” intuition.

---

## 4. Synthetic Phase Study

### 4.1 Protocol

We sample $C$ atoms in dimension $d$, with sparsity $s$, build $S = V K^\top$, and choose $T$ orthonormal probes $Q$ of which the target key $k_0$ is the first column. The decoder receives $Y=S Q$ and estimates $v_0$. We measure relative error $\|\hat v_0-v_0\|/\|v_0\|$, cosine similarity, exact-recovery rate (cosine $>0.9$), and support F1. We compare:

- linear readout $Y[:,0]$;
- soft thresholding and top-$s$ thresholding;
- matrix-OMP with the known candidate key set;
- column-sparse iterative hard thresholding (matrix-IHT);
- block-address readout in the Cartesian block family;
- oracle-support and oracle-value baselines.

Matrix-OMP is given the true candidate key set, which makes it an oracle-key upper bound relative to a blinder decoder. The block-address readout is a structured lookup with the target value support supplied, as in Proposition 3. A full cluster sweep covered $d\in\{16,32,64\}$, $C/d\in\{0.5,1,2,4,8\}$, $s\in\{1,2,4,8,16,32,64\}$, $T\in\{1,2,4,8,16,32,64\}$, both random and block modes, 20 trials per cell, and 9 decoders: 187,000 raw rows and 9,350 summary rows in 29 minutes. Figures are available at `results/cluster_full/figures/`.

### 4.2 Random codes: a robust practical wall

Figure files `phase_error_d64_s*_random.png`, `phase_recall_heatmap_d64_s4_random.png`, and `probe_gain_d64_s4_random.png` summarize random-code accuracy. At $d=64$, exact-recovery rates for matrix-IHT are:

| $s$ | $T$ | $C/d=1$ | $C/d=2$ | $C/d=4$ | $C/d=8$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.80 | 0.40 | 0.15 | 0.15 |
| 1 | 64 | 0.80 | 0.40 | 0.15 | 0.15 |
| 2 | 1 | 0.80 | 0.55 | 0.30 | 0.00 |
| 2 | 64 | 0.95 | 0.75 | 0.35 | 0.00 |
| 4 | 1 | 0.70 | 0.15 | 0.00 | 0.00 |
| 4 | 64 | 1.00 | 0.55 | 0.00 | 0.00 |
| 8 | 64 | 1.00 | 0.00 | 0.00 | 0.00 |
| 16 | 64 | 0.70 | 0.00 | 0.00 | 0.00 |

At $s=4$ and $T=64$, IHT is exact at $C/d=1$ but only 0.55 at $C/d=2$ and 0.00 at $C/d=4$. More probes help at low load, but the wall does not move to $C\sim Td$. For $s\ge8$, random codes are effectively dead beyond $C/d=1$ even with $T=64$. OMP is weaker than IHT in the hard cells; for example at $d=64,s=4,T=64$, OMP is 1.00 at $C/d=1$ and 0.00 at $C/d=2$, while IHT is 1.00 and 0.55.

The one-probe linear readout is worse still: its error grows with $C/d$, and at $C/d=1$ it is typically near 1.0. Matrix-IHT improves on the linear readout at low load, but not enough to break the wall. This is the negative empirical answer to the optimistic multi-probe hypothesis for generic random sparse codes.

### 4.3 Learned amortized decoder

To test whether a decoder trained on the same distribution can learn the interference structure better than grepdy heuristics, we trained a small MLP decoder on $Y$ and $q$ with value and support heads, using MSE plus 0.1 BCE support loss. The dataset sampled $C\in[8,128]$, $d=32$, $s=4$, $T=16$; evaluation was at fixed cells. We ran three seeds on the cluster. Results (mean over seeds) are:

| $C/d$ | linear error | IHT error | amortized error | IHT exact | amortized exact |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.669 | 0.080 | 0.387 | 0.935 | 0.664 |
| 1.0 | 0.963 | 0.445 | 0.582 | 0.436 | 0.201 |
| 2.0 | 1.390 | 0.774 | 0.763 | 0.048 | 0.017 |
| 4.0 | 1.978 | 0.932 | 0.884 | 0.012 | 0.000 |

The learned decoder beats the plain linear readout, but it does not meaningfully beat IHT. At $C/d=2$ its relative error is marginally lower, but IHT has the better exact-recovery rate. This is a clean negative result for the claim that a generic learned amortized decoder closes the random-code gap at this scale.

### 4.4 Structured block addressing

The structured block family behaves very differently. At $d=64$, exact-recovery rates for the block-address readout are:

| $s$ | $d^2/s^2$ | $C/d=1$ | $C/d=2$ | $C/d=4$ | $C/d=8$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 1024 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | 256 | 1.00 | 1.00 | 1.00 | 0.75 |
| 8 | 64 | 1.00 | 0.75 | 0.45 | 0.15 |
| 16 | 16 | 0.80 | 0.40 | 0.05 | 0.00 |
| 32 | 4 | 0.10 | 0.00 | 0.00 | 0.00 |

The transition tracks $C=d^2/s^2$, not the random-code wall at $C\sim d$. For $s=4$, exact recovery holds through $C/d=4$ ($C=256$); for $s=8$, through $C/d=1$ ($C=64$); for $s=16$, through $C/d=0.25$ ($C=16$). At $C/d=8$ with $s=4$, block pairs are overfilled and exact recovery drops to 0.75 (the residual is due to chance/looser geometry; the deterministic guarantee is only up to $n^2$).

This is the positive side of the capacity story, but it is a structured addressing result: the decoder uses block supports/addresses, and the code family has a product structure. It does not show that arbitrary sparse keys at density $C\sim d^2/s$ can be decoded in polynomial time. The sharp contrast between Section 4.2 and Section 4.4 is the main empirical message of the synthetic study.

---

## 5. Learned MQAR Study

### 5.1 Task and models

We train small recurrent models on multi-query associative recall. A sequence has the form
$$
k_1, v_1, k_2, v_2, \ldots, k_P, v_P, \text{SEP}, q_1, \ldots, q_Q,
$$
where keys and values are tokens from separate vocabularies (256 keys and 256 values), each query $q_j$ is a key from the prefix, and the target at query position is its paired value. The model reads the sequence causally, updates a state, and outputs a value logit vector at each query. Unqueried prefix pairs act as distractors. Evaluation sweeps $P$ from 8 to 256, with up to 16 queries per sequence; training samples $P$ uniformly from 4 to 32. At $P=256$ with 16 queries, there are 240 distractor pairs.

All models use $d_{\text{model}}=64$, value vocabulary size 256, and state size 1,024 entries (except where noted for parameter counting). Training uses 3 seeds, AdamW, cosine learning-rate decay, batch size 64, and 256 evaluation sequences per cell. Matrix and slot runs use 1,500 steps and learning rate $3\times10^{-3}$; block runs use 3,000 steps and learning rate $1\times10^{-3}$. The trained models have 26k–49k parameters (Appendix C.4), which is a controlled mechanism scale, not an LM-scale claim.

**Matrix memory.** `MatrixMQAR` keeps a dense $32 \times 32$ state $S$. Token embeddings are projected into key, value, and query vectors; a key token stores a pending key, the following value token writes an outer product, and the readout at any token is
$$
\text{logits} = W_{\text{out}} (S q).
$$
We compare four updates:
- *additive*: $S \leftarrow S + v k^\top$;
- *delta*: $S \leftarrow S + (v - S k) k^\top$, with normalized keys;
- *gated*: $S \leftarrow g \odot S + v k^\top$ on value tokens, with a learned vector gate $g$;
- *sparse*: top-$k$ magnitude pruning ($k=4$ for keys and values) followed by normalization, with additive writes.

We also run an attention-over-slots baseline. An initial version attended over value slots without key binding and was near chance (0.120 at 8 pairs); the reported results use a fixed key-bound implementation: each slot stores a key pattern and a value vector, queries use fixed per-key patterns, and the readout is a softmax over slot dot products. We evaluate $L=32,64,128$ slots at widths 32, 16, and 8, respectively, all with 1,024 state entries.

**Block memory.** `BlockMQAR` keeps $L$ disjoint blocks of size $s$. A key token selects a block (via its key id); the value token is projected to an $s$-dimensional vector. In the plain block model, all keys in a block share one random unit pattern $p_b$, and the readout is $S_b p_b$, where $S_b$ is the block state. In the distinct-pattern model, every key has its own random unit pattern. Its block state is $S_b = \sum_j v_j p_j^\top = V_b P_b^\top$, where columns of $P_b$ are the block's key patterns. The linear readout uses $S_b p_i$; the demix readout uses the precomputed pseudoinverse,
$$
V_b = S_b (P_b^\top)^+,
$$
and selects the column for the target key's within-block offset. We also log a triggered readout (Section 6).

The main block config uses $L=64$ blocks of width $s=4$ with 4 keys per block, giving capacity 256 pairs. Ablations vary geometry: $L=16,s=8$ with 8 keys per block (capacity 128), and $L=64,s=4$ with 2 keys per block (capacity 128).

### 5.2 Results

Table 1 shows mean accuracy over three seeds at selected pair counts for the dense matrix and slot-attention models. Table 2 shows the block models. Full numbers for all pair counts are in Appendix C.1.

**Table 1. Dense matrix and slot-attention MQAR accuracy (mean over 3 seeds).**

| Model | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|
| matrix additive | 0.985 | 0.837 | 0.478 | 0.305 | 0.206 |
| matrix delta | 0.862 | 0.517 | 0.254 | 0.175 | 0.127 |
| matrix gated | 0.985 | 0.832 | 0.474 | 0.296 | 0.204 |
| matrix sparse (k=4) | 0.934 | 0.676 | 0.333 | 0.206 | 0.145 |
| slot attention L32 | 1.000 | 0.322 | 0.072 | 0.036 | 0.023 |
| slot attention L64 | 0.999 | 0.998 | 0.056 | 0.024 | 0.014 |
| slot attention L128 | 0.576 | 0.314 | 0.124 | 0.008 | 0.007 |

**Table 2. Block-memory MQAR accuracy (mean over 3 seeds).**

| Config / readout | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|
| block plain (linear) | 1.000 | 1.000 | 0.169 | 0.037 | 0.020 |
| block distinct — linear | 1.000 | 1.000 | 0.407 | 0.204 | 0.109 |
| block distinct — demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct — trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct bs8 — linear | 0.877 | 0.651 | 0.342 | — | — |
| block distinct bs8 — demix | 1.000 | 1.000 | 1.000 | — | — |
| block distinct bs8 — trigger | 1.000 | 1.000 | 1.000 | — | — |
| block distinct kpb2 — linear | 1.000 | 1.000 | 0.436 | — | — |
| block distinct kpb2 — demix | 1.000 | 1.000 | 1.000 | — | — |
| block distinct kpb2 — trigger | 1.000 | 1.000 | 1.000 | — | — |

At pair counts 8 and 16, every model except slot attention L128 is at or near 1.000; the interesting separation begins at 32–64 pairs.

**Dense matrix variants.** The additive state is the strongest dense variant in this regime: 0.985 at 32 pairs, 0.837 at 64, 0.478 at 128, and 0.206 at 256. Gated updates track additive almost exactly (0.985, 0.832, 0.474, 0.204), suggesting that at this scale a learned decay gate does not change the effective capacity. The delta rule is stable when keys are normalized but is consistently below additive (0.862, 0.517, 0.254, 0.127); its local error correction helps at very low load (8 pairs: 0.999) but not in the interference regime. Sparse top-$k$ heads also hurt (0.934, 0.676, 0.333, 0.145), consistent with the random-code negative result. We note that these comparisons are at a shared training budget and are not claims about the best possible delta or gated implementation; they establish that the simple additive state is a strong baseline.

**Slot attention.** With fixed key binding, attention over slots behaves as a soft slot selector. L32 is exact through its 32-slot capacity and then collapses: 1.000 at 32 pairs, 0.322 at 64, 0.072 at 128, and 0.023 at 256. L64 is exact through 64 slots (0.998 at 64) and collapses at 128 (0.056). L128 has 128 slots but narrower keys/values (8 dimensions, key and value halves of 4); it peaks at 0.895 at 8 pairs, degrades to 0.576 at 32, and reaches 0.124 at 128. Thus increasing the number of slots at fixed state entries does not preserve attention quality: the capacity is tied to the number of slots, but the optimization/attention burden grows.

**Block memory.** Plain block memory, where all keys in a block share one pattern, is exact through 64 pairs and collapses at 128 (0.169), as expected. Distinct-pattern block memory with a linear readout is exact through 64 pairs and then degrades (0.407 at 128, 0.204 at 192, 0.109 at 256). With demix, it is exact through all 256 pairs, matching the structured capacity $L \cdot 4 = 256$. The triggered readout matches demix on every cell.

The geometry ablations confirm the capacity boundary:
- **bs8** ($L=16,s=8$, 8 keys per block, capacity 128): demix is 1.000 through 128; linear is 0.877 at 32, 0.651 at 64, and 0.342 at 128. The linear readout collapses much earlier because each block has 8 random patterns and cross-talk begins as soon as a block has more than one key.
- **kpb2** ($L=64,s=4$, 2 keys per block, capacity 128): linear is exact through 64, then 0.436 at 128; demix is 1.000 through 128; trigger matches demix.

These ablations show that the reported gains track block capacity and pattern structure, not just total parameter count. They also make the caveat of Section 3.4 concrete: random nonorthogonal patterns produce cross-talk that demix removes; an orthogonal pattern design would make the linear readout exact.

**Parameter counts.** All main models use 1,024 state entries, but they are not parameter-matched. Matrix additive has 47,424 parameters; gated has 49,472; slot attention has 38,209 (L32), 35,649 (L64), and 34,369 (L128); block plain/distinct has 34,368; bs8 has 27,456; kpb2 has 26,176. Because block memory has fewer parameters than the dense matrix, the block capacity advantage is not a parameter-count artifact. A fully matched study (matching both state entries and total parameters with adapter parameters) is future work.

---

## 6. Triggered Readout: Spending Compute Only on Collisions

A demix decoder is not needed when a block holds only one key: the slot readout is already exact (at low load). The adaptive idea is to maintain a per-block occupancy counter during writes and apply demix only for queries whose block has more than one stored key. This trigger uses only information available during the recurrence (block occupancy), not future tokens or the target key; the counter requires $O(L)$ integers.

For the main distinct block model, the trigger rate is 0 through 64 pairs, 0.855 at 128, 0.988 at 192, and 1.000 at 256. For bs8, it is 0 through 16, 0.838 at 32, 0.996 at 64, and 1.000 at 128. For kpb2, it is 0 through 64 and 1.000 at 128. In every case the triggered readout matches the accuracy of always-demix on the same trained model.

The mechanism is most useful when the load is low or moderate: at 64 pairs, it performs no demix operations; at 128 pairs, only a fraction of queries need demix because not every block has overflowed. At full load (e.g., 256 pairs for $L=64,s=4$), every block is over capacity and the trigger rate is 1.0, so the method does not beat always-decoding in the worst case. We report **trigger rate**, not wall-clock FLOPs; a fused implementation and cost accounting on a real accelerator are future work. The trigger is also a simple occupancy rule; a learned or residual-confidence trigger, and its calibration on realistic query distributions, remain open.

---

## 7. Discussion and Limitations

### 7.1 What the results support

The controlled studies support a *capacity–compute* view of recurrent readout, but with a sharp boundary:

- A single linear query from a random sparse superposition is limited by interference; the wall is near $C\sim d$ in both theory and our experiments, independent of $s$ and not removed by 64 probes or a small learned decoder.
- The bit-capacity bound is a real ceiling, but generic random sparse codes plus OMP/IHT/amortized MLP decoders do not approach it at our scale. “The state has $d^2$ numbers” is not enough; the code and decoder must be structured.
- Structured block addressing gives exact capacity: $d^2/s^2$ in the Cartesian synthetic family and $L s$ in the block-diagonal MQAR family. In the latter, the state stores values under a known block transform; capacity comes from block-local basis patterns, not from compressing arbitrary dense history.
- A collision-triggered demix readout is a valid adaptive-compute mechanism: it matches always-demix accuracy and triggers at 0% on the easier cells. Its benefit is load-dependent and disappears when every block is over capacity.

### 7.2 Limitations

1. **Small scale and synthetic tasks.** The models have 26k–49k parameters, one recurrent layer, and are trained on synthetic MQAR or synthetic superposition tasks. We make no claim about language-model-scale behavior, LRA, RULER, or long-context frontier models.
2. **Parameter counts are not matched.** State entries are matched at 1,024 for the main comparisons, but total parameters differ. The block model has fewer parameters than the dense matrix, so the positive block result is not a parameter-count artifact; however, a matched study with adapters is needed.
3. **The demix advantage is code-specific.** The block-distinct patterns are random and nonorthogonal. If patterns are orthogonalized within each block, the plain linear readout $S_b p_j$ is already exact. Our result is therefore about the decodability of random block codes and the cost of inverting them, not a proof that linear readout is universally weaker than pseudoinverse demix. A fair universal comparison between slot selection and atom decoding remains open.
4. **Slot-attention baselines are not exhaustive.** We test L32, L64, and L128 at fixed state entries; L128 has narrower keys/values and degrades early. A 256-slot, width-4 slot baseline at equal capacity was not trained. The observed slot behavior should be read as a controlled family, not as the best possible slot attention.
5. **The synthetic block-address decoder uses the structured address/support.** `block_address` is a lookup in the Cartesian block family, not a blind sparse decoder. The oracle-key OMP results are upper bounds for a decoder that knows the candidate keys. These are appropriate for testing capacity regimes, but they are not deployable decoders on unknown keys.
6. **Theory is scoped.** Proposition 1 is for independent random sign keys and Gaussian values; Proposition 2 is a counting bound; Proposition 3–4 are structured constructions. We do not prove a multi-probe $O(Td)$ achievability theorem for general sparse codes, and our random-code experiments are consistent with a failure of that optimistic prediction at the tested scale.
7. **Training budgets and hyperparameters.** Matrix and slot runs use 1,500 steps and learning rate $3\times10^{-3}$; block runs use 3,000 steps and $1\times10^{-3}$. The delta variant needed normalized keys and a larger learning rate than our initial attempt; it may benefit from different tuning. We report the controlled comparison, not a claim of optimality.
8. **Trigger overhead and cost.** The trigger rate is reported, but we do not fuse the demix kernel or measure wall-clock speedups. The occupancy counters add $O(L)$ state. A deployment would need to include the decoding cost in the serving budget.
9. **No state-tracking claims.** We study associative recall; the readout does not change the recurrence class. We do not test parity, $S_5$, or other state-tracking tasks.
10. **No external KV-compression comparisons.** We do not compare against HOLA, DMC, SeKV, or full KV caches at equal memory. Those systems use side information and different write rules; the present study isolates readout class at a fixed state and is complementary.

### 7.3 Implications

The most practical implication is that structure matters more than raw sparsity in this regime. Random sparse keys and values look attractive in a bit-capacity calculation, but OMP, IHT, and a learned MLP all hit a wall near $C\sim d$. Block addressing and block-diagonal patterned memory, by contrast, deliver exact recall through their structured capacities and are easy to train at small scale. If one wants adaptive compute, a simple occupancy-triggered demix rule is sufficient to avoid decoding on easy queries; the next step is to measure its real cost and combine it with code designs whose patterns are orthogonal or learned rather than random.

The negative results are also useful. A learned amortized decoder did not beat IHT on random codes, and delta/gated/sparse-head matrix variants did not beat additive recall at our budgets. These results argue against claims that a sufficiently expressive readout or update rule automatically recovers capacity; the code and the readout must be co-designed.

---

## 8. Conclusion

We studied sparse superposition decoding as a readout problem for fixed-size recurrent memory. A one-probe query from a random sparse state is buried by interference once the number of atoms is of order $d$, and a bit-capacity bound limits how many sparse pairs any fixed state can encode. In controlled synthetic sweeps, matrix-OMP, matrix-IHT, and a learned amortized decoder do not reach that bound for random sparse codes. Structured codes are different: Cartesian block addressing is exact through $d^2/s^2$, and a block-diagonal recurrent memory with distinct per-key patterns and pseudoinverse demixing is exact through its structured capacity. In learned MQAR, demix is exact through 256 pairs while the slot-level linear readout on the same random patterns collapses after 64; a key-bound attention-over-slots baseline is exact only to its slot count; and a collision-triggered demix matches always-demix accuracy while decoding only when blocks overflow. The results support a capacity–compute view of recurrent readout, while making clear that generic random sparse decoding is not free and that the strongest gains come from structured addressing rather than from an unrestricted $d^2$ promise.

---

## Appendix A: Experimental Configurations

### A.1 Synthetic phase study

- $d \in \{16,32,64\}$; $C/d \in \{0.5,1,2,4,8\}$; $s \in \{1,2,4,8,16,32,64\}$; $T \in \{1,2,4,8,16,32,64\}$.
- Modes: `random` and `block`.
- 20 trials per cell; 9 decoders: linear, soft threshold, top-$k$, matrix-OMP, matrix-IHT, block-address, oracle-support, oracle-value, and (for block mode) block-address.
- Main cluster job: `ssd-phase` (job 129023), 29:07, 187,000 raw rows, 9,350 summary rows. Results and figures are in `results/cluster_full/`.
- Block-address results at $d=64$ use $s \in \{1,2,4,8,16,32\}$; $d^2/s^2$ capacity values: 4096, 1024, 256, 64, 16, 4.

### A.2 Learned amortized decoder

- $d=32$, $s=4$, $T=16$, training $C\in[8,128]$, validation midpoint $C$, evaluation at $C/d\in\{0.5,1,2,4\}$.
- MLP over flattened $Y$ and $q$, hidden 512, depth 3, value head + support logit head; loss MSE + 0.1 BCE.
- 4,000 steps, batch 128, AdamW; 3 seeds on the cluster (`ssd-amortized`, job 130958). Results in `results/cluster_amortized_d32_s4_T16/`.

### A.3 Learned MQAR suite

- $d_{\text{model}}=64$, value vocabulary 256, key vocabulary 256 (or 128 for kpb2), $d_{\text{state}}=32$ for matrix, 1,024 state entries for all main configs.
- Training: sampled $P\in[4,32]$, up to 16 queries per sequence, batch 64, 3 seeds; matrix/slot 1,500 steps with lr $3\times10^{-3}$; block 3,000 steps with lr $1\times10^{-3}$; AdamW, cosine schedule, gradient clipping 1.0. Evaluation: 256 sequences per cell, pairs 8/16/32/64/128/192/256 (bs8 and kpb2 up to their capacities).
- Cluster jobs: first suite 131603 (24 runs, 28.3 min) and extended suite 131792 (33 runs, 31.9 min). Results in `results/suite/` and `results/suite_131792/`.

---

## Appendix B: Proof Sketches

### B.1 Proposition 1 (one-probe interference)

For independent uniform $s$-sparse random sign keys, condition on $k_1$. For $i\ge2$, $k_i$ has random support of size $s$ and random signs. The overlap with $k_1$ has expected squared inner product $1/d$: each coordinate pair contributes with probability $(s/d)^2$ and size $1/s$, giving $d\cdot(s/d)^2\cdot(1/s^2)=1/d$; cross terms vanish by sign symmetry. Therefore $z=\sum_{i\ge2}(k_i^\top k_1)v_i$ has zero mean and, for Gaussian values $v_i\sim\mathcal{N}(0,I/d)$, covariance $\sum_i (k_i^\top k_1)^2 I/d \approx ((C-1)/d)(I/d)$ by concentration of the sum of squares. With prior $v_1\sim\mathcal{N}(0,I/d)$ and scalar noise variance $\sigma^2=((C-1)/d)(1/d)$, the posterior mean has per-coordinate MSE $\frac{(1/d)\sigma^2}{1/d+\sigma^2}=\frac{C-1}{d(d+C-1)}$; summing over $d$ coordinates gives $(C-1)/(d+C-1)$. This is constant once $C=\Omega(d)$. For non-Gaussian random unit values the calculation gives the interference scale $(C-1)/d$; we state the exact Bayes risk for the Gaussian model only.

### B.2 Proposition 2 (bit-capacity bound)

An ordered $s$-sparse key-value pair has at most $\binom{d}{s}^2 2^{2sb}$ possibilities for supports, signs, and $b$-bit entries; using $\binom{d}{s}\le (ed/s)^s$ gives about $2^{2s(\log_2(d/s)+\log_2 e+b)}$ possibilities per pair. If a $b d^2$-bit state must distinguish $C$ independent such pairs (so that recovery is possible for all of them), then $2^{2Cs(\log_2(d/s)+O(1)+b)}\le 2^{b d^2}$, yielding the stated bound. This is a counting argument, not an achievability or algorithm-time claim.

### B.3 Proposition 3 (Cartesian block addressing)

Partition coordinates into $n$ blocks of size $s$. Write $S$ in $n\times n$ blocks $S_{b_v,b_k}$. If atom $i$ has key in key block $b_k(i)$ and value in value block $b_v(i)$, it contributes only to $S_{b_v(i),b_k(i)}$. For target query $q=k_t$ supported in $b_k(t)$, block $S_{b_v(t),b_k(t)}q$ equals $v_t(k_t^\top k_t)=v_t$; contributions from atoms with other key blocks vanish because their dot product with $q$ is zero, and atoms with the same key block but other value blocks contribute to different row blocks. If at most one atom occupies each block pair, all $n^2$ pairs can be stored; for $C>n^2$ the pigeonhole principle forces collisions within a pair and the simple lookup no longer guarantees exactness. This proves exactness up to $n^2=d^2/s^2$ for the block-address decoder.

### B.4 Proposition 4 (block-diagonal demix)

In block $b$, let $P_b\in\mathbb{R}^{s\times s}$ have columns $p_1,\dots,p_s$. If values $v_j$ are written with keys $p_j$, the block state is $S_b=\sum_j v_j p_j^\top=V_b P_b^\top$ where the $j$-th column of $V_b$ is $v_j$. If $P_b$ is invertible, $S_b(P_b^\top)^{-1}=V_b$. With $k\le s$ keys, $P_b$ is replaced by its first $k$ columns and the Moore–Penrose pseudoinverse gives the least-squares/ exact recovery on the column space. A linear readout $S_b p_j$ gives $V_b P_b^\top p_j$; unless the columns are orthogonal, this is a mixture of values. If $P_b$ is orthogonal, $P_b^\top p_j=e_j$ and the linear readout is already exact, which is the caveat discussed in Sections 3.4 and 7.2.

### B.5 Why the random-code negative result does not contradict the structured results

The block-address decoder uses the block address/support structure, and the block-diagonal demix decoder knows the fixed within-block pattern matrix. The random-code decoders do not know the atom supports or key matrix; they must search over candidate keys or solve a bilinear sparse factorization problem. The negative random-code result is an empirical statement about OMP, IHT, and a small MLP at $d\le64$, not a lower bound against all possible structured or learned decoders. Conversely, the structured results are not evidence that random sparse codes are efficiently decodable.

---

## Appendix C: Additional Tables

### C.1 Full MQAR accuracy table (3 seeds)

| Model/readout | 8 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| matrix additive | 1.000 | 0.9997 | 0.985 | 0.837 | 0.478 | 0.305 | 0.206 |
| matrix delta | 0.999 | 0.988 | 0.862 | 0.517 | 0.254 | 0.175 | 0.127 |
| matrix gated | 1.000 | 0.9998 | 0.985 | 0.832 | 0.474 | 0.296 | 0.204 |
| matrix sparse | 0.999 | 0.994 | 0.934 | 0.676 | 0.333 | 0.206 | 0.145 |
| slot attention L32 | 1.000 | 1.000 | 1.000 | 0.322 | 0.072 | 0.036 | 0.023 |
| slot attention L64 | 0.9998 | 0.9997 | 0.999 | 0.998 | 0.056 | 0.024 | 0.014 |
| slot attention L128 | 0.895 | 0.773 | 0.576 | 0.314 | 0.124 | 0.008 | 0.007 |
| block plain | 1.000 | 1.000 | 1.000 | 1.000 | 0.169 | 0.037 | 0.020 |
| block distinct linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 | 0.204 | 0.109 |
| block distinct demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct bs8 linear | 1.000 | 1.000 | 0.877 | 0.651 | 0.342 | — | — |
| block distinct bs8 demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |
| block distinct kpb2 linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.436 | — | — |
| block distinct kpb2 demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |

### C.2 Trigger rates

| Config | 8 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| block distinct | 0 | 0 | 0 | 0 | 0.855 | 0.988 | 1.000 |
| block distinct bs8 | 0 | 0 | 0.838 | 0.996 | 1.000 | — | — |
| block distinct kpb2 | 0 | 0 | 0 | 0 | 1.000 | — | — |

### C.3 Representative standard deviations (3 seeds)

- block distinct linear at 128/192/256: $0.4066\pm0.0021$, $0.2036\pm0.0088$, $0.1086\pm0.0035$.
- matrix additive at 64/128/256: $0.8372\pm0.0050$, $0.4780\pm0.0039$, $0.2056\pm0.0026$.
- matrix delta at 32/64: $0.8615\pm0.0014$, $0.5173\pm0.0074$.
- matrix sparse at 32/64: $0.9339\pm0.0019$, $0.6759\pm0.0060$.
- slot attention L32 at 64/128: $0.3219\pm0.0056$, $0.0716\pm0.0030$; L64 at 64: $0.9981\pm0.0013$; L128 at 8/32: $0.8952\pm0.0064$, $0.5764\pm0.0117$.
- kpb2 linear at 128: $0.4357\pm0.0044$.

### C.4 Parameter counts (1,024 state entries; $d_{\text{model}}=64$, vocabulary 256)

| Model | Parameters |
|---|---:|
| matrix additive / delta / sparse | 47,424 |
| matrix gated | 49,472 |
| slot attention L32 | 38,209 |
| slot attention L64 | 35,649 |
| slot attention L128 | 34,369 |
| block plain / block distinct | 34,368 |
| block distinct bs8 | 27,456 |
| block distinct kpb2 | 26,176 |

State entries are equal in the main comparison; total parameters are not matched. A matched-parameter study is left to future work.

### C.5 Other synthetic results

At $d=32$, $s=4$, $T=32$, matrix-IHT gives 0.232 relative error and 0.80 exact rate at $C/d=2$, versus 0.850 error for matrix-OMP. At $d=64,s=4,T=64$, IHT is 1.00 exact at $C/d=1$ and 0.55 at $C/d=2$; at $C/d=4$ it is 0.00. Cartesian block addressing at $d=64$ is exact through $C=d^2/s^2$ for $s=4$ (256), $s=8$ (64), and $s=16$ (16), with the transition tracking the capacity rather than the random-code wall.

---

## Appendix D: Reproducibility and Artifacts

- Code and proposal: `proposal.md`, `src/`, `experiments/`, `analysis/`, `tests/`.
- Synthetic phase: `experiments/synthetic_phase.py`; cluster results `results/cluster_full/`.
- Amortized decoder: `experiments/train_amortized.py`; cluster results `results/cluster_amortized_d32_s4_T16/`.
- Learned MQAR: `experiments/train_mqar.py`; suite driver `experiments/run_suite.py`; results `results/suite_131792/`.
- Main cluster jobs: `129023` (synthetic phase, 29:07), `130958` (amortized decoder, 66:35), `131603` (first MQAR suite, 28:18), `131792` (extended MQAR suite, 31:55).
- All experiments use PyTorch 2.x on CPU; exact commands are in the repository README and scripts.

---

## References

Amit, D. J., Gutfreund, H., and Sompolinsky, H. (1985). Storing infinite numbers of patterns in a spin-glass model of neural networks. *Physical Review Letters*, 55(14):1530.

Arora, S., Eyuboglu, S., Timalsina, A., Johnson, I., Poli, M., Zou, J., Rudra, A., and Ré, C. (2024). Zoology: Measuring and improving recall in efficient language models. *ICLR*. arXiv:2312.04927.

Barrington, D. A. (1989). Bounded-width polynomial-size branching programs recognize exactly those languages in NC1. *Journal of Computer and System Sciences*, 38(1):150–164.

Behrouz, A., Santacatterina, M., and Zabih, R. (2025a). Titans: Learning to memorize at test time. arXiv:2501.00663.

Behrouz, A., et al. (2025b). ATLAS: Learning to optimally memorize the context at test time. arXiv:2505.23735.

Blumensath, T. and Davies, M. E. (2009). Iterative hard thresholding for compressed sensing. *Applied and Computational Harmonic Analysis*, 27(3):265–274.

Cabannes, R., Dohmatob, E., and Bietti, A. (2024). Scaling laws for associative memories. *ICLR*. arXiv:2310.02984.

Candès, E. J., Romberg, J., and Tao, T. (2006). Robust uncertainty principles: Exact signal reconstruction from highly incomplete frequency information. *IEEE Transactions on Information Theory*, 52(2):489–509.

Cui, A. (2026). A hippocampus for linear attention. arXiv:2607.02303.

Dao, T. and Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. *ICML*. arXiv:2405.21060.

Donoho, D. L. (2006). Compressed sensing. *IEEE Transactions on Information Theory*, 52(4):1289–1306.

Hsieh, C.-Y., et al. (2024). RULER: What’s the real context size of your long-context language models? arXiv:2404.06654.

Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences*, 79(8):2554–2558.

Jelassi, S., et al. (2024). Repeat after me: Transformers are better than state space models at copying. *ICML*. arXiv:2402.01032.

Joseph, A. and Barron, A. R. (2014). Fast sparse superposition codes have near exponential error probability for $R<C$. *IEEE Transactions on Information Theory*, 60(2):919–955.

Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F. (2020). Transformers are RNNs: Fast autoregressive transformers with linear attention. *ICML*. arXiv:2006.16236.

Kuratov, Y., et al. (2024). In search of needles in a 10M haystack: Recurrent memory finds what LLMs miss. arXiv:2406.10149.

Lample, G., Sablayrolles, A., Ranzato, M., Bordes, A., and Savalle, P.-E. (2019). Large memory layers with product keys. *NeurIPS*. arXiv:1907.05242.

Locatello, F., et al. (2020). Object-centric learning with slot attention. *NeurIPS*. arXiv:2006.15055.

Mazumdar, A. and Bartlett, P. L. (2017). Associative memory via a sparse recovery model. *NeurIPS*.

Merrill, W., Petty, J., and Sabharwal, A. (2024). The illusion of state in state-space models. *ICML*. arXiv:2405.04550.

Mohtashami, A. and Jaggi, M. (2023). Landmark attention: Random-access infinite context length for transformers. *NeurIPS*. arXiv:2305.16300.

Nawrot, P., et al. (2024). Dynamic memory compression: Retrofitting LLMs for accelerated inference. *ICML*. arXiv:2403.09636.

Needell, D. and Tropp, J. A. (2009). CoSaMP: Iterative signal recovery from incomplete and inaccurate samples. *Applied and Computational Harmonic Analysis*, 26(3):301–321.

Rae, J. W., et al. (2020). Compressive transformers for long-range sequence modelling. *ICLR*. arXiv:1911.05507.

Schlag, I., Irie, K., and Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML*. arXiv:2102.11174.

SeKV (2026). SeKV: Resolution-adaptive KV cache. arXiv:2606.31145.

Towards a mathematical theory of superposition (2026). arXiv:2608.27540.

Wu, Y., et al. (2022). Memorizing transformers. *ICLR*. arXiv:2203.08913.

Xiao, G., et al. (2024). Efficient streaming language models with attention sinks. *ICLR*. arXiv:2309.17453.

Yang, S., Wang, B., Shen, Y., Panda, R., and Kim, Y. (2024a). Parallelizing linear transformers with the delta rule over sequence length. *NeurIPS*. arXiv:2406.06484.

Yang, S., Kautz, J., and Hatamizadeh, A. (2024b). Gated delta networks: Improving Mamba2 with delta rule. arXiv:2412.06464.
