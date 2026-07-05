# Appendix A: Theory of the Antipodal-Collapse Failure Mode

This appendix collects the mathematical results behind the main-text NO-GO
diagnostic. The setting is real amplitude encoding of a data vector
$x\in\mathbb{R}^d$ (with $d=2^n$ after zero-padding),

$$
|\psi(x)\rangle \;=\; \frac{x}{\lVert x\rVert_2},
\qquad
\rho(x) \;=\; |\psi(x)\rangle\langle\psi(x)|,
\tag{A.0}
$$

and a variational classifier that reads out a logit from exact (infinite-shot,
statevector) expectation values,

$$
f(x) \;=\; \sum_{q=0}^{n-1} w_q\,\langle Z_q\rangle_{U(\theta)|\psi(x)\rangle} \;+\; b .
$$

The diagnostic is the class-mean trace distance
$T=\tfrac12\lVert\bar\rho_0-\bar\rho_1\rVert_1$ of the class-conditional mean
states $\bar\rho_c=\mathbb{E}[\rho(x)\mid \text{class }c]$. Notation follows
`docs/DISSERTATION.md`: $\langle Z_q\rangle$ is the Pauli-$Z$ expectation on
qubit $q$, $\sigma(z)=1/(1+e^{-z})$ is the logistic function, and
$\lVert\cdot\rVert_1$, $\lVert\cdot\rVert_\infty$ denote the trace (nuclear) and
operator (spectral) norms of a Hermitian matrix.

Sections A.1–A.6 are self-contained. Where a result reconstructs one first
stated by Wang, Wang, Qi & Wu (2025) [arXiv:2503.01545] we say so explicitly; the derivations
here are independent.

---

## A.1 Pointwise collapse and the folded-Bayes floor

### A.1.1 Pointwise sign invariance (exact)

**Proposition A.1.** *For every $x\in\mathbb{R}^d$ with $x\neq 0$,
$\rho(x)=\rho(-x)$.*

*Proof.* By (A.0), $|\psi(-x)\rangle = (-x)/\lVert -x\rVert_2 =
-\,x/\lVert x\rVert_2 = -|\psi(x)\rangle$, using $\lVert -x\rVert_2=\lVert
x\rVert_2$. Hence

$$
\rho(-x) = |\psi(-x)\rangle\langle\psi(-x)|
= (-1)(-1)\,|\psi(x)\rangle\langle\psi(x)|
= \rho(x). \qquad\blacksquare
\tag{A.1}
$$

The global sign is a global phase $e^{i\pi}$, which cancels between the ket and
the bra of every rank-one projector. $\square$

**Corollary A.2 (universal collapse).** *Let $\mathcal{C}$ be any map from
density matrices to outputs — any unitary $U(\theta)$ followed by any set of
observables, any post-processing, any finite or infinite shot count, any
classical head. If the classifier's output is a function of $\rho(x)$ alone,
i.e. $g(x)=\mathcal{C}(\rho(x))$, then $g(x)=g(-x)$ for all $x$.*

*Proof.* Immediate from Proposition A.1: $g(-x)=\mathcal{C}(\rho(-x))=
\mathcal{C}(\rho(x))=g(x)$. $\blacksquare$

The scope of Corollary A.2 is worth stating plainly. It is not a statement about
a particular ansatz or readout. Every Born-rule quantity — $\langle
O\rangle_{U\rho U^\dagger}=\operatorname{Tr}[U^\dagger O U\,\rho(x)]$ for any
observable $O$, any measurement distribution, any number of shots — is a
function of $\rho(x)$. All such quantities are therefore blind to the sign of
$x$. This is the exact mechanism verified empirically in this repository:
$\max_x |f(x)-f(-x)| = 0.0$ (Section 10.2 of the dissertation, and Appendix C
"Sign invariance").

### A.1.2 The folded (projective) problem and its Bayes floor

Pointwise invariance forces a distributional consequence. Let $p_0,p_1$ be the
class-conditional densities of $x$ on $\mathbb{R}^d\setminus\{0\}$, with equal
priors $\tfrac12,\tfrac12$. Because every $\rho$-based classifier identifies $x$
with $-x$, the *only* information available to it is the class posterior on the
quotient space $\mathcal{S} = (\mathbb{R}^d\setminus\{0\})/\{x\sim -x\}$ — real
projective space, i.e. rays through the origin identified with their antipodes.

Define the **folded class-conditional densities** on a fundamental domain
(one representative per antipodal pair):

$$
q_c(x) \;\propto\; p_c(x) + p_c(-x), \qquad c\in\{0,1\},
\tag{A.2}
$$

normalized over the fundamental domain. $q_c$ is the pushforward of $p_c$ under
the folding map $x\mapsto [x]=\{x,-x\}$: it is the probability that a class-$c$
sample lands on the ray $[x]$, irrespective of which of the two antipodal
points it occupies.

**Theorem A.3 (folded-Bayes floor).** *With equal priors, every classifier of
the form $g(x)=\mathcal{C}(\rho(x))$ has misclassification error at least the
Bayes error of the folded two-class problem:*

$$
\operatorname{err}(g) \;\ge\; \operatorname{err}^\star_{\mathrm{fold}}
\;=\; \frac{1}{2}\int_{\mathcal{S}} \min\!\big(q_0(x),\,q_1(x)\big)\,dx .
\tag{A.3}
$$

*Proof.* By Corollary A.2, $g$ is constant on each antipodal class $[x]$, so $g$
factors through the folding map: $g(x)=\tilde g([x])$ for some
$\tilde g:\mathcal{S}\to\{0,1\}$. Thus $g$ is exactly a classifier *on the
folded problem* with class-conditional densities $q_0,q_1$ from (A.2) and equal
priors. The error of any classifier is lower-bounded by the Bayes error of the
problem it acts on; for two classes with equal priors the Bayes error is
$\tfrac12\int\min(q_0,q_1)$ [standard; e.g. Devroye et al., *A Probabilistic
Theory of Pattern Recognition*, 1996, Thm. 2.2]. Since $g$ ranges over a subset
of all folded classifiers (those realizable by $\mathcal{C}\circ\rho$), its
error cannot beat the folded Bayes classifier. Hence (A.3). $\blacksquare$

Two remarks make the geometry concrete.

*(i) The floor is intrinsic to the encoding, not to the ansatz.* $q_0,q_1$
depend only on the raw densities $p_0,p_1$ and the folding map — no circuit
appears. A more expressive $U(\theta)$, more layers, or more shots cannot lower
(A.3); they only affect whether the floor is attained.

*(ii) Exact-mirror special case (chance floor).* Suppose the two classes are
exact reflections of one another, $p_0(x)=p_1(-x)$ for all $x$. Then

$$
q_0(x) \propto p_0(x)+p_0(-x) = p_1(-x)+p_1(x) \propto q_1(x),
$$

so $q_0\equiv q_1$ after normalization. The folded problem has *identical*
class-conditionals, its Bayes error is $\tfrac12\int\min(q_0,q_1)=\tfrac12$, and
therefore

$$
p_0(x)=p_1(-x)\ \forall x
\;\;\Longrightarrow\;\;
\operatorname{err}(g)\ge \tfrac12 \quad(\text{chance}).
\tag{A.4}
$$

Exact antipodal (mirror) class distributions render *every* $\rho$-based
classifier no better than a coin flip. This is the theorem the paper stands on:
the failure is a property of the encoding geometry, provable before any training.

**Connection to Zając et al. [2026; arXiv:2602.21350].** Zając et al. analyze amplitude encoding
through the equivalence class it induces on inputs and the associated
Berry-connection / global-phase gauge structure: physical states are points of
projective Hilbert space, and the encoding map $\mathbb{R}^d\to\mathbb{CP}^{d-1}$
collapses each gauge orbit to a single point. For real amplitudes the relevant
orbit is exactly the antipodal pair $\{x,-x\}$ (the residual $\mathbb{Z}_2$ of
the $U(1)$ phase), so their quotient specializes to our $\mathcal{S}$ and their
gauge-invariance statement is the geometric parent of Proposition A.1. Theorem
A.3 is the decision-theoretic content of that quotient: folding the input
distribution over the gauge orbit sets a Bayes floor that no observable on the
projective state can cross.

**Escaping the regime.** All of A.1 assumes a single *static* amplitude
encoding, so that the sample enters the model only through $\rho(x)$. Data
re-uploading [Pérez-Salinas et al., 2020] interleaves the data with trainable
gates at multiple layers, so the model is no longer a function of a single
$\rho(x)$ and Corollary A.2 does not apply — which is precisely why the
re-uploading QNN in this repository breaks the sign symmetry and escapes the
floor.

---

## A.2 The single-shot Helstrom bound and why it does not bind

### A.2.1 Statement

For discriminating two equally weighted quantum states $\bar\rho_0,\bar\rho_1$
with a *single* copy and an optimal projective (Helstrom) measurement, the
maximum success probability is

$$
P_{\mathrm{succ}}^{\mathrm{single}}
\;=\; \frac{1}{2}\Big(1 + T(\bar\rho_0,\bar\rho_1)\Big),
\qquad
T(\bar\rho_0,\bar\rho_1)=\tfrac12\lVert\bar\rho_0-\bar\rho_1\rVert_1 ,
\tag{A.5}
$$

the Helstrom–Holevo bound [Helstrom, 1969; Holevo, 1973]. In the code this is
`helstrom_ceiling(T) = 0.5*(1+T)`.

### A.2.2 Why (A.5) is *not* an accuracy bound for the classifier

The classifier does **not** perform single-shot discrimination of the two
class-*mean* mixtures $\bar\rho_0,\bar\rho_1$. It reads exact expectation values
of *individual* encoded samples $\rho(x)$ and feeds them to a trained head. The
two problems are different, and (A.5) can be strictly exceeded. The following
counterexample makes the gap total.

**Counterexample A.4.** Take one qubit. Let

- **class 0** emit $|0\rangle$ or $|1\rangle$, each with probability $\tfrac12$;
- **class 1** emit $|{+}\rangle$ or $|{-}\rangle$, each with probability
  $\tfrac12$, where $|\pm\rangle=(|0\rangle\pm|1\rangle)/\sqrt2$.

The class-mean mixtures are

$$
\bar\rho_0 = \tfrac12|0\rangle\langle0| + \tfrac12|1\rangle\langle1| = \tfrac12 I,
\qquad
\bar\rho_1 = \tfrac12|{+}\rangle\langle{+}| + \tfrac12|{-}\rangle\langle{-}| = \tfrac12 I,
$$

so $\bar\rho_0=\bar\rho_1=I/2$ and hence $T=0$. The single-shot ceiling (A.5)
reads $P^{\mathrm{single}}_{\mathrm{succ}}=\tfrac12$ — no better than chance.

Yet a *per-sample* readout separates the classes **perfectly**. On class-0
samples the expectations are $(\langle Z\rangle,\langle X\rangle)=(\pm 1,0)$;
on class-1 samples they are $(0,\pm 1)$. The feature $\langle Z\rangle^2$ alone
is $1$ for class 0 and $0$ for class 1: zero error. The single-shot ceiling
$\tfrac12$ is beaten by the maximum possible margin.

The point is that (A.5) collapses each class to *one* averaged state and asks a
single-copy question, discarding exactly the within-class, per-sample structure
that an expectation-value classifier exploits. Note also that this
counterexample does **not** contradict A.1: here $p_1(x)=p_0(-x)$ *fails*
(rotating $|0\rangle$ by $90^\circ$ is not a sign flip), the folded densities
$q_0,q_1$ differ, and the folded Bayes error is $0$ — fully consistent with the
perfect separation.

### A.2.3 The empirical companion

The synthetic sweep of this repository realizes the same phenomenon on a trained
QNN. At spherical-cap angle $\cos\theta=-0.98$ the measured class-mean trace
distance is $T=0.185$, so the single-shot ceiling is
$\tfrac12(1+T)=0.593$; the *measured* QNN accuracy is $\mathbf{0.694}$,
strictly above the ceiling:

$$
0.694 \;>\; 0.593 = \tfrac12(1+0.185).
$$

This is a live demonstration, on real numbers, that $\tfrac12(1+T)$ does not
bind an expectation-value classifier.

**Conclusion.** $\tfrac12(1+T)$ is a *heuristic screen* for whether the class
means are distinguishable at all — cheap, one-sided, and useful — but it is not
a rigorous accuracy bound. The rigorous statement is Theorem A.3. We treat the
honesty of this distinction as a feature of the diagnostic, not a caveat to be
hidden: the main-text NO-GO rule never asserts $\tfrac12(1+T)$ as a ceiling on
achievable accuracy.

---

## A.3 Why $z$-scoring manufactures antipodality

Antipodal class means are not exotic; standard preprocessing creates them. Model
a balanced two-cluster distribution: class $c$ has raw feature mean $\mu_c$,
with equal class sizes.

**Proposition A.5.** *Let the global (unlabeled) mean be
$m=\tfrac12(\mu_0+\mu_1)$ (exact for balanced classes). Centering
$x\mapsto x-m$ maps the class means to*

$$
\mu_0 - m = +\tfrac12(\mu_0-\mu_1),
\qquad
\mu_1 - m = -\tfrac12(\mu_0-\mu_1),
\tag{A.6}
$$

*i.e. exactly antipodal, for any original geometry $\mu_0,\mu_1$. Per-feature
scaling $x_j\mapsto x_j/s_j$ with $s_j>0$ preserves the sign of every
coordinate, so the scaled means remain exactly antipodal:
$\tilde\mu_1 = -\tilde\mu_0$ where $\tilde\mu_{c,j}=(\mu_{c,j}-m_j)/s_j$.*

*Proof.* (A.6) is immediate from $m=\tfrac12(\mu_0+\mu_1)$. Scaling acts
coordinatewise by a positive factor $1/s_j$, hence commutes with negation:
$\tilde\mu_1 = D\,(\mu_1-m) = D\,(-(\mu_0-m)) = -\tilde\mu_0$ with
$D=\operatorname{diag}(1/s_j)$. The cosine between the scaled class means is
therefore $\cos(\tilde\mu_0,\tilde\mu_1) = -1$ exactly. $\blacksquare$

So $z$-scoring — the default for tabular data — drives the class-mean cosine to
$-1$ whenever the data are balanced and roughly two-cluster. Real data satisfy
these assumptions only approximately, and the measured cosines land just short
of $-1$: **heart $-0.984$, breast cancer $-0.959$** (measured; the residual
gap is the deviation from exact balance/two-cluster). Feeding near-antipodal
class means into amplitude encoding pushes $\bar\rho_0,\bar\rho_1$ toward a
common mixed state and drives $T$ toward zero (Section A.6), the collapse of A.1.

By contrast, image datasets that are *not* $z$-scored (non-negative pixel
intensities, no centering) keep their class means in a shared positive orthant,
with measured cosines in the $+0.9$ to $+0.98$ range — far from antipodal, and
correspondingly safe.

Wang et al. [arXiv:2503.01545, Prop. 2] establish the same standardization-
induced antipodality; Proposition A.5 is a self-contained re-derivation with the
explicit balanced-mean identity (A.6).

---

## A.4 A loss lower bound from the mean-logit gap

### A.4.1 The logit is linear in $\rho$

The readout logit is an affine functional of the encoded state. Writing the
diagonal $Z$-readout in the Heisenberg picture,

$$
f(x) = \sum_q w_q \operatorname{Tr}\!\big[Z_q\,U\rho(x)U^\dagger\big] + b
= \operatorname{Tr}\!\big[A\,\rho(x)\big] + b,
\qquad
A = U^\dagger\Big(\sum_q w_q Z_q\Big)U .
\tag{A.7}
$$

$A$ is Hermitian, and since $U$ is unitary and each $Z_q$ has spectrum
$\{\pm1\}$,

$$
\lVert A\rVert_\infty
= \Big\lVert \sum_q w_q Z_q \Big\rVert_\infty
\le \sum_q |w_q|\,\lVert Z_q\rVert_\infty
= \sum_q |w_q|.
\tag{A.8}
$$

### A.4.2 The mean-logit gap is controlled by $T$

Taking class expectations of (A.7), the constant $b$ cancels in the difference,
and $\mathbb{E}_c[\rho(x)] = \bar\rho_c$ by linearity of the trace:

$$
\big|\,\mathbb{E}_0 f - \mathbb{E}_1 f\,\big|
= \big|\operatorname{Tr}[A(\bar\rho_0-\bar\rho_1)]\big| .
$$

By Hölder duality of the Schatten norms, $|\operatorname{Tr}[AB]|\le
\lVert A\rVert_\infty\,\lVert B\rVert_1$, applied with $B=\bar\rho_0-\bar\rho_1$
and using $\lVert\bar\rho_0-\bar\rho_1\rVert_1 = 2T$,

$$
\boxed{\;
\big|\,\mathbb{E}_0 f - \mathbb{E}_1 f\,\big|
\;\le\; \lVert A\rVert_\infty\,\lVert\bar\rho_0-\bar\rho_1\rVert_1
\;=\; 2\,T\,\lVert A\rVert_\infty
\;\le\; 2\,T\,\sum_q |w_q|.
\;}
\tag{A.9}
$$

Small $T$ forces the *class-averaged* logits to be close: the two classes are
pushed to a common mean logit, up to the readout scale $\sum_q|w_q|$.

### A.4.3 From a small mean gap to a BCE floor

Let $\Delta = |\mathbb{E}_0 f - \mathbb{E}_1 f|$ be the mean-logit gap bounded in
(A.9). The per-sample BCE is $\ell(f,y) = -\log\sigma\big((2y-1)f\big)$, a convex
function of $f$ for each label. Using $-\log\sigma(z) = \operatorname{softplus}(-z)$,
which is convex, Jensen's inequality gives a floor on the class-averaged risk in
terms of the *mean* logits alone:

$$
\mathbb{E}_{c}\,\ell(f,y{=}c)
\;\ge\; \operatorname{softplus}\!\big(-(2c-1)\,\mathbb{E}_c f\big),
\qquad
\mathcal{L}
= \tfrac12\big(\mathbb{E}_0\ell + \mathbb{E}_1\ell\big).
\tag{A.10}
$$

Write $\mu_0=\mathbb{E}_0 f$, $\mu_1=\mathbb{E}_1 f$, so $|\mu_1-\mu_0|=\Delta$.
For class 0 the target logit is $-\infty$, for class 1 it is $+\infty$; the
averaged lower bound

$$
\mathcal{L} \;\ge\; \tfrac12\Big[\operatorname{softplus}(\mu_0)
+ \operatorname{softplus}(-\mu_1)\Big]
$$

is minimized over the free *shift* $t$ (replace $\mu_0\to \mu_0+t$, $\mu_1\to
\mu_1+t$, which the bias $b$ can realize while holding $\Delta$ fixed).
Minimizing over $t$ with $\mu_1-\mu_0=\Delta$ held fixed yields the symmetric
optimum $\mu_0=-\Delta/2,\ \mu_1=+\Delta/2$, giving the explicit floor

$$
\boxed{\;
\mathcal{L}
\;\ge\;
\operatorname{softplus}\!\big(-\Delta/2\big)
= \log\!\Big(1+e^{-\Delta/2}\Big)
\;\ge\; \log\!\Big(1+e^{-T\sum_q|w_q|}\Big).
\;}
\tag{A.11}
$$

As $T\to 0$ the floor rises to $\log 2$ — the BCE of a chance classifier —
*unless* the readout scale $\sum_q|w_q|$ is driven up to compensate. This is the
loss barrier: with a bounded readout, vanishing $T$ prices in a nonzero minimum
cross-entropy.

**What is and is not bounded.** The bound (A.11) constrains the loss achievable
with *class-averaged* logits separated by at most $\Delta$. It does **not** claim
the classifier cannot separate individual samples — A.2's counterexample shows a
model can have $\mathbb{E}_0 f=\mathbb{E}_1 f$ (zero mean gap) yet classify
perfectly using higher moments such as $\langle Z\rangle^2$. (A.11) is a
statement about the *first-moment* channel of the logit; it bites precisely when
the useful signal lives in that channel, which is the regime the main-text rule
targets. The rigorous obstruction remains Theorem A.3; (A.11) quantifies the
soft version that a gradient-trained BCE model actually feels.

**Remedies loosen the floor.** Any preprocessing that raises $T$ relaxes the
$T\sum_q|w_q|$ term in (A.11) and lowers the guaranteed loss floor. The
bias-pad remedy does exactly this where it recovers accuracy: measured
$T$ rises **heart $0.255\to0.393$** and **breast cancer $0.276\to0.427$**
(both recover), whereas on digits and fashion $\Delta T\approx 0$ and neither
the floor nor the accuracy moves — the loosening of (A.11) tracks the recovery.

Wang et al. [arXiv:2503.01545] give the original loss lower bound; (A.7)–(A.11)
are a self-contained reconstruction with the norm-duality step made explicit.

---

## A.5 Note on Wang et al. Prop. 3

Proposition 3 of Wang, Wang, Qi & Wu (2025) [arXiv:2503.01545] prints the
class-conditional relation as $p_{1,j}(x) = -\,p_{2,j}(x)$. As printed this is
impossible: a probability density cannot be negative. The intended relation is
the **reflection relation**

$$
p_{1,j}(x) = p_{2,j}(-x),
$$

which is the exact-mirror hypothesis used in our (A.4) and is what makes their
argument go through (a reflected pair, not a negated density). Under the
reflection reading the two folded densities coincide and the chance floor
follows, exactly as in Theorem A.3. The correction is cosmetic: it does not
affect their conclusions, which rely on the reflection relation throughout.

---

## A.6 A threshold from theory and the synthetic sweep

### A.6.1 Trace distance of two pure states

**Proposition A.6.** *For two pure states $|\phi_0\rangle,|\phi_1\rangle$
subtending angle $\alpha$ (so $|\langle\phi_0|\phi_1\rangle|=\cos\alpha$),*

$$
T\big(|\phi_0\rangle\langle\phi_0|,\,|\phi_1\rangle\langle\phi_1|\big)
= \sqrt{1-|\langle\phi_0|\phi_1\rangle|^2}
= |\sin\alpha| .
\tag{A.12}
$$

*Proof.* The difference $\Delta=|\phi_0\rangle\langle\phi_0|-|\phi_1\rangle\langle\phi_1|$
is Hermitian with rank $\le 2$ and trace $0$, so its two nonzero eigenvalues are
$\pm\lambda$. Then $\operatorname{Tr}[\Delta^2]=2\lambda^2$; direct expansion
gives $\operatorname{Tr}[\Delta^2]=2-2|\langle\phi_0|\phi_1\rangle|^2$, so
$\lambda=\sqrt{1-|\langle\phi_0|\phi_1\rangle|^2}$ and
$T=\tfrac12\lVert\Delta\rVert_1=\tfrac12(|\lambda|+|-\lambda|)=\lambda=|\sin\alpha|$.
$\blacksquare$

Two consequences. First, orthogonal states ($\alpha=90^\circ$) give $T=1$;
antipodal *raw vectors* map to the **same** encoded state ($|\psi(-x)\rangle=
-|\psi(x)\rangle$, $\alpha=0$, $T=0$) — the collapse again. Second, and
crucially for the diagnostic, $T$ is a property of the *mean* states, and
averaging over within-class noise strictly shrinks it.

### A.6.2 Noise shrinks $T$

Class means of noisy spherical caps are mixed, not pure, and mixing pulls
$\bar\rho_0,\bar\rho_1$ toward $I/D$, reducing $\lVert\bar\rho_0-\bar\rho_1\rVert_1$.
The sweep makes this quantitative: at **exact antipodality** ($\cos\theta=-1$)
the measured $T=0.100$, not $0$, precisely because within-class noise
($\sigma=0.18$) breaks the exact mirror symmetry of the two class-conditional
distributions — the population statement (A.4) is an idealization that finite
noise softens.

### A.6.3 The measured $T\leftrightarrow$ accuracy map and the threshold zone

The synthetic sweep (spherical caps, $d=16$, noise $0.18$, 10 seeds; classical
control flat at $1.000$) exhibits a monotone map from $T$ to QNN accuracy:

| $\cos\theta$ | $T$ | QNN acc | $\tfrac12(1+T)$ |
|---|---|---|---|
| $-1.00$ | $0.100$ | $0.511$ | $0.550$ |
| $-0.98$ | $0.185$ | $0.694$ | $0.593$ |
| $-0.95$ | $0.254$ | $0.802$ | $0.627$ |
| $-0.90$ | $0.332$ | $0.873$ | $0.666$ |
| $-0.80$ | $0.437$ | $0.949$ | $0.719$ |
| $-0.60$ | $0.566$ | $0.987$ | $0.783$ |
| $-0.30$ | $0.665$ | $0.999$ | $0.833$ |
| $\;\;\,0.00$ | $0.695$ | $1.000$ | $0.848$ |

Accuracy climbs smoothly from chance at $T\approx 0.1$ to perfect by
$T\approx 0.6$; the $\cos\theta=-0.98$ row is the A.2 companion ($0.694>0.593$).
Combining the loss floor (A.11) — which pushes accuracy toward chance as
$T\to 0$ — with this monotone empirical map justifies a **threshold zone**
rather than a sharp cut. The main-text NO-GO rule is:

$$
\boxed{\;T < 0.3 \ \textbf{ and }\ (\text{linear probe accuracy}) > 0.85
\;\Longrightarrow\; \text{NO-GO}. \;}
\tag{A.13}
$$

The second, two-sided clause is essential: small $T$ alone is *not* a failure
certificate. A cheap classical linear probe must *also* confirm the classes are
separable in raw space, so the flag fires only for genuine encoding failure, not
for intrinsically-close classes.

Checked against the five real datasets:

| Dataset | $T$ | probe | (A.13) fires? | QNN outcome |
|---|---|---|---|---|
| heart | $0.255$ | $0.866$ | **yes** (NO-GO) | fails ✓ |
| breast cancer | $0.276$ | $0.967$ | **yes** (NO-GO) | fails ✓ |
| fashion_mnist | $0.193$ | $0.787$ | no (probe $<0.85$) | fine ✓ |
| digits | $0.451$ | — | no ($T\ge0.3$) | fine ✓ |
| ionosphere | $0.564$ | — | no ($T\ge0.3$) | fine ✓ |

The flagged datasets (heart, breast) are exactly those where the QNN fails; the
probe clause rescues fashion_mnist ($T=0.193$ is small, but probe $0.787<0.85$
signals intrinsically-close classes, not encoding failure — and the QNN is
indeed fine); digits and ionosphere pass on the $T$ clause.

**Honest scope of the zone.** The specific constants $(0.3,\,0.85)$ were tuned
*post hoc* on these five datasets. Their prospective validation is limited: the
synthetic cap family confirms the monotone $T\leftrightarrow$ accuracy trend
that motivates a low-$T$ cut, and the bias-pad remedy ranking was forecast
correctly from $\Delta T$ (Section A.4). We do not claim (A.13) is a universal
constant; we claim it is a calibrated, mechanistically-grounded screen whose two
clauses each have an independent theoretical basis (A.3/A.4 for $T$, linear
separability for the probe).

---

## Numerical verification

Two claims of this appendix were checked directly against the repository's
`qnn_vs_classical.diagnostics.trace_distance` (real-symmetric eigenvalue trace
distance), run with `PYTHONPATH=src`:

1. **$T=|\sin\alpha|$ (Proposition A.6, Eq. A.12).** For two real pure states at
   angles $0$ and $\alpha$, the computed trace distance matched $|\sin\alpha|$
   for $\alpha\in\{0,\,0.2,\,\pi/6,\,\pi/4,\,\pi/3,\,\pi/2,\,1.3\}$ to within
   $1.1\times10^{-16}$ (machine precision).

2. **A.2 counterexample (Counterexample A.4).** For class 0
   $=\{|0\rangle,|1\rangle\}$ and class 1 $=\{|{+}\rangle,|{-}\rangle\}$, the
   class-mean mixtures were both $I/2$ and the computed trace distance was
   $T=1.1\times10^{-16}\approx 0$, while the per-sample expectations separated
   the classes perfectly: class 0 gave $(\langle Z\rangle,\langle X\rangle)=
   (\pm1,0)$ and class 1 gave $(0,\pm1)$. This confirms $T=0$ with perfect
   expectation-value separability, as claimed.

Both checks passed. The pure-state identity is exact to machine precision, and
the counterexample reproduces the total gap between the single-shot ceiling
($\tfrac12$) and per-sample separability (zero error).

---

## References (appendix)

- Helstrom, C. W. (1969). Quantum detection and estimation theory. *Journal of Statistical Physics*, 1(2), 231–252.
- Holevo, A. S. (1973). Statistical decision theory for quantum systems. *Journal of Multivariate Analysis*, 3(4), 337–394.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Wang, Wang, Qi & Wu (2025). Limitations of Amplitude Encoding on Quantum Classification. *arXiv:2503.01545*. (Standardization-induced antipodality, Prop. 2; loss lower bound; Prop. 3 reflection relation.)
- Zając, Cybulski, Dziewit & Kulpa (2026). The Inverse Born Rule Equivalence and the amplitude-encoding gauge structure. *arXiv:2602.21350*. (Amplitude-encoding equivalence classes and the Berry-connection / projective-Hilbert-space view; vanishing Berry connection for real amplitudes; re-uploading escape.)
- Devroye, L., Györfi, L., & Lugosi, G. (1996). *A Probabilistic Theory of Pattern Recognition*. Springer. (Two-class Bayes error, Thm. 2.2.)
