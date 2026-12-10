# Exact Multipartite PPT Balls in Symmetric $k$-Qubit Quantum State Spaces $\mathcal{D}(\mathrm{Sym}^k(\mathbb{C}^2))$ and Traceless Symmetric Spaces $\mathcal{D}(\mathrm{Sym}_0^2(\mathbb{C}^d))$

**Author:** Lluis Eriksson (December 2026)  
**License:** MIT (code) / CC-BY-4.0 (manuscript)

## Main Results
1. **Exact Pascal--Clebsch--Gordan Partial-Transpose Spectrum (all $k \ge 2$, all cuts $1 \le r \le \lfloor k/2 \rfloor$):**
   $$\operatorname{spec}\!\bigl(P_{\mathrm{Sym}^k(\mathbb{C}^2)}^{T_A}\bigr) = \Bigl\{\frac{\binom{k+1}{m}}{\binom{k}{r}} \;\text{with multiplicity}\; k+1-2m \;:\; m=0,\dots,r\Bigr\},$$
   yielding the orthogonal projector decomposition $P_{\mathrm{Sym}^k(\mathbb{C}^2)}^{T_1} = \frac{1}{k} I_{2k} + B^T B$ ($B B^T = I_{k-1}$).
2. **Exact $\mathfrak{su}(2)$ Spin-Covariance Identity, Sharp Universal Ceiling, and $1\mid(k-1)$ PPT Balls:**
   On $\ker(B) \cong \mathrm{Sym}^k(\mathbb{C}^2)$ ($j = k/2$), $X_S(c) = \frac{2}{k^2}(J_x|c\rangle\langle c|J_x + J_y|c\rangle\langle c|J_y + J_z|c\rangle\langle c|J_z - j^2|c\rangle\langle c|)$ with $\operatorname{Tr}(X_S(c)) = \frac{1}{k}$ and $\max_{\|c\|=1}\operatorname{Tr}(S(c)^2) = j^4 + \frac{1}{2}j^2$ for all $j \ge \frac{3}{2}$ ($=2$ for $j=1$), establishing the exact minimal-eigenspace ceiling $J_{\ker B}^*(k) = \frac{k^2+1}{2}$ ($k \ge 3$) and upper bound $R_{\mathrm{PPT}}(k; 1) \le R_{\mathrm{cat}}(k; 1) = \sqrt{\frac{2}{(k+1)(k^3+k^2+k-1)}}$ ($k \ge 3$; $\frac{1}{2\sqrt{6}}$ at $k=2$), matching unconstrained global BFGS to $10^{-10}$.
3. **Universal Binomial Cat Bounds for All Cuts $r\mid(k-r)$ & Exact Universal Cubic Law on $\mathcal{D}(\mathrm{Sym}_0^2(\mathbb{C}^d))$ ($d \ge 3$):**
   Constructive strictly positive cat witnesses at $J_{\mathrm{cat}}(k, r) = \frac{1}{2}\binom{k}{r}^2 + \frac{1+\delta_{2r,k}}{2}$ force exponential collapse $R_{\mathrm{PPT}}^{\mathrm{all}} \le \sqrt{\frac{\pi}{k}}\,2^{-k}(1+o(1))$, while the unique anomaly $(k, r) = (4, 2)$ is resolved via $\mathrm{Sym}^4(\mathbb{C}^2) \cong \mathrm{Sym}_0^2(\mathbb{C}^3)$ as the $d = 3$ member of the universal cubic law
   $$Q_d(u) = (d^3 - 2d - 2)u^3 + 2(d^2 - d - 3)u^2 + 2(d^2 - d - 3)u + 2(d - 1) = 0,$$
   with exact trace sign-flip identity $(d-1)^3 Q_d(-\frac{1}{d-1}) = -(d-4)(d-2)^2$ yielding the exact rational miracle $u_*(4) = -\frac{1}{3}$, $J_*(4) = 9$, $R_{\mathrm{PPT}}(\mathcal{D}(\mathrm{Sym}_0^2(\mathbb{C}^4))) \le \frac{1}{12\sqrt{5}}$.

## Five-Layer Verification
- **Layer 1 (`verify_symmetric_kqubit_ppt_balls.py`):** 16/16 AST-pure exact-$\mathbb{Q}/\mathbb{Z}$ checks (`0` float, `0` complex, `0` `ast.Div`).
- **Layer 2 (`lean/SymmetricKQubitAndTracelessPPTBalls.lean`):** 36 standalone zero-import constructive Lean 4.36.0 theorems (`-DwarningAsError=true`, `0 sorryAx`, `0 Classical.choice`).
- **Layer 3 (`tests/test_adversarial.py`):** 34/34 adversarial `pytest` checks.
- **Layer 4 (`scripts/generate_figures.py`):** 3× 300-DPI STIX publication figures.
- **Layer 5 (`paper/main.tex`):** 4-pass `pdflatex + bibtex`, `0` overfull boxes, `0` warnings.
