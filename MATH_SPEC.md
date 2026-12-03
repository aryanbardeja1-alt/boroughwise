# MATH_SPEC: research audit and unified growth + uncertainty model for Fix London

**Status:** research output, 3 Dec 2026. **No code was changed.** This file is the only artifact.
Code (`app.py`, `src/`, `scripts/`, `tests/`, `data/`) is owned by the session finishing the hackathon build. Every change proposed here is a plan for that owner, to be done after the 7:30pm deadline unless they have spare time.

Contents
1. [Scope, framing and how each paper was accessed](#1-scope-framing-and-how-each-paper-was-accessed)
2. [Per-paper audits](#2-per-paper-audits)
3. [Compatibility verdict](#3-compatibility-verdict)
4. [Unified mathematical specification](#4-unified-mathematical-specification)
5. [Integration with fix-london-data](#5-integration-with-fix-london-data): which ideas survive at borough × year, and the function-by-function map
6. [Phased implementation plan](#6-phased-implementation-plan-no-code-edited-yet)
7. [Sources](#7-sources)

---

## 1. Scope, framing and how each paper was accessed

### 1.1 The level mismatch, which drives most of the verdict

Six of the seven papers are **cross-sectional, property-level AVMs**. They take one home's attributes and estimate its price *today*, using tens of thousands to 1.5 M transactions. Fix London does something else. It **forecasts borough-level growth 1–5 years ahead** (`100·Δlog` of annual mean rent / price). It does this on a **32 boroughs × 11 years = 352-row panel** (`data/panel.parquet`, 2015–2025).

Consequences:
- Headline AVM accuracies (MdAPE ≈ 5%) do **not** transfer. They measure a different estimand.
- Any method that needs thousands of rows per fitted model (XGBoost error models, KANs, stacking meta-learners, LLM few-shot comparables) is out of reach statistically, whatever its merit.
- What *does* transfer:
  - **calibration logic** (conformal, normalised scores)
  - **attribution logic** (Shapley values; exact for our linear model)
  - **spatial residual logic** (kriging or spatial lag of residuals)
  - an **elasticity definition** for explanations
  - the **validation lessons** (temporal splits, leakage)

### 1.2 Access log (what was actually read)

| # | Paper | Access | Source read |
|---|---|---|---|
| 1 | Tchuente, *Real Estate AVM with XAI Based on Shapley Values* (JREFE 72, 2026; online 2024) | **Full text** | Springer HTML, via the user's UCL institutional access in the browser |
| 2 | Bjørgve, Oust, Pollestad, Sandnes, Sønstebø, *Comparing Housing Valuation Techniques and Stacked Generalization* (JREFE 72(3), 2026) | **Full text** | Open-access PDF (d-nb.info), text-extracted |
| 3 | Pollestad, Næss, Oust, *Towards a Better Uncertainty Quantification in AVMs* (JREFE 72(3), 2026; online 2024) | **Full text** | Open-access PDF (d-nb.info), text-extracted. Some tables were garbled in extraction; those numbers are not quoted |
| 4 | Faxvaag, Aarsnes, Oust, *Incorporating LLMs in Automated Real Estate Valuation* (J. Real Estate Research 48(3), 2026) | **Full text, except tables** | Open-access T&F HTML in the browser. Tables 1–8 are download links, so only numbers stated in the prose are quoted |
| 5 | Geerts, Reusens, Baesens, vanden Broucke, De Weerdt, *On the Performance of LLMs for Real Estate Appraisal* (arXiv 2506.11812, ECML-PKDD 2025) | **Full text** | arXiv HTML v1 |
| 6 | Le et al., *From prediction to explanation for price–volume dynamics in real estate market* (Interface Focus 16, 2026, doi 10.1098/rsfs.2025.0069) | **Full text** | PMC HTML. Equations were flattened by HTML extraction, so sub/superscripts should be checked against the PDF before citing |
| 7 | Cellmer & Kobylińska, *Housing Price Prediction – ML and Geostatistical Methods* (REMV 33(1), 2025) | **Full text** | Open-access PDF, text-extracted. Table 5 columns were scrambled; only unambiguous numbers are quoted |

No paper was worked from its abstract alone. Note for the record: arXiv 2312.06531 is **not** Pollestad et al. It is Hjort et al., *spatially weighted conformal prediction* for AVMs, a different paper. It is not audited here.

Equations below are transcribed from the papers. Where a paper gives no formula, this file says so and does not supply one on its behalf.

---

## 2. Per-paper audits

Each audit covers: what the paper does → its math as given → validation and leakage → weak claims → what Fix London can take from it.

### 2.1 Tchuente: RF AVM explained with Shapley values

**What:** France's open "Demandes de valeurs foncières" notarial data, 2015–2021. It covers **1,505,033 transactions in 9 cities** (Strasbourg is excluded because Alsace-Moselle is missing from the data). One random-forest model per city is explained locally and globally with SHAP.

**Math as given:**
- Metrics are MAE, RMSE, MSLE $=\frac1n\sum(\log(y_i+1)-\log(\hat y_i+1))^2$, R², and quartiles of the error.
- Shapley value:
  $$\varphi_i(x)=\sum_{S\subseteq F\setminus\{i\}}\frac{|S|!\,(|F|-|S|-1)!}{|F|!}\big[f_{S\cup\{i\}}(x_{S\cup\{i\}})-f_S(x_S)\big]$$
  Here $f_S$ is defined as "the trained model on the subset of features S".

**Validation:**
- **Random 75/25 split.** Hyperparameters are tuned by 5-fold CV on the 75% (scikit-learn RF; grid over n_estimators, max_depth and bootstrap).
- Year and quarter of sale are features, so a random split interleaves future and past sales.
- **No out-of-time test.**

**Problems and weak claims:**
1. **Outlier filter on the target, applied before the split.** Transactions above "Q3 plus one-half the IQR" of *price* are removed per city. That is an unusually aggressive upper-tail-only cut (the usual rule is 1.5·IQR). It truncates the test set, which flatters the errors. It also cannot be applied at inference, because the price is unknown then.
2. **The Shapley formula does not match what was computed.** The retraining definition ($f_S$ = model retrained on $S$) is not what the SHAP library computes. The library uses expectations of one fitted model over a background distribution. The paper also says Shapley cost is exponential "based on the number of instances"; it is exponential in the number of **features**. And it calls the SHAP base value "the average of the target variable"; in SHAP it is $E[f(X)]$ over the background, not the mean of $y$.
3. **Explainer not reported.** Which SHAP explainer was used is not stated. A runtime of ~24 h for 1,000 instances on 8 CPUs suggests a model-agnostic explainer rather than TreeSHAP; that is an inference, not stated in the paper.
4. **Possible degenerate forest.** The chosen model is 2,500 trees, max_depth 32, **bootstrap = False**, for every city. `max_features` is not reported. If it was left at scikit-learn's regressor default (all features), then without bootstrap all trees are essentially the same tree.
5. **Symmetry property misread.** It is "illustrated" with one-hot dummy pairs (sale vs sale-before-completion). Those dummies are perfectly dependent, which is not the symmetry axiom.
6. **Correlated features attributed freely.** Postal code, latitude and longitude are all features, yet credit is split among them without discussion of dependence.
7. **Fair:** the paper explicitly concedes that SHAP shows correlations, not causes (Limitations, point 1).

**Take for Fix London:** local and global Shapley attribution as the explanation output. For our linear model it is exact and costs nothing (see §4.6). Take the *non-causal* disclaimer. **Leave** target-based outlier filtering and the random split.

### 2.2 Bjørgve et al.: CSM vs LAD vs XGB, and stacking

**What:**
- **164,619 Oslo apartment transactions**, 2008–2022. Target: ln(price per m²).
- Three base models:
  - **CSM**: kNN with K = 10 on 13 standardised dimensions, including Days elapsed, latitude and longitude. Distance-weighted average.
  - **LAD**: median regression.
  - **XGB**: MAE objective, grid search with 5-fold CV.
- Stacking: an XGB meta-model on base predictions plus the XGB inputs, with 5-fold out-of-fold base predictions.

**Math as given:**
- Eq. 1, weighted Euclidean distance $d(x,y)$ with weights $w_i$. The weights are the OLS coefficients on standardised training data. Footnote 3: latitude and longitude both get 0.2415 via mean-encoded district.
- Eq. 2, the LAD hedonic:
  $$\ln P_i=\beta_0+\sum_k\beta_kX_{k,i}+\sum_t\sum_q\gamma_{t,q}(\text{Year}_t\times\text{Quarter}_q)+\sum_d\delta_d\text{District}_d+\sum_k\sum_d\theta_{kd}(X_{k,i}\times\text{District}_d)+\sum_k\sum_t\phi_{kt}(X_{k,i}\times\text{Year}_t)+\varepsilon_i$$

**Results (Table 3, random 25% test, n = 41,155):**

| Model | MdAPE |
|---|---|
| XGB | 5.24% |
| XGB+CSM+LAD (stack) | 5.17% |
| CSM | 6.51% |
| LAD | 7.22% |

AVMU is 8.36% for XGB vs 8.31% for the stack.

Out-of-time test (Table 4, last 2,000 sales):

| Model | MdAPE |
|---|---|
| XGB | 5.66% |
| XGB+CSM | 5.26% |

**Validation and leakage:**
1. **The headline split is random.** CSM's neighbours include Days elapsed. Under a random split, a test sale's nearest comparables can be *later* sales in the same building. That is information an appraiser would not have, and it inflates CSM most.
2. **Out-of-time check is thin.** It exists (good) but has only 2,000 observations and no confidence interval. It is unclear how LAD's Year×Quarter fixed effects are handled for quarters unseen in training.
3. Repeat sales of the same unit across train and test are not addressed.

**Weak claims:**
- "Stacked models consistently outperform" rests on MdAPE differences of 0.03–0.07 pp **without any significance test or resampling**.
- Conversely, the out-of-time gain from stacking (0.40 pp) is larger than in the main test. That undercuts the abstract's "marginal" framing for the realistic use case. The paper notes the result but keeps the conclusion.
- SHAP for kNN uses only 300 background and 100 explained points (KernelSHAP-style). Rankings from such small samples are noisy.
- The approach to SHAP of the stack (base-model SHAP re-weighted by "influence") is described in a figure note, not formalised.

**Take for Fix London:**
1. **No stacking.** On data ~470× larger than ours (164,619 vs 352 rows), the gain was within noise in the main test. With 352 rows, a meta-learner would overfit.
2. A **comparable-sales / kNN view is close to a spatial residual smoother**, which §4.4 implements more cheaply.
3. **Always report an out-of-time test.** The ranking held up, but levels degraded.

### 2.3 Pollestad, Næss, Oust: uncertainty quantification + AVMU

**What:**
- 51,747 Oslo apartment sales, 2016–2022. Target: total price in NOK, untransformed.
- Point AVMs: XGB, RF, SVM.
- Data split at random into 40% (AVM training) / 20% (validation, for estimators needing unseen data) / 20% (calibration, and meta-estimators "if necessary") / 20% (test).

**Math as given:**
- **DLE** (Eqs. 1–2): fit $|\hat y_{i,m}-y_i| = F(\hat y_{i,m},x_i)+\varepsilon$ on the validation set with XGB; then $U_{i,m,1}=F(\hat y_{i,m},x_i)$.
- **Bootstrap** (Eq. 3): $U_{i,m,2}=\operatorname{std}(\hat y^{(1)}_{i,m},\dots,\hat y^{(n_{BOOT})}_{i,m})$ with $n_{BOOT}=40$.
- **QR** (Eqs. 4–7): $U_{i,m,3}=Q_{0.95,m}(x_i)-Q_{0.05,m}(x_i)$. The quantile models minimise a weighted loss $\tau\sum_{y>\hat y}l_m+(1-\tau)\sum_{y<\hat y}l_m$.
- **Meta-estimators:**
  - average (Eq. 8)
  - weighted vote, Eq. 9: $\sum_j w_jU^{cal}_j$, with weights grid-searched on Spearman correlation
  - stacked XGB on $(\hat y, x, U_{BE})$ (Eqs. 10–11)
- **Conformal calibration** (Eqs. 12–13):
  $$s_{i,m,j}=\frac{|y_i-\hat y_{i,m}|}{U_{i,m,j}},\qquad U^{cal}_{i,m,j}=\frac{q_{m,j}\,U_{i,m,j}}{z_{0.9}}$$
  where $q$ is the 90th percentile of the calibration scores and $z_{0.9}=1.645$. The 90% interval is $\hat y\pm qU$.
- **Log score** (Eq. 14, Gaussian NLL):
  $$LS=\frac1{2n}\sum\big[\ln 2\pi+2\ln U^{cal}+(\hat y-y)^2/U^{cal\,2}\big]$$
- **AVMU** (Eqs. 15–16): $\frac1n\sum U^{cal}_i/\hat y_i$, the mean calibrated SD as a share of the prediction.

**Results:**
- Out-of-sample MAE: NOK 381,561 (XGB), 415,664 (RF), 396,771 (SVM).
- **Every estimator reached ≥ 89.98% coverage** on the test set.
- DLE is the best base estimator; the stack and the vote are best overall. DLE and stack correlate at ρ = 0.967.
- AVMU ranks the 3 AVMs in the same order as MAPE and RMSE.

**Validation and leakage:**
1. **Exchangeability is assumed because the split is random.** The authors say so: "drawn randomly from the same spatial and temporal domains". There is **no out-of-time calibration test**. The coverage claim is therefore only established for interpolation inside 2016–2022, which includes COVID. It is not established for forecasting.
2. **Possible in-sample leakage into the stack.** Eqs. 10–11 train the stack "for 1 ≤ i ≤ n_Valid", using BE outputs, *including DLE's*, on the same validation set DLE was trained on. If so, the stack sees in-sample DLE values and over-trusts DLE. The 0.967 correlation is consistent with this. Fig. 1 instead says meta-estimators may use subsample 3. The paper is ambiguous here.
3. **Outcome-dependent filter.** Sales with sale price < ½ or > 2× list price are dropped. This is mild, but unknowable at valuation time.

**Math gaps and weak claims:**
- **(a)** Eq. 4 weights the AVM's own loss $l_m$, not $|y-\hat y|$. It yields quantiles only if $l_m$ is absolute loss; with squared loss it gives expectiles. The text also has a typo, τ = 0.095 for 0.95.
- **(b)** The division by $z_{0.9}$ adds a **normality assumption** on top of a distribution-free method. The log-score ranking inherits that assumption, while house-price errors are heavy-tailed.
- **(c)** No finite-sample $(n+1)$ correction to $q$. This is negligible at their n, but not at ours.
- **(d)** Only marginal coverage is checked. There is no conditional coverage by district or price band.
- **(e)** "AVMU correctly identifies the best AVM" is evidence from **3 models**. A rank match among 3 happens by chance with probability 1/6.
- **(f)** Absolute (symmetric) uncertainty is acknowledged as a limitation.

**Take for Fix London:** this is **the core of our uncertainty layer**: normalised split-conformal scores, a per-unit scale $U$, and the evaluation trio (coverage, Spearman$(U,|e|)$, a proper score). Adapt it:
- calibrate on **walk-forward origins**, not random folds
- use signed scores, so bands can be asymmetric
- apply the finite-sample quantile
- replace the XGB DLE with a 0–2 parameter scale model, because n is tiny
- drop the normality conversion where possible

### 2.4 Faxvaag, Aarsnes, Oust: LLM-extracted listing features in an AVM

**What:**
- **9,842 Oslo sales (finn.no listings), Jan 2022 – Mar 2023**, from Solgt.no.
- `gpt-3.5-turbo-0125` reads the listing text (title, description, image captions) under a Norwegian rule prompt. It outputs **9 features**: housing standard, parking type, kitchen age, bathroom age, storage size, storage count, outdoor-area type, outdoor-area size, fireplaces.
- These are added to OLS and XGB models.

**Math as given:**
- Eq. 1 (OLS): $\ln P_{it}=\alpha_0+\delta_t+\sum_k\beta_kX_{kit}+\varepsilon_{it}$, with $P$ = price per m². Time is in 4 equal-count dummies; building year is in quintile dummies.
- XGB: "$y_i$ is the target value represented by the dwelling price". No equation is given for the XGB objective.

**Results (prose):**

| Model | RMSE (without → with LLM features) | MAPE (without → with LLM features) |
|---|---|---|
| XGB | 10.53% → 7.97% (−24.31%) | 6.36% → 5.39% (−15.25%) |
| OLS | 17.65% → 16.42% | 9.26% → 8.10% |

**Extraction check:**
- Validated on 200 hand-labelled listings over 15 repeated runs.
- **Housing standard accuracy only 31.5–36.5%** (correlation ≈ 0.72); parking correlation ≈ 0.79–0.81.
- Fireplace F1 ≈ 0.91.

**Validation and leakage:**
1. One **85/15 train/test split**. The paper does not state whether it is random or temporal. There is no CV over splits and no confidence intervals.
2. **Outlier selection looked at results.** Isolation-Forest outlier removal was tuned by "further testing showed that removing 9.5% of the possible outliers provided the best results". Unless that test excluded the test set, this is selection on test performance. Imputation (mean, mode, median) also appears to be computed on the full dataset.
3. **Listing text is written by the selling agent, who knows the asking price.** "Housing standard" may encode the agent's pricing language rather than the property's condition. That is a **target-proxy risk**. It is consistent with the feature being the most important despite ~34% agreement with human labels.
4. Memorisation of outcomes is unlikely, because the sales post-date that GPT-3.5 snapshot's training data. The paper does not discuss this.

**Weak claims and gaps:**
- "Significantly boost" has no significance test.
- OLS and XGB have **different targets**: ln price per m² vs dwelling price. Fig. 5 says the SHAP values are in NOK per m², so the RMSE% comparison across model families is not like-for-like.
- 0-means-missing coding is mixed with true zeros (fireplace 0 = "none").
- SHAP dependence plots are interpreted causally ("a fireplace may hold economic value…").

**Take for Fix London:** conceptually, *LLM as an offline feature extractor with a hand-labelled audit set* is the only sound LLM pattern in this set. But Fix London has **no listing text at borough level**, and the data path is offline CSVs. So it is **deferred** (Phase 5, optional), not part of the core model.

### 2.5 Geerts et al.: LLMs as direct appraisers

**What:**
- Datasets:
  - King County (Kaggle, 2014–15)
  - Flanders (proprietary, 2015–2023)
  - Barcelona listings (2018)
  - Beijing (Kaggle Lianjia, 2015–2017)
- LLMs: Llama 3.2 3B, Llama 3.1 70B and GPT-4o-mini, at temperature 0, seed 0.
- Prompts: zero-shot; optional market report; 3 or 10 in-context examples chosen by haversine (geographic) or cosine (hedonic) distance, or mixed.
- The LLM is asked for a price, then a "90% coverage" interval, then its top-5 features.
- Baselines: kNN and **untuned, default LightGBM** (with and without coordinates), with EnbPI intervals via MAPIE.

**Math as given:** essentially none. The metrics (MAPE, PE SD, coverage, MPIW) and both distances are defined **in prose only**. The only notation is the dataset and a generic loss $L(\hat y,y)$ (§2).

**Results:**
- MAPE, 10-example mixed prompt (Table 2):

  | Dataset | GPT-4o-mini | LightGBM |
  |---|---|---|
  | King County | 0.186 | 0.138 |
  | Flanders | 0.317 | 0.263 |
  | Barcelona | 0.184 | 0.156 |
  | Beijing | 0.413 | 0.106 |

- **Coverage of the "90%" LLM intervals (Table 3): 1.2–64.0%**, against 85–90.5% for LightGBM with EnbPI.

**Validation:**
1. The split is described as 60:20:20, but Table 1 counts give roughly 42/20/38 for Barcelona. Random vs temporal is **not stated**.
2. Only 1,000 random test cases per dataset, a single seed, no CIs and no significance tests.
3. **The best prompt was chosen by ranking across datasets**, apparently on test results.
4. **Pretraining contamination is not discussed**, although King County and Beijing are public Kaggle sets.

**Weak claims:**
- The abstract says explanations agree with SHAP, "confirming their trustworthiness". §3.3 disclaims any faithfulness check, and the evidence is Venn-diagram overlap only.
- "Significantly enhance" has no test.
- A King County MAPE of 0.1390 is called a "complete match" with LGBM's 0.1378; that number appears in no table.
- "High-parameter LLMs outperform kNN" is contradicted by Table 2 for at least one LLM in 3 of 4 datasets.
- Intervals are sometimes *wider* than LGBM's (Llama 3.2 on Barcelona), contradicting "LLMs generate narrower intervals".

**Take for Fix London:** a **negative result we rely on**. An LLM is not a substitute for the point model *or* the uncertainty model: it is worse on accuracy and severely overconfident. Excluded.

### 2.6 Le et al.: EX-KAN, with price–volume elasticities

**What:**
- **1,826 Australian suburbs × 256 months (Jan 2003 – Apr 2024)**. Inputs are $L=6$ lags of price and volume (Eq. 3.3); outputs are price and volume at $h\in\{3,6,12\}$ months, forecast directly (Eq. 3.2).
- Compared against KAN, LSTM, TSMixer and Transformer. Chronological 70/10/20 split, 5 seeds.

**Math as given:**
- KAN core (Eq. 3.5, "simplified"): $f(x)=\sum_{i=1}^d g_i(x_i)$. **No spline basis, grid, width or depth is specified.** What makes EX-KAN different from KAN is never defined, although an ablation (Table 5) attributes 6.5–27% MAE gains to "the EX-KAN specification".
- Elasticity (Eq. 3.11; Eq. 3.12 is analogous for price lags):
  $$E^{P\leftarrow V}_l(t,s)=\frac{\partial\hat P_{t+h,s}}{\partial V_{t-l,s}}\cdot\frac{V_{t-l,s}}{\hat P_{t+h,s}+\epsilon}$$
  Aggregated as median, mean, IQR and positive share $\frac1N\sum\mathbb 1(E_i>0)$ (Eq. 3.14).
- Regimes are cut at $q_{0.1}/q_{0.9}$ of price (Eq. 3.15).

**Results:**
- Price MAE beats TSMixer at 3 and 6 months (p < 0.001 and 0.001, paired t over seeds). TSMixer wins at 12 months (p ≈ 0.14–0.33).
- Median volume→price elasticity: 0.0066 (3m), 0.0067 (6m), **−0.0030 (12m)**. Positive share: 0.72, 0.64, 0.45.

**Validation and leakage:**
1. Scaling uses training statistics only (good).
2. **No purge gap** between splits, so the last 12-month training targets fall in the validation period.
3. The regime quantiles' sample is unspecified.
4. The test period (≈ Mar 2020 – Apr 2024) is COVID-dominated and not discussed.
5. **No naive persistence baseline**, which is the obvious comparator for price *levels*.

**Math gaps and weak claims:**
- **(a)** The loss $l(\cdot)$ in Eq. 3.8 is unspecified.
- **(b)** Not stated whether derivatives are taken on standardised or raw inputs. They need a chain-rule factor $\sigma_P/\sigma_V$ if inputs are standardised.
- **(c)** The elasticity is per lag $l$, but Table 6 reports one value per horizon; the aggregation over $l$ is unstated.
- **(d)** ~500 "sampled sensitivities" per horizon, against roughly 93k test points, with no sampling rule.
- **(e)** Regime sizes contradict Eq. 3.15: "high" has N ≈ 333–357, not ~10%.
- **(f)** The elasticities are called "not causal", yet §5.8 explains their signs with liquidity, affordability and loss-aversion stories.
- **(g)** Five seeds are not independent test samples, so the t-tests overstate certainty.

**Take for Fix London:**
- The **elasticity output** (derivative × level ratio, aggregated by median, IQR and positive share, reported *per horizon*). We put it in log-log form, which removes the arbitrary $\epsilon$ and is well defined for growth targets.
- The idea that **lagged transaction volume** is a candidate driver with a **horizon-dependent sign**.
- **Not** the KAN. It needs ~10⁶ windows; we have 352 rows.

### 2.7 Cellmer & Kobylińska: ML + kriged residuals

**What:**
- Warsaw **asking prices** scraped from gratka.pl: **4,958 training listings (15 Dec 2023)** and **2,349 test listings (15 Jan 2024)**.
- Target: ln(price per m²).
- Six models (OLS, regression tree, bagging, RF, XGB, SVM-linear) in R `caret` with 5-fold CV.
- Training residuals pass a Moran's-I check (p < 0.05). They are then interpolated by **ordinary kriging** with a **spherical semivariogram** per model. The final prediction is model prediction + kriged residual at the test location.

**Math as given:** only the metric formulas (Table 3: MSE, RMSE, MAE, MAPE). **No kriging system, variogram equation or fitted parameters are given.**

**Results:** with kriging, test RMSE is 2,749–3,333 PLN/m² and RF is best (MAPE < 10%). SVM's RMSE falls by ≈ 500 PLN/m². RF changes least.

**Validation and leakage:**
1. Train and test are disjoint by date (good). But the authors concede that the **same flat can appear in both sets** via different agencies, which makes the kriged residual partly memorised.
2. **The kriged residuals are in-sample training residuals.** RF's training MAPE is 4.48% (overfit), so its residuals are shrunk towards 0. That is exactly why RF gains least. The correct construction uses *out-of-fold* residuals.
3. The residual maps are drawn in PLN/m², while the target is ln price. Whether the kriging is on the log or the level scale is not stated.

**Weak claims:**
- "Significantly improves" has no test.
- One month of test data, asking rather than transaction prices, and hyperparameters chosen "iteratively by successive approximations".
- The abstract's "local factors … can be directly incorporated … with dedicated maps" is not tested separately from the residual correction.

**Take for Fix London:** an additive **spatial residual correction gated by a Moran's I test**, but built from **out-of-fold** (walk-forward) residuals and evaluated out-of-time.

### 2.8 Audit summary

| Paper | Estimand | Split | Main leakage / validity risk | Main math gap | Verdict |
|---|---|---|---|---|---|
| 1 Tchuente | property price | random 75/25 | target-based outlier cut before split | retraining-Shapley formula ≠ SHAP as computed | **use** (SHAP output) |
| 2 Bjørgve | ln €/m² | random 75/25 (+ small out-of-time) | kNN comparables from the future | stack-SHAP not formalised; no significance tests | **use the lessons** (no stacking, out-of-time) |
| 3 Pollestad | NOK price | random 40/20/20/20 | exchangeability assumed; possible in-sample DLE→stack | normality conversion; Eq. 4 only a quantile under $|\cdot|$ loss | **use** (UQ core) |
| 4 Faxvaag | ln NOK/m² (OLS), price (XGB) | 85/15, type unstated | outlier rule tuned on results; agent text as price proxy | targets differ across models | **defer** (no borough text) |
| 5 Geerts | price | 60/20/20 (stated, not as counted) | prompt chosen on test; contamination | metrics and distances in prose only | **exclude** |
| 6 Le EX-KAN | suburb price level | chronological 70/10/20 | no purge gap; no naive baseline | KAN/EX-KAN under-specified; elasticity scale | **use elasticity + volume idea only** |
| 7 Cellmer | ln PLN/m² asking | by date (1 month apart) | in-sample residuals kriged; duplicate listings | no kriging/variogram math | **use, fixed** (out-of-fold residuals) |

Cross-paper notes:
- Papers 2, 3 and 4 come from the same NTNU group and use Oslo data, and they share the random-split habit.
- Paper 2 uses Paper 3's AVMU.
- None of the seven uses a fully temporal, rolling-origin evaluation, which is the only kind that matches a forecasting product.

---

## 3. Compatibility verdict

### 3.1 Criteria for "combinable into one model"

- **C1, same algebra:** the component must live in, or attach additively to, a single additive predictor of log growth.
- **C2, small-n viable:** it must be estimable with 352 rows, 32 spatial units and ≤ 6 walk-forward origins.
- **C3, temporally valid:** it must be fit and calibrated using only information before the forecast origin.
- **C4, product constraints:** no network at runtime, ≤ 15 ridge features (Global Constraints), and it must work for whichever point model wins the backtest. Rent currently uses the `baseline` model, because ridge lost 2/6 folds (MAE 5.50 vs 5.41); price uses ridge (5/6 folds, 2.98 vs 3.09).

### 3.2 Compatible subset: Papers 3 + 1 + 2 + 7 + (6, partially)

All of them fit **one additive decomposition** of the forecast, so they compose without conflict:

$$\hat y_{b,t+h}=\underbrace{\hat g^{L}_{t+h}}_{\text{London AR(1)}}+\underbrace{c+\alpha_b+\textstyle\sum_j\beta_j z_{b,j}}_{\text{ridge + borough FE}\;\leftarrow\text{SHAP (P1,P2)}}+\underbrace{\rho\,\tilde e_{b}}_{\text{spatial residual (P7)}}\;\;\pm\;\underbrace{\text{conformal band}(U_b,q_h)}_{\text{(P3)}}$$

and the elasticity (P6) is the derivative of this same function.

| Paper | What it contributes | Why it fits C1–C4 |
|---|---|---|
| **P3 Pollestad** | normalised conformal calibration, per-unit scale $U$, coverage / Spearman / proper-score evaluation | Model-agnostic, so it works for ridge *and* baseline (C4). Cheap. Needs only out-of-fold residuals, which we already produce in `walk_forward` (C3). |
| **P1 Tchuente** | additive local + global Shapley attribution | For a linear model with independent-feature (interventional) SHAP, $\varphi_j=\beta_j(x_j-\bar x_j)$ exactly. Our `contributions()` already computes $\beta^z_j z_j$, which *is* this quantity (C1, C2). |
| **P2 Bjørgve** | the negative stacking result; out-of-time evaluation; group aggregation of SHAP | Justifies *not* adding a meta-learner (C2). Group sums are valid because SHAP is additive. |
| **P7 Cellmer** | spatial residual correction, gated by Moran's I | Additive (C1). Small-n viable as a contiguity lag, or a 3-parameter variogram pooled across years (C2). Out-of-fold residuals fix the leak (C3). As a post-hoc term it does not use up one of the 15 feature slots (C4). |
| **P6 Le** (partial) | per-horizon elasticity diagnostic; lagged volume as a feature | The derivative is defined for any forecast function (C1). The volume series exists per local authority in UK HPI (to be verified in `data/raw`). The KAN itself is **excluded**. |

### 3.3 Excluded, and why

| Paper / component | Conflict |
|---|---|
| **P5 Geerts (LLM as appraiser)** | Direct conflict with P3. Its intervals cover 1–64% against a 90% target, and it is less accurate than an untuned LightGBM. It is non-deterministic across model versions, and it needs network or GPU at runtime (fails C4). It predicts property prices, not growth. |
| **P4 Faxvaag (LLM features)** | Not wrong, but **unnecessary complexity now**. There is no borough-level text corpus in the pipeline, and a labelled audit set would be needed (their key feature agreed with humans only ~34%). It would also add a target-proxy risk and use up feature slots (C4). Kept as an optional offline Phase 5. |
| **P6's KAN architecture** | Fails C2 by four orders of magnitude, and its specification is incomplete (§2.6). |
| **P2's stacking / P3's XGB DLE and stacked meta-estimator** | Fail C2. Each would fit a second learner on ≤ 192 out-of-fold rows per horizon, and P2 shows the gain is within noise even at n = 123k. |
| **Random-split protocols (P1–P5)** | Fail C3. Every metric they report is an interpolation metric. |

---

## 4. Unified mathematical specification

### 4.0 Assumptions (stated, per project CLAUDE.md)

- **A1.** The deliverable stays borough × year growth, h = 1..5, rent and price separately. No property-level AVM is introduced.
- **A2.** The point model is unchanged in form (ridge + borough FE on relative growth, plus London AR(1)). Only an optional lagged-volume feature is added. The uncertainty, spatial and explanation layers wrap *whichever* point model wins the walk-forward backtest per target, including `baseline` for rent.
- **A3.** The band target is **80%**, matching `lo80/hi80` in `FORECAST_COLS`. All coverage claims are approximate under temporal non-exchangeability; the guarantee in P3 does not carry over.
- **A4.** Nothing here changes `src/schema.py`. All outputs fit the existing `FORECAST_COLS` / `CONTRIB_COLS`, except the elasticity table, which is a new parquet file (`data/elasticity.parquet`). Adding it is the owning session's call.

### 4.1 Notation

- Boroughs $b\in\mathcal B$, with $|\mathcal B|=32$; City of London is excluded.
- Years $t$; forecast origin $o$ (the last observed year); horizon $h\in\{1,\dots,5\}$; target $k\in\{\text{rent},\text{price}\}$ (dropped from notation below).
- Level $Y_{b,t}$; growth $y_{b,t}=100\,\Delta\log Y_{b,t}$ in pp; London growth $g^L_t$; relative growth $\tilde y_{b,t}=y_{b,t}-g^L_t$.
- Feature vector $x_{b,t}\in\mathbb R^p$ with $p\le15$. It uses information up to $t-1$ only (as in `src/features.py`). Standardised with *training-fold* mean $\mu$ and SD $s$: $z_{b,t}=(x_{b,t}-\mu)\oslash s$.

### 4.2 Point model and objective function

**London level (unchanged):**

$$g^L_{t}=a+\phi\,g^L_{t-1}+c\,\Delta r_{t-1}+\varepsilon^L_t,\qquad \phi\in[0,0.98],\;\varepsilon^L_t\sim(0,\sigma_L^2)$$

This is fit by OLS on years ≤ o. The Bank Rate change $\Delta r$ is set to 0 out of sample, and paths are clipped to ±15 pp. The forecast is $\hat g^L_{o+h}$.

**Relative level, the objective:**

$$\min_{c,\alpha,\beta}\;\sum_{(b,t)\in\mathcal T_o}\big(\operatorname{wins}_{1,99}(\tilde y_{b,t})-c-\alpha_b-z_{b,t}^\top\beta\big)^2+\lambda\lVert\beta\rVert_2^2+\frac{\lambda}{\kappa^2}\lVert\alpha\rVert_2^2$$

- $\mathcal T_o$ is the set of rows with $t\le o$.
- $\kappa$ = `FE_BOOST` = 10, so the borough effects are nearly unpenalised. This is algebraically what the dummy up-weighting in `src/model.py` does.
- $\lambda$ is chosen inside each fold.
- **Recommended change:** choose $\lambda$ by *time-ordered* CV inside the fold (e.g. the last 2 training years as validation). `RidgeCV`'s default is efficient leave-one-out over rows, which mixes years. That is a mild temporal leak in hyperparameter selection only.

**Multi-step path (unchanged, recursive):**
- $\hat{\tilde y}_{b,o+h}$ is obtained by feeding $\hat{\tilde y}$ back into `y_rel_lag1/2` and `gap`.
- $\hat y_{b,o+h}=\operatorname{clip}_{\pm15}\big(\hat g^L_{o+h}+\hat{\tilde y}_{b,o+h}+\rho_h\tilde e_{b,o}\big)$. The last term is the spatial correction of §4.4, and is 0 if that is not adopted.
- Level: $\hat Y_{b,o+h}=Y_{b,o}\exp\big(\sum_{i\le h}\hat y_{b,o+i}/100\big)$.

**Baseline (unchanged):** $\hat{\tilde y}_{b,o+h}=\tilde y_{b,o}\,\delta^h$ with $\delta=0.5$. The layers below apply to it as well.

### 4.3 Features

**Tabular (15 declared in `src/features.py`, 13 actually used):**

| Group | Features |
|---|---|
| Momentum | `y_rel_lag1`, `y_rel_lag2`, `other_growth_lag1` |
| Mean reversion | `gap`, `log_price_to_rent` |
| Demographics | `dlog_population`, `share_20_39`, `net_migration_per_1k` |
| Safety | ~~`log_crime_per_1k`~~ |
| Economy | `dlog_median_earnings`, `covid` |
| Supply | ~~`completions_per_1k_3yr`~~, `log_affordability_ratio` |
| Policy | `oa_active`, `elizabeth_line` |

Every feature is lagged one year. Two declared features drop out under the current data:
- `crime_per_1k` is 55% NaN (filled from 2021 only).
- `completions_per_1k` is 100% NaN; `jobs_density` and `business_per_1k` are also empty.

`fit()` drops any feature with more than 30% NaN (`MAX_NAN`), so **the ridge actually runs on 13 features**. That leaves **2 free slots** under the 15-feature cap, so the Phase 3 volume feature needs no swap. The Safety group is empty in practice, so `contributions()` currently shows no Safety bar.

**New candidate (from P6):** lagged transaction-volume growth.

$$v_{b,t}=100\,\Delta\log V_{b,t-1}$$

- $V$ is the annual count of sales from the UK HPI sales-volume series for the local authority. It is only usable if the column is present in `data/raw` and **complete years only** are used, because the latest months of UK HPI volume are revised upward.
- It fits in one of the 2 free slots, so no feature is removed.
- Accept it only if walk-forward MAE improves in ≥ 4 of 6 origins for that target.

**Spatial (from P7):** not a ridge feature. It is the post-hoc additive term in §4.4, so it does not touch the cap.

**Text (from P4):** **none in the core model.** For the optional Phase 5 rules, see §5.

### 4.4 Spatial residual correction (P7, fixed)

1. **Out-of-fold residuals.** From `walk_forward` at $h=1$: $e_{b,o+1}=\tilde y_{b,o+1}-\hat{\tilde y}_{b,o+1}$, using a model trained on years ≤ o only. *Never* use in-sample residuals; that is P7's leak.

2. **Gate: Moran's I per year,** with row-standardised queen-contiguity weights $W$ from `london_boroughs.geojson`:
   $$I_t=\frac{n}{S_0}\frac{\sum_{i,j}w_{ij}e_{i,t}e_{j,t}}{\sum_i e_{i,t}^2},\qquad S_0=\sum_{i,j}w_{ij}$$
   The p-value comes from 999 random permutations. **Proceed only if** the median p-value across available years is < 0.05. Otherwise set $\rho_h\equiv0$ and stop.

3. **Leave-one-out spatial smoother.**
   - Default, contiguity lag: $\tilde e_{b,t}=\sum_{j\ne b}w_{bj}e_{j,t}$.
   - P7-faithful variant, ordinary kriging on borough centroids in EPSG:27700 metres. Use an exponential variogram $\gamma(d)=c_0+c_1(1-e^{-d/a})$, fitted by weighted least squares to the empirical semivariogram **pooled over training years** (one fit, 3 parameters). For target $b$, solve over the other 31 boroughs:
     $$\begin{bmatrix}\Gamma_{-b}&\mathbf 1\\\mathbf 1^\top&0\end{bmatrix}\begin{bmatrix}\lambda\\\mu\end{bmatrix}=\begin{bmatrix}\gamma_{-b,b}\\1\end{bmatrix},\qquad\tilde e_{b,t}=\lambda^\top e_{-b,t}$$
     With 32 points the variogram is fragile, so this is a variant to compare in the backtest, not the default.

4. **Carry-forward coefficient.** Fit $\rho_h=\operatorname{clip}_{[0,1]}\big(\arg\min_\rho\sum(e_{b,o+h}-\rho\,\tilde e_{b,o})^2\big)$ on earlier origins only. Apply $\rho_h\tilde e_{b,o}$ to the forecast.

5. **Acceptance:** walk-forward MAE improves, *and* Moran's I of the corrected out-of-fold residuals falls.

### 4.5 Uncertainty calibration (P3, adapted for time)

**Scale model (DLE-lite).** P3 used an XGB DLE; with our n, use a shrunk per-borough volatility instead. Over years ≤ o:

$$U_b=\sqrt{w_b\,\hat\sigma_b^2+(1-w_b)\,\bar\sigma^2},\qquad w_b=\frac{n_b}{n_b+\kappa_U},\;\kappa_U=5$$

- $\hat\sigma_b$ is the SD of borough $b$'s relative growth $\tilde y_{b,t}$, and $\bar\sigma$ is the pooled SD.
- **Optional DLE upgrade:** $\log(|e_{b,o,h}|+\epsilon)=\gamma_{0,h}+\gamma_1\log U_b+\gamma_2\log(1+|\hat{\tilde y}_{b,o+h}|)$, by OLS on earlier origins. Adopt it only if out-of-fold Spearman$(U,|e|)$ rises (P3's criterion).

**Decomposition, needed because the 32 boroughs in one origin share one London shock.** Cumulative h-year error:

$$E_{b,o,h}=\sum_{i=1}^{h}(y_{b,o+i}-\hat y_{b,o+i})=E^L_{o,h}+E^R_{b,o,h}$$

- **London part.** Parametric, because there are ≤ 6 origins, too few for a conformal quantile. Under the AR(1):
  $$\operatorname{Var}(E^L_{o,h})=\sigma_L^2\sum_{m=1}^{h}\Big(\frac{1-\phi^m}{1-\phi}\Big)^2$$
  This ignores parameter uncertainty, which is acceptable as a stated limitation. For rent, London history is ~10 years, so $\sigma_L$ is weakly estimated; inflate it by the heuristic Student-t factor $\sqrt{\nu/(\nu-2)}$, with $\nu=n_L-3$ residual degrees of freedom.

- **Relative part.** Normalised **signed** split-conformal per horizon:
  $$s_{b,o,h}=\frac{E^R_{b,o,h}}{U_b}$$
  Calibrate on all (b, o) with $o+h\le$ last observed year. With $n_h$ scores sorted ascending, and $\alpha=0.2$:
  $$q^-_h=s_{(\lfloor(n_h+1)\alpha/2\rfloor)},\qquad q^+_h=s_{(\lceil(n_h+1)(1-\alpha/2)\rceil)}$$
  This is the finite-sample-corrected rank, which P3 omits. If an index falls outside $[1,n_h]$, there are too few scores for that horizon; fall back to $h-1$ widened by $\sqrt{h/(h-1)}$.

- **Recency weighting (optional).** Weight scores by $\omega_o=\eta^{\,o_{\max}-o}$ (e.g. $\eta=0.8$) and use the weighted quantile. Under drift this trades the (already void) exchangeability guarantee for responsiveness.

**Combining the two parts (Monte Carlo, no normality on the relative part):**
- Draw $E^L\sim\mathcal N(0,\operatorname{Var}(E^L_{o,h}))$.
- Draw $s$ uniformly from the calibration scores $\{s_{b,o,h}\}$; set $E^R=s\,U_b$.
- Using $S=10{,}000$ draws with a fixed seed, the cumulative 80% band for borough $b$ is
  $$[\hat C_{b,h}+Q_{0.1}(E^L+E^R),\;\hat C_{b,h}+Q_{0.9}(E^L+E^R)]$$
  where $\hat C_{b,h}=\sum_{i\le h}\hat y_{b,o+i}$.
- Level band: $Y_{b,o}\exp(\cdot/100)$.
- The annual-growth band (`lo80/hi80`) uses the same recipe on per-year (non-cumulative) errors.
- Enforce non-decreasing width in $h$ (existing `np.maximum.accumulate` rule).

This also fixes a current-code issue. `_assemble` builds level bands by **summing per-year 10%/90% quantiles**. That is not the quantile of the sum, and it is calibrated on only 1–2 origins at $h=5$. The bands are also identical for all boroughs, which is what P3's normalisation corrects.

**Simpler Phase 1 fallback** (if the decomposition is too much before the demo): calibrate the existing quantiles **directly on cumulative errors** $E_{b,o,h}$, with the finite-sample rank above and normalised by $U_b$. One function, no Monte Carlo.

**Evaluation (P3 trio, made proper):**
- Hold out the last origin. Calibrate on earlier origins and evaluate on it; repeat for each origin with ≥ 2 earlier ones.
- Report per $h$:
  - **coverage** $\frac1n\sum\mathbb 1\{l\le y\le u\}$, with target 0.80, accepted range [0.70, 0.90]
  - **mean width** (our "AVMU": mean half-width as % of the level)
  - **interval score** (Gneiting & Raftery 2007): $IS=(u-l)+\frac{2}{\alpha}(l-y)\mathbb 1\{y<l\}+\frac{2}{\alpha}(y-u)\mathbb 1\{y>u\}$
  - **Spearman**$(U_b,|E_{b,o,h}|)$
- Accept a new calibration only if its interval score is ≤ the current method's at every $h$, with coverage in range.

### 4.6 Explainability and elasticity outputs

**(a) Shapley attribution (P1, P2), exact for the linear part.** For ridge with interventional SHAP and the training-mean baseline:

$$\varphi_{b,j}=\beta^z_j\,z_{b,j}=\beta_j\,(x_{b,j}-\mu_j)$$

By efficiency (P1's "efficiency" property):

$$\hat y_{b,o+1}=\underbrace{\hat g^L_{o+1}}_{\text{"London trend"}}+\underbrace{c+\alpha_b}_{\text{"Borough effect"}}+\sum_j\varphi_{b,j}+\underbrace{\rho_1\tilde e_{b,o}}_{\text{"Neighbours"}}$$

This is before the ±15 clip. Report the clip as its own row if it binds.

- Group attributions $\Phi_{b,G}=\sum_{j\in G}\varphi_{b,j}$ use the existing `GROUPS`. This is valid by additivity.
- **What changes vs today:** add "London trend" and "Neighbours" rows, so the bars **sum to the h=1 forecast**. Today they sum to the relative part only. The contract stays `CONTRIB_COLS`; these are just new `group` values.
- **Caveats to show in the UI:**
  - Interventional SHAP ignores feature correlation (e.g. gap vs log price-to-rent).
  - Attributions are associations, not causes (P1's own Limitations).
  - For `baseline` (rent), the attribution is trivially 100% momentum ($\tilde y_{b,o}\delta$). Say so rather than show empty bars.
  - If a nonlinear model is ever adopted, use TreeSHAP with the same groups.

**(b) Elasticities per horizon (P6, put in log-log form).** For each borough $b$, feature $j$ and horizon $h$, take the sensitivity of the *forecast level* to the origin-year input, using central finite differences through the full recursive path. That way feedback through lags and `gap` is included.

$$\eta_{b,j,h}=\frac{\partial\log\hat Y_{b,o+h}}{\partial\,\xi_{b,j}}\approx\frac{\hat C_{b,h}(\xi_j+\delta)-\hat C_{b,h}(\xi_j-\delta)}{100\cdot2\delta}$$

The perturbation $\xi_j$ depends on the feature type:
- for log-level features (`log_crime_per_1k`, `log_affordability_ratio`, `log_price_to_rent`), $\xi_j=\log x_j$ and $\delta=0.01$. This gives a true elasticity, % change in the h-year-ahead level per 1% change in $x$.
- for growth features ($v$, `dlog_population`, `dlog_median_earnings`), $\xi_j$ is the growth rate in pp and $\delta=1$ pp. This gives a semi-elasticity, % change in the level per +1 pp of input growth.
- binary policy switches are not differentiated. Report the discrete effect $\hat C(1)-\hat C(0)$.

Closed form for checking at $h=1$ in the linear model: $\eta_{b,j,1}=\beta_j/100$ for log features, independent of $b$. This is a unit test. Unlike P6's Eq. 3.11, there is no $\epsilon$ and no sign blow-up when growth is near 0.

**Aggregation (as P6, plus the stability check P6 lacks):** for each $(j,h)$:
- median, IQR, and positive share $\frac1{32}\sum_b\mathbb 1(\eta_{b,j,h}>0)$
- the **range across the walk-forward refits** (one model per origin), as a stability band. If the sign flips across refits, label the result "unstable".

The headline UI quantity is the volume→price elasticity by horizon, $\eta_{\cdot,v,h}$ for h = 1..5. P6 found its sign turning negative at 12 months in Australia. **Label: "model sensitivity, not a causal effect."**

### 4.7 Validation protocol (applies to every phase)

1. **Expanding-window walk-forward only**, using origins 2019–2024 as in `walk_forward`. No random splits anywhere. Standardisation, $\lambda$, $U_b$, $\rho_h$ and conformal scores are all estimated from data before the origin.
2. **Baselines always reported:** decayed persistence (current `baseline`) and zero relative growth (London path only).
3. **Accuracy:** MAE and RMSE by $h$, plus folds won. A Diebold–Mariano comparison across origins is allowed but must be labelled indicative: n ≤ 6 origins, and the boroughs within an origin are dependent.
4. **No outcome-based filtering** (lessons from P1, P3 and P4). Winsorising $y$ inside the training fold is allowed, as now. Test rows are never dropped.
5. The COVID years stay in with the `covid` dummy, and forecasts set `covid = 0` (existing rule). Report metrics both with and without origins whose targets fall in 2020–21.

---

## 5. Integration with fix-london-data

### 5.1 What the repo actually has

- **Unit:** borough × year. 32 boroughs (`E09000002`–`E09000033`; City of London excluded), years 2015–2025, so about 10 annual points per borough.
- **Not available:** individual sales, listing text, or point coordinates. The only geometry is the borough polygons in `data/london_boroughs.geojson`; centroids and contiguity can be derived from them offline.
- **Panel (`PANEL_COLS`):**
  - present: rents, prices and their growth, population, `share_20_39`, net migration, median earnings, affordability ratio, `oa_active`, `elizabeth_line`, `covid`
  - partial: `crime_per_1k`, 45% filled
  - empty: `jobs_density`, `business_per_1k`, `completions_per_1k`
- **London aggregate (`LONDON_COLS`):** year, `rent_growth`, `price_growth`, `bank_rate`.
- **Model selection** (`scripts/build_forecast.py`): a model ships only if it beats the incumbent's walk-forward MAE *and* wins at least 2/3 of folds. Currently price ships ridge (2.98 vs 3.09 pp, 5/6 folds) and rent ships baseline (ridge 5.50 vs 5.41, 2/6).

### 5.2 Which audited ideas survive at borough × year

| Idea (paper) | Survives? | How it enters |
|---|---|---|
| Normalised split-conformal bands (P3) | **Yes, Phase 1** | Calibrated on `walk_forward` residuals (borough × origin × h), with a per-borough scale |
| P3's XGB loss model, bootstrap and QR estimators, meta-estimators | No | Too few rows. Replaced by the shrunk borough volatility $U_b$ |
| Additive SHAP attribution (P1, P2) | **Yes, Phase 2** | Exact for ridge ($\beta^z z$); grouped by the existing `GROUPS` |
| Stacking (P2, P3) | No | Gain is within noise even at n = 123k |
| Property-level hedonic attributes (P1, P2, P4) | No | No property rows exist. Their borough-level analogue *is* the panel (earnings, affordability, demographics) |
| Comparable-sales / kNN (P2) | Only as a spatial idea | Becomes the neighbour-residual lag of Phase 4 |
| Kriged residual correction (P7) | **Yes, as a borough aggregate, Phase 4** | Out-of-fold borough residuals; contiguity from the polygons (default) or kriging on polygon centroids (variant) |
| Elasticity diagnostic (P6) | **Yes, Phase 2b** | Finite differences through `_roll` |
| Lagged transaction volume (P6) | **Yes, as a borough aggregate, Phase 3** | UK HPI sales volume per local authority. Needs a new panel column |
| KAN / deep sequence models (P6) | No | About 10⁶ windows needed; we have 352 rows |
| LLM text features (P4) | **Future phase only (Phase 5)** | Borough-level dated policy indicators from public documents, cached offline |
| LLM as valuer or interval generator (P5) | No | Badly miscalibrated intervals; would need network at runtime |

### 5.3 Component → file and function map

| Spec | Component | File | Function | Change |
|---|---|---|---|---|
| §4.2 | London AR(1) path | `src/model.py` | `_london_path` | Unchanged |
| §4.2 | Ridge + borough fixed effects | `src/model.py` | `fit`, `RelModel.predict_rows`, `_roll` | Unchanged. *Later:* time-ordered CV for alpha inside `fit` |
| §4.2 | Baseline | `src/model.py` | `baseline_forecast`, `_roll(model=None)` | Unchanged |
| §4.3 | Features | `src/features.py` | `build_features` | Unchanged in Phases 1–2. Phase 3 adds `dlog_volume_lag1` (plus a `PANEL_COLS` column in `src/schema.py` and its build in `scripts/build_panel.py`) |
| §4.5 | Borough scale $U_b$ | `src/model.py` | **new** `borough_scale(feats, origin, kappa=5.0) -> dict[str, float]` | New |
| §4.5 | Conformal quantiles (annual and cumulative) | `src/model.py` | **new** `conformal_quantiles(resid_df, scales=None, alpha=0.2, cumulative=False) -> {h: (q_lo, q_hi)}` | New. Replaces the `residual_quantiles(...)` calls in `build_forecast.py`. `residual_quantiles` stays for backward compatibility |
| §4.5 | Band assembly | `src/model.py` | `_assemble`, `forecast`, `baseline_forecast` | New **optional** keyword arguments `cum_q=None, scale=None`. With both `None`, output is the same as today |
| §4.5 | Band evaluation | `src/model.py` | **new** `band_backtest(resid_df, scales, alpha=0.2) -> dict` | New. Results go into `data/backtest.json` under new keys |
| §4.6a | SHAP summing to the h=1 forecast | `src/model.py` | `contributions(model, feats, gss_code, london=None)` and **new** `baseline_contributions(feats, london, target, gss_code)` | Optional argument plus one new function. Adds group strings `"London trend"` (and `"Clip"` when the ±15 clip binds). `contrib_fig` already plots any group string |
| §4.6b | Elasticities | `src/model.py` | **new** `elasticities(model, feats, panel, london, target, origin)` | New. Writes `data/elasticity.parquet`; needs an `app.py` panel |
| §4.4 | Spatial residual | **new** `src/spatial.py`, plus `src/model.py` `_roll` | `contiguity(geojson)`, `morans_i(e, W)`, `neighbour_lag(e, W)`; `_roll(..., spatial=None)` | New. Competes as `walk_forward(model="ridge_spatial")` |
| §4.7 | Selection rule | `scripts/build_forecast.py` | `build_target` | Unchanged rule. New *point* models (Phases 3–4) enter as new `model="..."` options in `walk_forward` and must clear the same "beat MAE and win ≥ 2/3 of folds" bar. The band and attribution layers (Phases 1–2) wrap whichever model wins, so they are not competing models |

### 5.4 Phase 1 as a drop-in (about 1 hour)

Only the two files below change. `schema.py`, `features.py`, `app.py` and the parquet schemas are untouched.

**`src/model.py`: add three functions and extend one.**

```text
borough_scale(feats, origin, kappa=5.0) -> {gss_code: U_b}
    rows = feats[(feats.year <= origin) & feats.y_rel.notna()]
    sd_b = rows.groupby("gss_code").y_rel.std();  n_b = rows.groupby("gss_code").size()
    sd_bar = rows.y_rel.std();  w = n_b / (n_b + kappa)
    U = sqrt(w*sd_b**2 + (1-w)*sd_bar**2)      # NaN sd_b (n_b < 2) -> sd_bar
    return (U / U.mean()).to_dict()             # mean 1, so unscaled quantiles keep their units

conformal_quantiles(resid_df, scales=None, alpha=0.2, cumulative=False) -> {h: (q_lo, q_hi)}
    r = resid_df.sort_values(["origin", "gss_code", "h"])
    if cumulative:
        keep rows where h == 1 + position within (origin, gss_code)   # contiguous h only
        r.resid = r.groupby(["origin", "gss_code"]).resid.cumsum()
    u = 1 if scales is None else r.apply(lambda x: scales[x.origin][x.gss_code])  # U from data <= origin
    s = r.resid / u
    per h: n = len(s_h); sorted s_h
           k_lo = max(1, floor((n+1)*alpha/2)); k_hi = min(n, ceil((n+1)*(1-alpha/2)))
           (q_lo, q_hi) = (s_h[k_lo-1], s_h[k_hi-1])
    fallback: if some h has no rows, use h-1 widened by sqrt(h/(h-1))

band_backtest(resid_df, scales, alpha=0.2) -> {"coverage80": {h: c}, "interval_score": {h: s}, "width": {h: w}}
    for each origin o* with >= 2 earlier origins: calibrate on origins < o*, evaluate on o*.
    Run once with scales (new) and once with scales=None (today's method) and report both.
    With truth only to 2025, h=4 and h=5 have too few origins to hold one out; report them as "n/a"
    and gate on h=1..3 only.
```

`_assemble(paths, panel, target, resid_q, cum_q=None, scale=None)`:
- **Annual bands:** `lo80 = growth + q_lo[h]·U_b` and `hi80 = growth + q_hi[h]·U_b`, with $U_b$ = 1 when `scale` is None.
- **Width rule:** keep the non-decreasing-width rule, now applied **per borough**.
- **Level bands:**
  - if `cum_q` is given: `level_lo80 = base·exp((cumgrowth + cq_lo[h]·U_b)/100)`, and `level_hi80` likewise
  - otherwise: today's running sum of per-year quantiles

`forecast(...)` and `baseline_forecast(...)` gain `cum_q=None, scale=None` and pass them through to `_assemble`.

**`scripts/build_forecast.py`, in `build_target`, after choosing `r = ridge if use_ridge else base`:**

```text
origins = sorted(r.origin.unique())
scales  = {o: borough_scale(feats, o) for o in origins}
q, cq   = conformal_quantiles(r, scales), conformal_quantiles(r, scales, cumulative=True)
fc      = forecast(model, ..., q, cum_q=cq, scale=borough_scale(feats, int(panel.year.max())))
          # baseline_forecast(...) gets the same new arguments
stats["bands"] = band_backtest(r, scales)
```

The bands-gate is applied right here: if new coverage at any $h$ falls outside [0.70, 0.90], or the new interval score is worse than `scales=None` at any $h$, pass `scales=None` and `cum_q=None`. That reproduces today's bands, so the gate cannot make the shipped output worse.

**Tests (`tests/test_model.py`; synthetic fixture only):**
1. `forecast(..., cum_q=None, scale=None)` equals the current output exactly. This is the regression guard.
2. Two boroughs with $U$ = 0.5 and 2.0 get h=1 band widths in ratio 4.
3. Widths are non-decreasing in $h$ for every borough.
4. `conformal_quantiles` on `resid = arange(1, 100)` with α = 0.2 returns ranks 10 and 90 exactly.
5. `borough_scale(feats, o)` changes when you append a row with year `o + 1`.

Rough budget: about 70 lines of code and 5 tests.

What Phase 1 deliberately leaves out (it becomes Phase 1b): the London/relative error split with a parametric AR(1) London variance and the Monte Carlo combination (§4.5). That fixes the shared-shock problem, but it touches `_london_path` and is not a 1-hour change.

---

## 6. Phased implementation plan (no code edited yet)

The owning session implements this; this session edited no code. Every phase is test-first and has a measurable gate. If a gate fails, that phase is dropped and the app keeps the current behaviour.

| Phase | What | Files (owner edits) | Tests first | Gate to keep it |
|---|---|---|---|---|
| **0: Freeze** | Record the current walk-forward MAE, coverage, width and interval score per target and $h$ as `data/backtest_v0.json` | `scripts/build_forecast.py` (report only) | — | — |
| **1a: Calibration (P3), ~1 h** | Drop-in exactly as in §5.4: `borough_scale`, `conformal_quantiles` (annual and cumulative), `band_backtest`, plus optional `cum_q`/`scale` arguments | `src/model.py`, `scripts/build_forecast.py` | The 5 tests in §5.4 | Interval score ≤ today's at every $h$, and held-out coverage in [0.70, 0.90]. Otherwise fall back automatically to today's bands |
| **1b: Shared-shock fix** | London/relative error split, parametric AR(1) London variance, Monte Carlo combination (§4.5) | `src/model.py` (`_london_path` returns $\phi$ and $\sigma_L$; `_assemble`) | Coverage on a synthetic AR(1) panel is 0.80 ± 0.05; fixed seed gives identical bands | Same as 1a, compared against 1a |
| **2: Attribution (P1, P2), ~45 min** | `contributions(..., london=None)` adds a `"London trend"` row ($\hat g^L_{o+1}$) and folds the intercept into `"Borough effect"` ($c+\alpha_b$), so the bars sum to the h=1 forecast. New `baseline_contributions` gives rent (baseline) a Momentum + London trend breakdown instead of the "no contributions" caption | `src/model.py`, `scripts/build_forecast.py` (call `baseline_contributions` in the baseline branch) | Efficiency: the sum of the contribution column equals the h=1 `growth` to 1e-9 when the clip does not bind; with `london=None` the output is the same as today | Tests passing |
| **2b: Elasticities (P6)** | Finite-difference elasticities by horizon: median, IQR, positive share, and range across refits | `src/model.py` (new `elasticities`), `scripts/build_forecast.py`, new `data/elasticity.parquet`, `app.py` panel | Finite-difference $\eta$ at h=1 equals $\beta_j/100$ to 1e-6 | Tests passing |
| **3: Volume feature (P6)** | Add $v_{b,t}$ (UK HPI sales volume, complete years). It uses one of the 2 free slots; ship it as `walk_forward(model="ridge_vol")` under the existing selection rule | `scripts/build_panel.py`, `src/features.py`, `src/schema.py` (`PANEL_COLS` + 1, so the schema owner must agree) | No-lookahead test: feature at $t$ unchanged when year-$t$ data is deleted; panel has 32 non-null boroughs | Walk-forward MAE better in ≥ 4/6 origins for that target |
| **4: Spatial residual (P7)** | Moran's-I gate, contiguity lag (default) and kriging (variant), $\rho_h$ from earlier origins | new `src/spatial.py`, `src/model.py` (`_roll` adds $\rho_h\tilde e$) | Out-of-fold only: $\rho_h$ at origin $o$ uses no residual dated after $o$; $\rho_h\in[0,1]$; gate returns 0 when residuals are shuffled | Moran gate passes, *and* MAE improves, *and* the residual Moran's I falls |
| **5: Optional, post-hackathon (P4)** | Offline LLM extraction of borough-level, dated *policy/regeneration* indicators from public plan documents. This would extend `oa_active` / `elizabeth_line`; it is not for prediction | new `scripts/extract_policy_llm.py`; outputs are cached CSVs, so no runtime network | Hand-label ≥ 50 documents; per-feature accuracy reported; feature dated by publication, never after $t-1$ | Agreement ≥ 0.8 with labels, *and* the Phase-3-style MAE gate |

**Explicitly not planned:** stacking or meta-learners (P2, P3); KAN or other deep models (P6); LLM price or interval generation (P5); random-split evaluation (P1–P5).

**Order and deadline.** The phases are numbered by value per unit of risk. If the owning session has time before 7:30pm, **Phase 1a** (about 1 hour, self-gating) is the candidate, then **Phase 2** (about 45 min). Both are backward compatible: with the new arguments left at their defaults, the output equals today's. Everything else is after the deadline.

**Risks to watch:**
- **Phase 1:** at $h=5$ there are only 2 origins of truth. Report that $n_h$ next to each band, and do not over-trust the 5-year band.
- **Phase 3:** UK HPI volume for the last year is incomplete. Using it would quietly leak a revision pattern.
- **Phase 4:** 32 centroids are too few for a stable variogram. That is why the contiguity lag is the default.
- **All phases:** `RidgeCV` row-wise leave-one-out (§4.2) is a known minor leak in $\lambda$ selection. Fix it in Phase 1 if convenient.

---

## 7. Sources

- Tchuente, D. (2026). Real Estate Automated Valuation Model with Explainable Artificial Intelligence Based on Shapley Values. *JREFE* 72, 567–605. https://link.springer.com/article/10.1007/s11146-024-09998-9
- Bjørgve, E., Oust, A., Pollestad, A. J., Sandnes, C., Sønstebø, O. J. (2026). Comparing Housing Valuation Techniques and Stacked Generalization: Exploiting Explainable AI. *JREFE* 72(3), 640–665. https://doi.org/10.1007/s11146-025-10030-x (OA PDF: https://d-nb.info/1382894007/34)
- Pollestad, A. J., Næss, A. B., Oust, A. (2026). Towards a Better Uncertainty Quantification in Automated Valuation Models. *JREFE* 72(3), 530–566. https://doi.org/10.1007/s11146-024-10002-7 (OA PDF: https://d-nb.info/1353474739/34; SSRN 4706470)
- Faxvaag, H., Aarsnes, U. J. F., Oust, A. (2026). Incorporating Large Language Models in Automated Real Estate Valuation. *J. Real Estate Research* 48(3), 454–479. https://www.tandfonline.com/doi/full/10.1080/08965803.2025.2587313
- Geerts, M., Reusens, M., Baesens, B., vanden Broucke, S., De Weerdt, J. (2025). On the Performance of LLMs for Real Estate Appraisal. ECML-PKDD 2025. https://arxiv.org/abs/2506.11812
- Le, D. et al. (2026). From prediction to explanation for price–volume dynamics in real estate market. *Interface Focus* 16. https://doi.org/10.1098/rsfs.2025.0069 (https://pmc.ncbi.nlm.nih.gov/articles/PMC13692774/)
- Cellmer, R., Kobylińska, K. (2025). Housing Price Prediction – Machine Learning and Geostatistical Methods. *REMV* 33(1), 1–10. https://doi.org/10.2478/remav-2025-0001
- Methods referenced in §4 (standard, not from the seven papers): split-conformal finite-sample rank (Angelopoulos & Bates, 2022, which P3 also cites); interval score (Gneiting & Raftery, 2007, which P3 cites for scoring rules); Moran's I with a permutation test.
