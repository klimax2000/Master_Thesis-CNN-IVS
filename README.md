# Predicting Financial Market Volatility Using Convolutional Neural Networks (CNN)

## Abstract
I forecast the full S&P 500 index implied volatility surface one-day-ahead on a fixed delta–maturity grid, comparing a vectorized Heterogenous Autoregressive Model (HAR) baseline, a shallow Convolutional neural Network (CNN), and a lightweight U-Net (CNN2). Static and dynamic evaluations for a fixed split- and rolling windows of 250 and 1,000 days with horizons 1, 5, 20 days is conducted. Seven missing value imputation strategies across MSE, MAE, QLIKE, R2 are compared. HAR remains strongest in- and out-of-sample evaluation. CNN2 indicating superior calibration during volatile regimes. Performance is flatter across horizons than across architectures and window size. Global median imputation ranks first followed by zero filling and global mean ranking least favorbale. Occlusion saliency shows both CNNs focus on coherent maturity bands on the OTM put wing and CNN2 relies on long-dated near-the-money structure.

---

## Quick Project Overview

The task of my master thesis was to predict volatility with CNNs. To do so, we first need a time series of implied volatility surfaces that provides suitable input for image-based models. Therefore we create daily images from the implied volatility surface, which the CNNs can later be trained, validated, and tested on (see Sections 3 and 3.1 for the data description and preprocessing pipeline).

After we completed the preprocessing steps to obtain our time series, we need to make some assumptions about a suitable architecture for the CNNs. Machine learning is interesting and can perform tasks which linear models are incapable to do. To put the results of the CNNs into perspective, we need an architecture which is able to perform the same forecasting task but is also designed in such a way that it can be treated as a fair linear benchmark. Therefore, we compare a shallow CNN, a simplified U-Net–style CNN2, and a vectorized HAR model as our linear baseline (see Sections 4.1–4.3 for model architectures and Section 5.3 for the common training configuration). The static and dynamic evaluation setups are described in Sections 5.1 and 5.2.

When we get our results we need to check if there are preprocessing choices which heavily influence them (i.e. how do we treat NaN “Not a Number”, also referred to as missing values). We cannot leave them empty only because we do not have enough data for a specific region on the volatility surface. These regions need to be consistently filled. Several different treatment strategies exist. Therefore we compare different NaN treatment strategies and evaluate their impact on our performance metrics (see Section 3.1 for the construction of the surface tensors and Section 6.2 for the detailed NaN treatment comparison).

Additionally, we need to explain our model results. However, in contrast to linear models, which take a small set of hand-crafted explanatory variables (features) as inputs to forecast the surface, CNNs are designed to learn their own internal feature representations directly from the input images of the volatility surface. This sounds very convenient at first, because it allows the network to capture complex non-linear relationships in the data without manual feature engineering. But this flexibility comes with an obvious problem: how do we know which regions or features of the image the CNN relied on most for its prediction? For a linear model, this question is relatively easy to answer: we can inspect the estimated coefficients and their associated t-statistics or p-values to assess which input features are most important. For CNNs, by contrast, the mapping from inputs to predictions is non-linear and distributed across many layers, so we have to rely on approximate interpretability methods. In this thesis, we use occlusion-based saliency maps to identify which parts of the volatility surface are most influential for the CNN’s forecasts (see Section 6.3 for the saliency analysis and Section 7.3 for a discussion of its limitations).


## Introductory Resources  
If you are new to some of the key concepts used in this project, I posted here some very helpful videos to get you started:

<table>
  <tr>
    <td>
      <a href="https://www.youtube.com/watch?v=oGpzWAlP5p0&t=1105s" target="_blank">
        <img src="https://img.youtube.com/vi/oGpzWAlP5p0/hqdefault.jpg" width="200"><br/>
        For beginners (long more detailed introduction)
      </a>
    </td>
    <td>
      <a href="https://youtu.be/KuXjwB4LzSA?si=ljqCBiKg6mXj2KVD" target="_blank">
        <img src="https://img.youtube.com/vi/KuXjwB4LzSA/hqdefault.jpg" width="200"><br/>
        The simple math behind CNNs (short introduction)
      </a>
    </td>
    <td>
      <a href="https://www.youtube.com/watch?v=py5byOOHZM8" target="_blank">
        <img src="https://img.youtube.com/vi/py5byOOHZM8/hqdefault.jpg" width="200"><br/>
        For beginners (short high-level introduction)
      </a>
    </td>
    <td>
      <a href="https://www.youtube.com/watch?v=A5w-dEgIU1M" target="_blank">
        <img src="https://img.youtube.com/vi/A5w-dEgIU1M/hqdefault.jpg" width="200"><br/>
        Black-Scholes-Merton
      </a>
    </td>
  </tr>

  <tr>
    <td>"MIT 6.S191: Convolutional Neural Networks"</td>
    <td>"But what is a convolution?"</td>
    <td>"CNN: Convolutional Neural Networks erklärt - Computerphile"</td>
    <td>"The Trillion Dollar Equation"</td>
  </tr>
  <tr>
    <td>Channel: Alexander Amini</td>
    <td>Channel: 3Blue1Brown</td>
    <td>Channel: Computerphile</td>
    <td>Channel: Veritasium</td>
  </tr>
  <tr>
    <td>Date: 17.03.2025</td>
    <td>Date: 18.11.2022</td>
    <td>Date: 20.05.2016</td>
    <td>Date: 27.02.2024</td>
  </tr>
</table>

Important References for the beginning:
* **Corsi (2009)** – *A simple approximate long-memory model of realized volatility.*
* **Ronneberger et al. (2015)** – *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
* **Kelly et al. (2023)** – *Deep Learning from Implied Volatility Surfaces, SFI WP 23-60.*

And a beautiful blog post on how the interpolation method applied in this paper works. 
- [“Visualizing Delaunay Triangulation” – Blog post by Ian Henry](https://ianthehenry.com/posts/delaunay/)


---

## 1 Introduction 
Volatility forecasting plays a central role in modern finance, influencing risk management, portfolio management decisions, and derivative pricing. Realized volatility captures ex-post return variation, while implied volatility reflects ex-ante market expectations—originally termed “relative volatility” by Black & Scholes (1973), later clarified by Christensen & Prabhala (1998), and often misunderstood even among practitioners (Goldstein & Taleb, 2007). Approaches to volatility span model-free methods with minimal structure (Britten-Jones & Neuberger, 2000) and model-based specifications such as Heston (1993), SABR (Hagan et al., 2002), or newer generative models like VolGAN (Vuletić & Cont, 2025). Parametric frameworks include GARCH (Bollerslev, 1986), HExp (Bollerslev & Todorov, 2018), and especially the HAR family—Corsi’s (2009) HAR, Patton’s (2015) SHAR, and the HARQ extension by Bollerslev, Patton & Quaedvlieg (2016)—which remains the dominant benchmark in recent reviews (Gunnarsson et al., 2024). Non-parametric models such as ANNs, LSTMs, Random Forests (Breiman, 2001), and CNNs increasingly challenge traditional models in forecasting realized and implied volatility (e.g., Gu et al., 2020; Zhang et al., 2024; Bucci, 2019; Yang, Xia & Ye, 2023; Medvedev & Wang, 2022). Work on full implied-volatility-surface (IVS) prediction is still scarce, often relying on PCA reductions (Fengler, Härdle & Villa, 2001), parametric surface fitting (Dufays, Jacobs & Rombouts, 2025), or computationally heavy generative models such as VolGAN (Vuletić & Cont, 2025), as well as hierarchical CNN architectures like HARNet (Reisenhofer, Bayer & Hautsch, 2022). In this study, we forecast the entire next-day IV surface of S&P 500 options on a delta–maturity grid by treating the IVS as a spatio temporal image and training both a simple two-block CNN and a simplified U-Net inspired by Ronneberger & Brox (2015). To ensure fair comparison, we include a strong vectorized HAR benchmark (88 pointwise HAR models per surface) and conduct a fully reproducible evaluation with fixed temporal splits, several NaN-treatment strategies, rolling-window setups, multiple performance metrics, and occlusion-based saliency maps. Results show that HAR remains exceptionally competitive in most settings, while the U-Net surpasses both HAR and the basic CNN in QLIKE within the one-year rolling-window setup. Non-linear models benefit substantially from larger training samples, whereas HAR shows limited additional gains. Missing-value handling has a pronounced impact—global median performs best overall, zero-fill provides a robust baseline, and global mean performs worst. Saliency analyses reveal that both CNN models exploit term-structure regularities and emphasize OTM puts, while the U-Net additionally leverages near-ATM calls at longer maturities, a region the simple CNN largely ignores.


### Summary Key Findings:
* **HAR remains extremely strong**, outperforming CNNs in the temporal split and full out-of-sample evaluation.
* **U-Net surpasses both HAR and the simple CNN in QLIKE** in the 1-year rolling-window setup.
* **Non-linear models improve significantly with larger samples**, while HAR shows limited gains due to its linear structure.
* **Missing-value handling matters**:
  * *Best overall*: **global median** (per surface)
  * *Worst*: global mean
  * *Robust baseline*: zero-fill
* **Model explainability**:
  * Both CNNs learn term-structure regularities and emphasize OTM puts.
  * U-Net uniquely uses near-ATM calls at long maturities, whereas the plain CNN treats this region neutrally.
    
## 2.1 Implied Volatility 

Implied volatility (IV) is a central concept in option pricing, representing the market’s expectation of future volatility. IV is not directly observable but must be inferred from market prices using numerical methods. There are two main approaches to constructing an implied volatility surface: the **strike-moneyness grid** and the **delta-moneyness grid**, each transforming the strike price differently on the vertical axis while using time to maturity as the horizontal axis.

**Strike-moneyness grid:**  
This method uses moneyness or log-moneyness—typically $K/S$ or $\log(K/S)$—as the horizontal axis, where $K$ denotes the strike price and $S$ the underlying asset price. Unlike the , the axis is not restricted to the interval $[-1, 1]$. This representation avoids model assumptions and is widely used in academic settings (Fengler, 2005; Cont & da Fonseca, 2002). However, quotes tend to cluster unevenly across moneyness, producing sparse regions for far in-the-money (ITM) or out-of-the-money (OTM) options. This often requires interpolation and may introduce artifacts that reflect properties of the grid rather than the underlying IV structure. Such inconsistencies in quote density across Put and Call options are documented in empirical data (Gatheral, 2004; Jones, 1998; Kelly et al., 2023).

**Delta-moneyness grid:**  
In contrast, the delta grid uses option delta—typically derived from the Black-Scholes-Merton model—as the x-axis. Empirical evidence shows that implied volatility tends to be smoother and more stable when plotted against delta, especially at standard reference levels such as 10%, 25%, and 50% (Gatheral, 2004; Kelly et al., 2023). Although both grids use the same underlying option data, the delta grid incorporates more economic structure: delta implicitly captures moneyness, interest rates, volatility, and time to maturity in a single metric, providing a more informative and stable representation of the IV surface.


### Figure 1 Example of an empty fixed Delta Grid

<p align="center">
  <img src="outputs\images\empty surface.png" 
       alt="Empty delta-moneyness grid as a base for the data preprocessing (image creation of the daily implied volatility surfaces)" width="100%"/>
</p>

**Notes:**  This fixed delta grid is empty (white) because no IV values are assigned yet. 

## 2.2 Modeling Implied Volatility

Let $C_t(K, T)$ and $P_t(K, T)$ denote the mid prices of European call and put options, respectively, at time $t$, with strike $K$ and time to maturity $T$ (in days). Assume that the underlying asset price is $S_t$, the risk-free interest rate is $r_t$, and the continuous dividend yield is $q_t$. Under the Black–Scholes framework, the price of a European call and put option is given by:

$$
C_t^{BS}(K, T, \sigma) = S_t e^{-q_t T} \Phi(d_1) - K e^{-r_t T} \Phi(d_2),
$$

$$
P_t^{BS}(K, T, \sigma) = K e^{-r_t T} \Phi(-d_2) - S_t e^{-q_t T} \Phi(-d_1),
$$

with

$$
d_1 = \frac{\log(S_t/K) + (r_t - q_t + \frac{\sigma^2}{2})T}{\sigma \sqrt{T}},
\qquad
d_2 = d_1 - \sigma \sqrt{T}.
$$

Here, $\Phi(\cdot)$ denotes the standard normal cumulative distribution function. The implied volatility $IV_t$ is defined implicitly as the value of $\sigma$ such that the model price matches the observed market price:

$$
C_t^{BS}(K, T, IV_t) = C_t^{\text{market}}(K, T),
\qquad
P_t^{BS}(K, T, IV_t) = P_t^{\text{market}}(K, T).
$$

For constructing the implied volatility surface, the option’s delta is computed using the derivative of the Black–Scholes price with respect to the underlying:

$$
\Delta_t(K,T) =
\begin{cases}
e^{-q_t T} \Phi(d_1), & \text{for calls}, \\
-e^{-q_t T} \Phi(-d_1), & \text{for puts}.
\end{cases}
$$

Note that $\Delta_t$ depends on the implied volatility $IV_t$ via $d_1$. Hence, the  used to construct implied volatility surfaces is a transformation of strike–maturity space that incorporates not only $S_t, K, T, r_t,$ and $q_t$, but also the prevailing implied volatility surface. Let $IV_t(\delta, \tau)$ denote the implied volatility of an option observed on trading day $t$, evaluated on a fixed grid of option deltas $\delta \in \Delta$ and maturities $\tau \in \mathcal{T}$. This forms the implied volatility surface:

$$
IV_t : (\delta, \tau) \mapsto IV_t(\delta, \tau),
\qquad
(\delta, \tau) \in \Delta \times \mathcal{T}.
$$

This surface serves as the input to the forecasting model. The objective is to predict the one-step-ahead implied volatility surface:

$$
y_{t+1} := IV_{t+1}(\delta, \tau).
$$

For our general model structure, define a generic model $\mathcal{M}$ mapping input features $X_t$ to the predicted surface $y_{t+1}$:

$$
\hat{y}_{t+1} = \mathcal{M}(X_t; \theta).
$$

Here, $\hat{y}_{t+1}$ is the model’s next-day prediction; $X_t$ is the set of input features (i.e., surface images at time $t$, such as $IV_t(\delta,\tau)$; and $\theta$ are the model parameters (e.g., regression coefficients or neural network weights). The general model estimation problem is:

$$
\hat{\theta} = \arg\min_{\theta} \mathcal{L}\left(y_{t+1}, \mathcal{M}(X_t; \theta)\right).
$$

where $\mathcal{L}(\cdot, \cdot)$ is a loss function (e.g., MSE), $\mathcal{M}(X_t; \theta)$ is your model’s prediction, and $\hat{\theta}$ are the estimated optimal parameters.

# 3 Data

This section describes the dataset used in this study, including its source, preprocessing steps, and the final sample used for training and testing the Convolutional Neural Network model. The data consist of **S&P 500 European index options** obtained from the **OptionMetrics** database, covering daily European Put and Call Options with their, Quote Prices, Strike, Index Level (S&P 500), the derived Implied Volatility Time-to-Maturity, Dividend Yield and the Risk-Free Rate for all trading days from **1996-12-20** to **2019-01-31**.

## Table 1  Descriptive Statistics of the S&P 500 Index Options Dataset

| Data                    | Mean    | Median  | [Min, Max]         | [Q25, Median, Q75]      |
|-------------------------|--------:|--------:|--------------------|-------------------------|
| Underlying              | 1748    | 1649    | [676, 2930]        | [1242, 1649, 2151]      |
| TTM (days)              | 189     | 84      | [1, 1415]          | [42, 84, 268]           |
| Strike                  | 1648.56 | 1525.00 | [475, 3800]        | [1175, 1525, 2075]      |
| Mid Price               | 28.41   | 11.85   | [0.05, 3120.50]    | [2.18, 11.85, 38.20]    |
| Interest Rate (%)       | 1.87    | 1.15    | [0.15, 7.61]       | [0.40, 1.15, 2.62]       |
| Dividend Yield (%)      | 1.97    | 2.01    | [1.04, 3.61]       | [1.87, 2.01, 2.12]       |
| Implied Volatility (%)  | 22.26   | 20.58   | [0, 1000]          | [15, 21, 27]            |

---

## Option Counts

| Option Type | Total      | ATM   | ITM | OTM       |
|-------------|-----------:|------:|----:|-----------:|
| Put         | 1,439,692  | 1,953 | 0   | 1,437,587  |
| Call        |   820,705  | 2,105 | 0   |   818,752  |
| **Total Rows** | **2,260,397** | — | — | — |

**Notes:** TTM is time to maturity in days, Q25/Q75 are the 25% and 75% quantiles and Mid is the average of bid and ask prices. The dataset is not included in this repository, as I do not have permission to share it.

## 3.1 Data Preprocessing

First, the implied volatility values are used to compute the Black-Scholes delta, which determines the option’s position on the . Second, the data is filtered based on three criteria: a minimum and maximum time to maturity (e.g., `16 < τ < 360` days), only OTM options, and a delta range of `[-0.5, 0.5]`. If the observed $(\delta, \tau)$ points do not lie on the predefined grid, linear interpolation is performed to construct a smooth implied volatility surface. It is very common in the literature to use OptionMetrics’s kernel smoothing algorithm (a modified Nadaraya–Watson estimator)(e.g Kelly et al., 2023), but linear interpolation via Delaunay triangulation is computationally more efficient and often equally or more accurate (Marinelli and d'Addona, 2017).

## Figure 2 Delaunay Triangulation Illustration

<p align="center">
  <img src="outputs/images/Before_Interpolation_Index1_fixedangel.png" width="100%" />
  <img src="outputs/images/Before_Interpolation_and DelaunayTriangulation_Index1_fixedangel.png" width="100%" />
</p>

***Note:*** Implied Volatility Surface before (top) and after (bottom) Delaunay triangulation.

Given observed points $(\delta_i, \tau_i, IV_i)$, interpolation inside a Delaunay triangle is performed using barycentric coordinates:

$$
\mathrm{IV}(\delta, \tau) = \sum_{j=1}^3 \lambda_j\, \mathrm{IV}_i
$$

If $(\delta, \tau)$ lies outside the convex hull, the result is `NaN` and later replaced by zero. The volatility surfaces are restacked for interpretation for typical characteristics e.g., term structure and volatility smile. Term structure refers to the relationship between implied volatility and time to maturity, showing how volatility expectations vary across different option expiration dates. For OTM put and call options, implied volatility typically exhibits a characteristic pattern: relatively low values for long maturities, peaking around [100,150] days, and then decreasing towards short maturities. A volatility smile describes the characteristic U-shaped pattern where both deep out-of-the-money (OTM) puts and calls exhibit higher implied volatility compared to at-the-money (ATM) options, with the smile often exhibiting a skew where OTM puts show particularly elevated implied volatilities. The tensors are restacked ATM, with OTM put options from δ[0.1,0.4], followed by OTM call options from δ[−0.4,−0.1].

## Figure 3 Restacking Illustration

<p align="center">
  <img src="outputs/images/Before_restacked_index1.png" width="100%"/>
  <img src="outputs/images/After_restacked_index1.png" width="100%"/>
</p>

***Note:*** Implied Volatility Surface before (top) and after (bottom) restacking.

After restacking, the delta range is trimmed to `[-0.4, 0.4]` and maturity to `[40, 250]`.  
All daily surfaces are then stored as 4-D tensors `[B, D, H, W]` analogous to grayscale images.

## Figure 4 Preprocessed Surface Example

<p align="center">
  <img src="outputs/images/ConvexHULLfixedangel_BIRD_sinarrows.png" width="100%"/>
  <img src="outputs/images/After_Interpolation_and_DelaunayTriangulation_Index1.png" width="100%"/>
</p>

***Note:*** Example of a preprocessed implied volatility surface.

The purple region at $(\delta = -0.4)$ and high `τ` marks an area outside the convex hull — interpolation is not possible there due to lack of data points.  
These regions become zeros, allowing the CNN to learn from both **complete** and **incomplete** volatility surfaces.

## 3.2 Market Regime Changes captured by Implied Volatility Surfaces

After constructing the implied volatility surfaces, we can visualize how major market events
are captured within each surface. Each surface is a snapshot in time of all market participants expectations about future volatility of the underlying. A sequence of implied volatility surfaces can tell the story of market sentiment over time. The following figures illustrate three different implied volatility dynamics around significant events ranging from the Lehman Brothers insolvency in 2008, over the 9/11 terror attacks to Germany’s victory of the 2014 FIFA World Cup in Brazil. This is not a in depth analysis, it shall give us a visual understanding of the IVS behavior.

### Figure 5 Implied Volatility Surfaces around Lehman Brothers' Insolvency

<div style="overflow-x: auto; padding: 8px 10px 10px; border: 0px solid #e5e7eb; border-radius: 12px; background: linear-gradient(180deg,#ffffff,#f8fafc); scrollbar-width: thin; scrollbar-color: #9ca3af #e5e7eb;">
  <table style="border-collapse: separate; border-spacing: 12px 6px; min-width: 1380px; width: max-content; margin: 0 auto; text-align: center;">
    <tr>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080915.png" alt="Implied volatility surface on 2008-09-15" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080916.png" alt="Implied volatility surface on 2008-09-16" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080917.png" alt="Implied volatility surface on 2008-09-17" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080918.png" alt="Implied volatility surface on 2008-09-18" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080919.png" alt="Implied volatility surface on 2008-09-19" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/iv_surface_20080922.png" alt="Implied volatility surface on 2008-09-22" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
    </tr>
    <tr>
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-15<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-16<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-17<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-18<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-19<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2008-09-22<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
    </tr>
  </table>
</div>

<p style="text-align: center; font-size: 12px; color: #6b7280; margin: 6px 0 0;"></p>

Across the sequence, the surfaces transition from a relatively stable, moderately upward-sloping term structure into a visibly stressed regime. Around 2008-09-15, the entire surface lifts sharply, with the short-maturity downside region darkening substantially, indicating a pronounced spike in near-term downside volatility. Before the shock, the surfaces appear smoother and flatter; immediately after the insolvency date, the skew deepens and the lower-delta region becomes markedly elevated. In the following days, some gradual easing occurs at longer maturities, yet short-dated downside volatilities remain persistently high. The overall visual impression is a sudden level shift, concentrated stress in the put wing, and only partial mean reversion thereafter.

### Figure 6 Implied Volatility Surfaces before and after the 9/11 Terrorist Attacks

<div style="overflow-x: auto; padding: 8px 10px 10px; border: 0px solid #e5e7eb; border-radius: 12px; background: linear-gradient(180deg,#ffffff,#f8fafc); scrollbar-width: thin; scrollbar-color: #9ca3af #e5e7eb;">
  <table style="border-collapse: separate; border-spacing: 12px 6px; min-width: 1980px; width: max-content; margin: 0 auto; text-align: center;">
    <tr>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010910.png" alt="Implied volatility surface on 2001-09-10" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010917.png" alt="Implied volatility surface on 2001-09-17" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010918.png" alt="Implied volatility surface on 2001-09-18" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010919.png" alt="Implied volatility surface on 2001-09-19" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010920.png" alt="Implied volatility surface on 2001-09-20" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010921.png" alt="Implied volatility surface on 2001-09-21" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
      <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <img src="outputs/911iv_surface_20010924.png" alt="Implied volatility surface on 2001-09-24" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
      </td>
    </tr>
    <tr>
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-10<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-17<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-18<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-19<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-20<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-21<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
      <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2001-09-24<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
    </tr>
  </table>
</div>

<p style="text-align: center; font-size: 12px; color: #6b7280; margin: 6px 0 0;"</p>

The pre-event surface (2001-09-10) is calm: relatively low levels, limited curvature, and a smooth structure across deltas and maturities. When trading resumes on 2001-09-17, the surface jumps abruptly upward, with the strongest intensification again appearing in short maturities and on the downside. Across 2001-09-18 to 2001-09-21, elevated volatility remains but begins to decompress: longer maturities lighten first, while short-dated downside volatilities stay dark and pronounced for several days. By 2001-09-24 onward, the surfaces visually relax back toward earlier shapes, with much of the spike dissipating and only residual elevation at the shortest tenors. The visual pattern therefore shows a sharp but temporary volatility shock that peaks early and fades relatively quickly.

### Figure 7 Implied Volatility Surfaces around Germany’s Victory of the 2014 FIFA World Cup
<div style="overflow-x: auto; padding: 8px 10px 10px; border: 0px solid #e5e7eb; border-radius: 12px; background: linear-gradient(180deg,#ffffff,#f8fafc); scrollbar-width: thin; scrollbar-color: #9ca3af #e5e7eb;"> <table style="border-collapse: separate; border-spacing: 12px 6px; min-width: 1380px; width: max-content; margin: 0 auto; text-align: center;"> <tr>
  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140708.png" alt="Implied volatility surface on 2014-07-08" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140709.png" alt="Implied volatility surface on 2014-07-09" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140710.png" alt="Implied volatility surface on 2014-07-10" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140711.png" alt="Implied volatility surface on 2014-07-11" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140714.png" alt="Implied volatility surface on 2014-07-14" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

  <td style="width: 220px; background: #f8f9fa; border: 1px solid #e5e7eb; border-radius: 0px; padding: 0px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
    <img src="outputs/WMiv_surface_20140715.png" alt="Implied volatility surface on 2014-07-15" style="width: 220px; height: 100%; object-fit: contain; display: block; margin: 0 auto;" />
  </td>

</tr>

<tr>
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-08<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-09<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-10<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-11<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-14<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
  <td style="font-weight: 700; color: #111827; padding: 4px 6px 0;">2014-07-15<br><span style="font-weight: 500; color: #6b7280; font-size: 12px;">
</tr>

</table> </div> <p style="text-align: center; font-size: 12px; color: #6b7280; margin: 6px 0 0;"></p>
The July 2014 surfaces are visually stable: low levels, smooth gradients, and only a mild skew. Across all dates, colors change minimally, indicating very small day-to-day variation. Short maturities slope gently upward into medium maturities, while the wings show only light curvature without strong stress. No sudden jumps, distortions, or asymmetries appear during the period. The overall impression is a tranquil volatility environment in which the surface shape and level remain almost unchanged, providing a clear contrast to the pronounced spikes and structural shifts visible in the Lehman and 9/11 sequences.

## 4 Models

### 4.1 U-Net Model

The U-Net architecture was originally developed for the segmentation of biological cell structures. 

<table>
  <tr>
    <td>
      <img 
        src="outputs/images/unetorig.png" 
        width="350"
      /><br/>
      Original U-Net architecture ( et al., 2015)
    </td>
    <td>
      <a href="https://www.youtube.com/watch?v=81AvQQnpG4Q" target="_blank">
        <img 
          src="https://img.youtube.com/vi/81AvQQnpG4Q/hqdefault.jpg" 
          width="350"
        /><br/> U-Net explained
      </a>
    </td>
  </tr>
  <tr>
    <td>Source: Ronneberger et al., “U-Net: Convolutional Networks for Biomedical Image Segmentation”</td>
    <td>Original project page: https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/
</td>
  </tr>
  </tr>
</table>

The same idea — learning structured two-dimensional representations — can be transferred to financial data. Technically, both problems involve learning local and global patterns on 2D grids, where spatial structure and neighborhood relationships carry essential information.

**Figure 8  U-Net Cell Segmentation**  

<p align="center">
  <img src="outputs/cell_segmentation20251118.GIF" 
       alt="Cell segmentation (U-Net)" width="100%"/>
</p>

Figure 8 shows how a U-Net in medical applications precisely detects and segments regions of an image — in this case, individual cells. The architecture learns high- and low-level features of structural patterns from 2D image data.


**Figure 9  Time Segment of our Implied Volatility Surface**  

<p align="center">
  <img src="outputs/iv_surfaces_v16_iv_tensor.gif" 
       alt="Implied volatility surface evolution" width="100%"/>
</p>

Figure 9, displays the temporal dynamics of implied volatility surfaces (delta–maturity grid), which shows visual similarities in terms of high level features s.a. surface geometries (anology cell borders. However for achieving these results, we can not just copy the original architecture and blindly apply it to our problem. Some little tweaks are necessary to utilize U-Nets full potential. 

First we can not cut of information we have a 1:1 relationship between input and output. Second we have a problem with our odd grid dimensions. If we do not give a temporarily column than we are not able to learn in the deep OTM regions with long maturities. Therfore we add a column which will be deleted before returning the final image and we end up with the following architecture. A lightweight encoder–decoder with skip connections:

1. **Encoder:** two levels, each with conv + ReLU + max-pool ($2\times2$).  
2. **Bottleneck:** deepest feature map ($32$ channels).  
3. **Decoder:** transposed conv + concatenation with corresponding encoder output.  
4. **Output:** $1\times1$ conv yields next-day $\widehat{\text{IV}}_{t+1}(\delta,\tau)$.

Skip connections preserve high-frequency smile/skew details. The encoder captures global term-structure dynamics. And the decoder fuses low-level features with high-level feature representations from the two upsampling stages. 

### Figure 10 Simplified U-Net Architecture (CNN2)
<p align="center">
  <img src="outputs/images/unet2impl.png" width="100%"/>

</p>

The original architecture can allow more downsampling and upsampling steps because whose image has a higher resolution and therefore more pooling operations followed by convolutions can be performed to learn better the edges of a cell. In our case it would be the curvature of the implied volatility surface over time. 


### 4.2 CNN Model
We use a Shallow convolutional network with two $3\times3$ conv-ReLU blocks and linear output activation as a low parameter benchmark. It preserves full spatial resolution (no pooling). The loss is the mean squared error (MSE) and the Adam optimizer with gradient clipping and early stopping is applied.

### Figure 11 Shallow Architecture (CNN)
<p align="center">
  <img src="outputs/images/cnn_arch1impl.png" width="100%"/>
</p>

### 4.3 HAR Baseline
The baseline model is the vectorized Heterogeneous Autoregressive Model HAR (Corsi 2009):

$$\text{IV}_{t+1} = \beta_0 + \beta_d\ \text{IV}_t^{(d)} + \beta_w\ \text{IV}_t^{(w)} + \beta_m\ \text{IV}_t^{(m)} + \varepsilon_t,$$

where daily, weekly, and monthly components are moving averages of prior implied volatilities. A 5-day moving average of daily implied volatility to approximate the **weekly** component:

$$
IV_t^{(w)} = \frac{1}{5} \sum_{j=1}^{5} IV_{t-j}^{(d)}
$$

A 22-day moving average to approximate the **monthly** component:

$$
IV_t^{(m)} = \frac{1}{22} \sum_{j=1}^{22} IV_{t-j}^{(d)}
$$

It provides a transparent linear benchmark with memory structure through the daily, weekly, and monthly handcrafted features. 

### 4.4 Tensor-based Evaluation Metric Computation

For this project the following four evaluation metrics are used: Mean Squared Error (MSE), Mean Absolute Error (MAE), Quasi-Maximum Likelihood (QLIKE), and the Coefficient of Determination ($R^2$). All four metrics are used in the literature, with MSE often ranking first because of its implementation simplicity (Gunnarsson et al., 2024). Together they provide a comprehensive assessment of our model’s predictive accuracy and robustness (Zhang et al., 2024; Christensen et al., 2021; Corsi, 2009; Patton & Sheppard, 2015).

The evaluation metrics are computed on tensors representing the entire implied-volatility surfaces over time. As explained above, each tensor has a batch size $B$, a channel size of the output $D$ (e.g., $D = 1$ because we always predict one fixed $H \times W$ implied-volatility surface from one lagged $H \times W$ surface, so our input channel size equals our output channel size), a height $H$ (e.g., eight delta points per maturity column), and a width $W$ (e.g., eleven time-to-maturity points per delta row). The pixel-wise (e.g., $IV(\delta, \tau)$) calculations handle the spatial nature of our volatility surfaces while providing scalar metrics that summarize prediction accuracy across all deltas.

For the MSE, each volatility surface point contributes equally to the final metric. It is a standard metric for regression models, where lower values indicate better model performance:

$$\mathrm{MSE} = \frac{1}{BHW} \sum_{b=1}^B \sum_{h=1}^H \sum_{w=1}^W \bigl(y_{b,h,w} - \hat{y}_{b,h,w}\bigr)^2.$$

In comparison, the MAE penalizes larger errors less strongly than the MSE. The interpretation of the MAE is the same as for the MSE: the lower the value, the better the model performance. It is intuitive to interpret as a stand-alone metric, but useful for robust reporting in our comparison to the overall assessment of each model’s performance:

$$\mathrm{MAE} = \frac{1}{BHW} \sum_{b=1}^B \sum_{h=1}^H \sum_{w=1}^W \bigl|y_{b,h,w} - \hat{y}_{b,h,w}\bigr|.$$

The QLIKE metric measures the accuracy of volatility forecasts by quantifying the discrepancy between predicted and actual values in a way that penalizes both over- and under-prediction. It is particularly relevant in volatility modeling because it reflects the likelihood-based loss for log-normal processes, making it sensitive to the relative error between predicted and realized volatility. Lower QLIKE values indicate forecasts that are closer to the observed values, with the metric being less sensitive to outliers than the MSE:

$$\mathrm{QLIKE} = \frac{1}{BHW} \sum_{b=1}^B \sum_{h=1}^H \sum_{w=1}^W \left( \frac{y_{b,h,w}}{\hat{y}_{b,h,w}} - \log \frac{y_{b,h,w}}{\hat{y}_{b,h,w}} - 1 \right).$$

Our last metric, $R^2$, represents the proportion of total error explained by the predictions. We first flatten the multi-dimensional tensor into a one-dimensional vector and compute the global mean $\bar{y}$ across all volatility surface points:

$$R^2 = 1 - \frac{\frac{1}{BHW}\sum_{b=1}^B \sum_{h=1}^H \sum_{w=1}^W \bigl(y_{b,h,w} - \hat{y}_{b,h,w} \bigr)^2}{\frac{1}{BHW}\sum_{b=1}^B\sum_{h=1}^H \sum_{w=1}^W\bigl( y_{b,h,w} - \bar{y} \bigr)^2}.$$

where $\bar{y} = \frac{1}{BHW} \sum_{b=1}^B \sum_{h=1}^H \sum_{w=1}^W y_{b,h,w}.$


## 5 Evaluation Setup

### 5.1 Static Evaluation

The dataset is split into training, validation, and testing sets using a temporal approach to ensure chronological integrity and avoid look-ahead bias during testing in the pseudo out of sample evaluation. The total dataset consists of 5,513 implied volatility surface pairs with dimensions Xₜ[5513, 1, 8, 11] and yₜ₊₁[5513, 1, 8, 11], representing input features and target variables respectively.

**Table 2 Data Split for Training, Validation, and Testing.**

| Dataset    | Pairs | Percentage | Start Date   | End Date     |
|------------|-------|------------|--------------|--------------|
| Training   | 3,088 | 56.0%      | 1996-12-20   | 2009-04-27   |
| Validation |   772 | 14.0%      | 2009-04-28   | 2012-06-12   |
| Testing    | 1,653 | 30.0%      | 2012-06-13   | 2019-01-30   |
| **Total**  | 5,513 | 100.0%     | —            | —            |

The static evaluation is used for in-sample performance assessment, providing a baseline for model comparison and for the NaN treatment comparison.

### 5.2 Dynamic Evaluation

The dynamic evaluation setup involves a rolling window approach which simulates production environments by continuously updating the model with new data. This allows for a more realistic assessment of the model’s performance over time, as it can adapt to changes in the underlying data distribution. This paper compares two rolling window set ups to contrast the strengths and weaknesses of the non-linear models. Therefore window sizes of 250 days (one year) and 1000 days (four years) are considered with a step size of one day and time horizons of 1 day, 5 days (1 week) and 20 days (1 month). The dynamic evaluation is used for out-of-sample performance assessment, providing insights into the model’s adaptability and robustness over time.

## 5.3 Implementation

We assess models in two complementary regimes. In the static setting, we construct 5,513 pairs of inputs and next-day targets from implied-volatility surfaces, each with shape (1 × 8 × 11). A chronological split assigns 56% of the pairs to training, 14% to validation, and 30% to a held-out test set, preserving time order to prevent look-ahead bias. For HAR in the static setup, three lagged implied-volatility features (daily, weekly, monthly) are computed pointwise for every (δ, τ) grid cell and used as regressors. Estimation is unified across CNN, CNN2, and the vectorized HAR baseline. The weights use Kaiming-uniform bounds of √6/n_in, mini-batches of 32 are optimized with Adam (learning rate 10⁻⁴, ε = 10⁻⁸, and decay rates of ρ₁ = 0.9 and ρ₂ = 0.999 are applied). The mean-squared error is the default loss while early stopping is used with patience 15 and a min-delta of 10⁻⁴ restores the best weights. Additionally the gradients are clipped at 1.0. For the CNN a single dropout layer with a default probability of 0.25 is placed after the second convolution’s ReLU activation and is randomly zeroing entire feature maps before the final output layer. For the CNN2 a single dropout layer with a default probability of 0.25 is placed after each convolution’s ReLU activation in both encoder stages, the bottleneck, and each decoder block. The dropout occurs throughout the network except for the transposed convolutions and final output layer. The HAR model uses ridge regression with a base penalty of 1 × 10⁻⁶ and allowing adaptive scaling between 1 × 10⁻⁸ and 1 × 10⁻³. During fitting, the model computes a data-dependent penalty which is clipped to the configured bounds. The penalty is not fixed but varies with sample size and therefore avoids over or under regularization for each 8 × 11 HAR models. Within training, 20% of the in-sample data serves as a validation set, and a ReduceLROnPlateau-scheduler halves the learning rate if validation loss stalls. After training the best model is fit and predicts on the temporally held-out test set and MSE, MAE, QLIKE, and R² are computed. Hyperparameter are fixed via configuration; no automated search or cross-validation is performed.

The dynamic setting mimics deployment with rolling windows of roughly one year (≈ 250 trading days) and four years (≈ 1,000 days) that slide forward one day at a time. For each window, an 80/20 split forms training and validation segments, and the model predicts horizons of 1, 5, and 20 days. Each window reinitializes the model and applies the same estimation routine as in static evaluation (Adam optimization, dropout, early stopping, gradient clipping, and Kaiming initialization), while HAR fits ridge solutions separately at each of the 8 × 11 grid points (e.g., 88 HAR models per IVS). The CNNs produce direct one-step-ahead forecasts by evaluating the network on successive inputs without feedback; HAR generates 88 pointwise predictions per surface for the horizon grid respectively. For each window the MSE, MAE, QLIKE, and R², and results are aggregated to evaluate robustness over time. Rolling-window runs reuse the same preset hyperparameter—no window-specific tuning is performed.

### Training Configuration
- **Epochs:** Maximum of 500 training iterations  
- **Batch Size:** 32 samples per batch  
- **Learning Rate:** 0.0001 with `ReduceLROnPlateau` scheduler  
- **Optimizer:** Adam (default parameters)  
- **Early Stopping:** Patience = 15, minimum delta = 0.0001

### Regularization Techniques
- **Gradient Clipping:** Max gradient norm = 1.0  
- **Early Stopping:** Prevents overfitting by monitoring validation loss  
- **Learning Rate Scheduling:** LR reduced by factor 0.5 when validation loss plateaus  
- **Dropout:** 0.25 after fully connected layers

### Ridge Penalty for HAR
The effective ridge penalty scales with the ratio of features to samples:

$$ \alpha = \text{ridge}_\alpha \times \frac{n_{\text{features}}}{\max(n_{\text{samples}},1)} $$

This regularization must be applied due to the structural decision to fit 88 independent regressions to predict one $8 \times 11$ Implied Volatility Surface (IVS) per step, where we face significant multicollinearity. Our three HAR predictors exhibit a near-linear relationship. For instance a spike in daily implied volatility mechanically leads to higher weekly and monthly moving averages. Otherwise, without this penalty, the standard Ordinary Least Squares (OLS) estimates would yield unstable coefficients with high variance, leading to overfitting and poor out-of-sample performance.

## Trainable Parameter Counts

### Table 3 Trainable Parameters per Model

| Model | Parameters | Notes |
|-------|-----------:|-------|
| **HAR** | 264 | 3 slopes × 88 grid points (intercepts excluded) |
| **CNN** | 305 | Two 3×3 convolutions (1→16→1) |
| **CNN2** | 19,729 | Encoder–decoder with skip connections (U-shape) |

**Notes:** HAR parameter count excludes the 88 intercept terms (one per grid point) and stochastic error terms. CNN2 includes all convolution + transposed convolution weights and biases. Activations, concatenations, padding, cropping, and dropout add **no trainable parameters**.

## Grid Size
All surface-based models operate on an **8×11** grid: 
$$G = 8 \cdot 11 = 88$$

## HAR Model Parameter Formula

For each grid point $$g \in \{1,\ldots,88\}$$:

$$y_{t,g} = \beta_{0,g} + \beta_{d,g} X_{d,t-1,g} + \beta_{w,g} X_{w,t-1,g} + \beta_{m,g} X_{m,t-1,g} + \varepsilon_{t,g}.$$

Total trainable parameter count:

$$\text{HAR}_{\text{params}} = 3 \times 88 = 264.$$

If intercepts were included:

$$4 \times 88 = 352.$$

## CNN Parameter Calculation

Two padded **3×3** convolutions preserve spatial resolution:

- **Conv1 (1 → 16):** $$16 \cdot 1 \cdot 3 \cdot 3 + 16 = 160$$  
- **Conv2 (16 → 1):** $$1 \cdot 16 \cdot 3 \cdot 3 + 1 = 145$$  

Total:

$$\text{CNN}_{\text{params}} = 160 + 145 = 305.$$

## CNN2 (U-Net–Style Encoder–Decoder)

All convolutions and transposed convolutions include bias terms:

- enc1 (1 → 8, 3×3): $$8 \cdot 1 \cdot 3 \cdot 3 + 8 = 80$$  
- enc2 (8 → 16, 3×3): $$16 \cdot 8 \cdot 3 \cdot 3 + 16 = 1168$$  
- bottleneck (16 → 32, 3×3): $$32 \cdot 16 \cdot 3 \cdot 3 + 32 = 4640$$  
- up-conv (32 → 32, 2×2): $$32 \cdot 32 \cdot 2 \cdot 2 + 32 = 4128$$  
- dec1 (48 → 16, 3×3): $$16 \cdot 48 \cdot 3 \cdot 3 + 16 = 6928$$  
- up-conv (16 → 16, 2×2): $$16 \cdot 16 \cdot 2 \cdot 2 + 16 = 1040$$  
- dec2 (24 → 8, 3×3): $$8 \cdot 24 \cdot 3 \cdot 3 + 8 = 1736$$  
- output (8 → 1, 1×1): $$1 \cdot 8 \cdot 1 \cdot 1 + 1 = 9$$  

Total parameter count:

$$\text{CNN2}_{\text{params}} = 80 + 1168 + 4640 + 4128 + 6928 + 1040 + 1736 + 9 = 19,729.$$

Dropout, ReLU activations, concatenation, zero-padding, cropping → **no trainable parameters**.


## 6 Results

This section presents the results of the static and dynamic evaluation for CNN, CNN2, and the linear benchmark HAR. In addition, it provides the results of different NaN-treatment strategies and occlusion-based saliency maps, followed by a discussion.

## 6.1 Main Results

The **in-sample one-day-ahead forecasts** of the models are shown in Table 4.

### Table 4 One-day-ahead in-sample performance

| Model | MSE | MAE | QLIKE | $R^2$ |
|-------|------:|------:|---------:|-------:|
| **HAR** | 0.0066 | 0.5312 | 0.1112 | 0.9779 |
| **CNN** | 0.0146 | 0.8452 | 0.2793 | 0.9506 |
| **CNN2** | 0.0135 | 0.8268 | 0.2914 | 0.9544 |

**Notes:** Comparison of in-sample one-day-ahead forecasts for HAR, CNN, and CNN2 on S&P 500 index options. Performance measures include **Mean Squared Error (MSE)**, **Mean Absolute Error (MAE)**, **QLIKE**, and the coefficient of determination **$R^2$**. Values for MSE, MAE, and QLIKE are scaled by a factor of 100.

The forecasts are obtained by estimating the parameters of the HAR model and, for the non-parametric CNN/CNN2 models, by training the filters on the full training set. Results correspond to the **static** next-day forecast setup.

## Table 5 Out-of-sample forecasts for different horizons and window sizes

### Forecast horizons: **1 day**, **1 week (5 days)**, **1 month (20 days)**  
Rolling windows: **1 year (250 days)** and **4 years (1000 days)**  
Values for MSE, MAE, and QLIKE are scaled by 100.

### **Window size: 1 year**

| Model | MSE | MAE | QLIKE | $R^2$ | MSE | MAE | QLIKE | $R^2$ | MSE | MAE | QLIKE | $R^2$ |
|-------|----:|----:|--------:|------:|----:|----:|--------:|------:|----:|----:|---------:|------:|
|       | ***1-day horizon*** | | | | ***1-week horizon*** | | | | ***1-month horizon*** | | | |
| **HAR**  | 0.03 | 0.80 | 205,322 | 0.90 | 0.03 | 0.80 | 193,029 | 0.91 | 0.03 | 0.81 | 177,356 | 0.91 |
| **CNN**  | 0.11 | 2.28 | 289,866 | 0.60 | 0.11 | 2.29 | 291,279 | 0.61 | 0.11 | 2.30 | 280,438 | 0.62 |
| **CNN2** | 0.08 | 1.85 | 131,910 | 0.70 | 0.09 | 1.86 | 141,445 | 0.71 | 0.09 | 1.92 | 152,565 | 0.70 |

### **Window size: 4 years**

| Model | MSE | MAE | QLIKE | $R^2$ | MSE | MAE | QLIKE | $R^2$ | MSE | MAE | QLIKE | $R^2$ |
|-------|----:|----:|--------:|------:|----:|----:|--------:|------:|----:|----:|---------:|------:|
|       | ***1-day horizon*** | | | | ***1-week horizon*** | | | | ***1-month horizon*** | | | |
| **HAR**  | 0.02 | 0.71 | 35,253 | 0.92 | 0.02 | 0.71 | 35,284 | 0.92 | 0.02 | 0.71 | 20,387 | 0.92 |
| **CNN**  | 0.07 | 1.68 | 371,384 | 0.72 | 0.07 | 1.68 | 363,955 | 0.73 | 0.07 | 1.68 | 369,928 | 0.74 |
| **CNN2** | 0.05 | 1.46 | 42,211 | 0.77 | 0.05 | 1.46 | 41,172 | 0.78 | 0.06 | 1.47 | 39,955 | 0.79 |

Overall, the **vectorized HAR baseline outperforms** both in:

- **temporal split evaluation (static)** and  
- **out-of-sample dynamic evaluation**.

However, **CNN2 surpasses both CNN and HAR in QLIKE** in the **1-year rolling-window setup across all horizons** — indicating **better calibration during volatility spikes**. This advantage **diminishes in the 4-year window**, where the larger dataset strengthens the linear model’s relative performance.

The HAR model’s high $R^2$ and low MSE reflect its ability to capture volatility autocorrelation and long-memory through structured lags. The **point-wise forecasting design** also stabilizes its performance. Performance is **relatively flat across 1-day, 1-week, and 1-month horizons** for all models. Differences **between model classes** dominate differences **between horizons**. 

- CNN and CNN2 achieve $R^2$ values of **60% and 70%** in the one-year setup.  
- With the four-year window, they **gain** an additional **12 pp (CNN)** and **7 pp (CNN2)** solely from the increase in training data.  
- HAR — as expected for a linear model — shows only modest improvements from the larger window.

Importantly, CNN2 improves not only in $R^2$, MSE, and MAE:  
**it reduces its QLIKE metric by more than 70% on average across the three forecasting horizons**, highlighting substantially better calibration during turbulent periods.

## 6.2 Differences in NaN Treatment Strategies

Table 6 presents the results of the different NaN treatment strategies.  
We first evaluate whether the chosen zero-filling strategy is supported by the empirical results, and second, how each strategy performs across evaluation metrics.  
Additionally, we compute an equally weighted ranking to assess overall favorability across strategies.

### Table 6 NaN Treatment Comparison

| **Metric** | **Model** | **δMean** | **δMedian** | **IVSMean** | **IVSMedian** | **NN** | **Hundred** | **Zero** |
|-----------:|:---------:|----------:|------------:|------------:|--------------:|-------:|------------:|---------:|
| **R²**     | **HAR**   | **0.9796** | **0.9796** | **0.9808** | **0.9808** | **0.9796** | -54.2689 | **0.9779** |
| **R²**     | **CNN**   | 0.9370 | 0.9454 | 0.9466 | **0.9506** | 0.9368 | -2.3501 | **0.9506** |
| **R²**     | **CNN2**  | **0.9640** | 0.9494 | 0.9461 | 0.9637 | 0.9637 | -3.6502 | 0.9544 |
| **MAE**    | **HAR**   | **0.4915** | **0.4915** | **0.4716** | 0.4722 | **0.4915** | 23.3889 | 0.5312 |
| **MAE**    | **CNN**   | 1.0282 | 0.8916 | 0.8740 | **0.8452** | 1.0302 | **8.9033** | **0.8452** |
| **MAE**    | **CNN2**  | **0.7421** | 0.8894 | 0.9326 | 0.7448 | 0.7448 | 10.2944 | 0.8268 |
| **MSE**    | **HAR**   | **0.0061** | **0.0061** | **0.0057** | **0.0057** | **0.0061** | 16.3932 | 0.0066 |
| **MSE**    | **CNN**   | 0.0187 | 0.0162 | 0.0158 | **0.0146** | 0.0187 | **0.9920** | **0.0146** |
| **MSE**    | **CNN2**  | **0.0107** | 0.0150 | 0.0159 | **0.0107** | **0.0107** | 1.3770 | 0.0135 |
| **QLIKE**  | **HAR**   | **0.1007** | **0.1007** | **0.0941** | 0.0942 | **0.1007** | 28.8428 | 0.1112 |
| **QLIKE**  | **CNN**   | 0.3825 | 0.3626 | 0.3467 | **0.2793** | 0.3832 | **14.0978** | **0.2793** |
| **QLIKE**  | **CNN2**  | **0.2186** | 0.3232 | 0.3494 | 0.2209 | 0.2209 | **25583.1879** | 0.2914 |

**Notes:** Each column corresponds to a NaN treatment strategy. Each row shows results for HAR (top), CNN (middle), and CNN2 (bottom). MAE, MSE, and QLIKE are scaled by a factor of 100. Bold values indicate best performance within each metric/model triple.

The HAR model's evaluation metrics remain almost unchanged for all NaN strategies *except* high-value filling (Hundred). This robustness arises from HAR’s **vectorized structure**. Each $(\delta, \tau)$ grid cell is estimated by a *separate* HAR model. Thus, a NaN affects only **1 out of 88** HAR predictions, and no spatial interaction exists. Because HAR cannot learn spatial information, the choice of imputation has limited impact. 

In contrast, the CNN models show **much stronger dependence** on the NaN strategy. While this looks like a weakness compared to HAR’s stability, it is actually a **strength**. CNNs and CNN2 demonstrate spatial learning. When extreme values (such as 100 in the “Hundred” strategy) are used,**CNN and CNN2 learn to ignore corrupted pixels**, because convolutional filters extract spatially smooth low-level features. HAR reacts strongly because it cannot adapt or learn relationships beyond its three manually defined features per grid point.

Across models, CNNs generally **prefer median-based strategies** (global and per-delta) over mean-based ones. A particularly interesting finding is the **robustness of CNN compared to CNN2 in QLIKE**, indicating differing sensitivity to overestimation or underestimation when extreme-value NaNs are introduced.

Finally, we want to summarize the results by applying our equally weighted scoring to visualize in a simplified way overall favourability among NaN treatment strategies. Therefore, each of the four metrics ($R^2$, MAE, MSE, QLIKE) is assumed equally important. For every metric, the seven NaN strategies are ranked from best to worst. Best means the highest value for $R^2$, and the lowest value for MAE, MSE, or QLIKE. Once ranked, points are assigned: the best NaN strategy gets 6 points, the second best 5, the third best 4, the fourth best 3, the fifth best 2, the sixth best 1, and the worst 0. This process is repeated separately for all four metrics. In the last step, the points from the four rankings are added together for each strategy. The strategy with the highest total score is judged to be the best overall. The results are displayed in Figure 12.

### Figure 12 Ranking of NaN treatment strategies for implied volatility surfaces. 

<p align="center">
  <img src="outputs\images\rankingNAN.png" 
       alt="Ranking" width="100%"/>
</p>

**Notes:** The figure displays an equally weighted ranking of the seven compared NaN treatment strategies. From left to right, the strategies are Global Median imputation (IVSMedian), Zero filling (Zero), Delta Mean imputation (δMean), Nearest Neighbor imputation (NN), Delta Median Imputation (δMedian), Global Mean Imputation (IVSMean), and High Value Filling (Hundred). High scores indicate better in-sample performance when the strategy was applied for NaN treatment.

- **Global Median (IVSMedian)** performs best overall across all metrics and models.  
- **Global Mean (IVSMean)** performs worst consistently.  
- **Zero filling** performs *surprisingly well* and provides a stable, conservative, easy-to-reproduce baseline, ranking **2nd overall**.  
- Median imputation is **preferred for optimal performance**, but zero filling remains highly practical and robust for real-world forecasting workflows.

## 6.3 Interpretability of CNN and CNN2
These saliency maps summarize sensitivity of the forecast to each region of the implied volatility surface (Zeiler & Fergus, 2014). The maps or in other words the occlusion based sensitivity maps do not display causal effects. They show where the model is sensitive to a systematic change in the input (e.g., the ∆MSE), not what causally drives the outcome. Both maps for CNN and CNN2 were produced by sliding an occluder over each input surface on the static test-split data, while reporting the ∆MSE relative to the unoccluded baseline.

### Figure 13 Occlusion based Saliency Maps of both CNNs

### Salienncy Map of CNN2 (U-Net)

<p align="center">
  <img src="outputs\images\CNN2oclmean.png" width="100%"/>
</p>

### Salienncy Map of CNN

<p align="center">
  <img src="outputs\images\CNNoclmean.png" width="100%"/>
</p>

**Notes:** Dark red indicates high feature importance, and high losses (e.g., large positive ∆MSE) when occluded. White describes a neutral feature, which means the difference in occluded
and unoccluded loss appraoches zero. In contrary, dark blue indicates negative importance,
hence the occlusion decreases the loss (e.g., small negative ∆MSE). Negative feature importance implies that the model relies comparably less on the blue regions.

The results proof that both models learn term-structure regularities on the (8×11) delta–maturity grid. We see this in the vertically coherent bands of importance that align with the maturity axis and persist across neighboring deltas. This means masking contiguous maturities produces similar error increases (e.g., visualized as different shades of red, white and blue). Both convolutional neural networks rely strongly on the OTM-put wing with δ ∈ [−0.4,−0.1] across (τ ≈ 80–220 days), which is reflected by consistent high importance scores over that region (e.g., deep red throughout). This importance fades toward short maturities (τ ≲ 60days) and deep OTM calls (δ ≲0.2, dark blue). CNN2 additionally shows clear importance around near-the money calls with δ ∈ [0.30, 0.40] for long maturities (τ ≳ 160 days), whereas the plain two-layer CNN treats that region mostly neutral.

These saliency patterns line up naturally with the network designs. In the plain CNN, two 3×3 convolutions with zero padding, and no pooling operations, yield an effective receptive field of about 5×5, so the model aggregates information locally. That locality favors compact, contiguous regions such as the OTM-put wing and produces muted sensitivity around long maturity near-the-money calls, where broader cross-maturity context would help. By contrast, CNN2’s U-Net–style encoder–decoder pools down (e.g., contracts) to 2×3 and then fuses the bottleneck’s wider context back through skip connections. This enables a multi-scale aggregation compared too the CNN. This architecture plausibly explains the added importance on near-the money calls at long maturities and the broader, vertically coherent bands.
 
## 7 Discussion & Outlook

### 7.1 Potential Arbitrage Violations
We acknowledge that our present implementation may permit economically meaningless (static or dynamic) arbitrage patterns because we never encode the no-arbitrage geometry of the implied-volatility surface in the learning objective or model architecture (Gatheral & Jacquier, 2014; Homescu, 2011; Zhang et al., 2023).  
First, the CNN and CNN2 optimize a pointwise MSE that treats each (moneyness, maturity) cell independently. The loss function does not penalize violations of **calendar monotonicity** (total variance non-decreasing in maturity), **vertical monotonicity** (call price decreasing in strike / implied-vol structure consistency), nor **convexity in strike** (butterfly) (Gatheral & Jacquier, 2014; Homescu, 2011).  
Dropout and Kaiming reinitializations add randomness across rolling windows, causing day-to-day jumps that can make nearby maturities or strikes flip their required order (Srivastava et al., 2014; Gatheral & Jacquier, 2014).  

Second, the HAR baseline aggravates this risk by fitting 88 separate ridge regressions (one per grid point), ignoring cross-cell constraints. This local regularization scales with sample size and enforces neither smoothness nor convexity, so heterogeneous penalties can distort curvature and create artificial butterfly opportunities.  

Third, by fixing hyperparameters globally and avoiding any post-processing projection (e.g., **SVI** calibration with arbitrage filters or monotone spline enforcement), we never repair infeasible forecasts before evaluation (Gatheral & Jacquier, 2014; Andreasen & Huge, 2011; Zhang et al., 2023).  
Consequently, improvements in statistical error metrics might partly reflect the model’s freedom to exploit arbitrage-generating configurations rather than genuine informational efficiency, weakening the economic interpretability of the reported performance.


### 7.2 Data Regime & (Non-) Augmentation for IVS Time Series
Our data regime is small relative to model capacity. We train on windows of 250 and 1,000 daily IVS snapshots and evaluate with a temporal split comprising 3,860 daily observations. In this setting, CNN2 has 19,729 parameters—more than 64× CNN (305)—while HAR has 264 parameters (88×3, excluding intercepts).  

To keep models comparable and training feasible, we intentionally omitted augmentation and relied on dropout and early stopping. This reduces overfitting pressure but also trims effective capacity, which is consequential when the sample is small. Ronneberger et al. (2015) mentioned that they made use of strong data augmentation to achieve their results.  

However, off-the-shelf augmentation for tasks like cell tracking does not cleanly transfer to implied-volatility surfaces. Shuffling, cropping, or warping in time breaks lag structure and can leak future information into the past, altering calendar semantics (a Friday close price is not a Monday opening price).  
Geometric transforms such as flips or rotations distort the economics of moneyness and maturity.  
Simple noise or mixup can violate no-arbitrage constraints (e.g., butterfly or calendar arbitrage) and does not reproduce regime shifts or cross-maturity co-movement (**vol-of-vol**) (Cont & da Fonseca, 2002).

### 7.3 Caution with Occlusion-based Saliency Maps
Occlusion-based saliency is intuitive for image-style IV surfaces and traces back to vision work where masking patches and re-scoring the model revealed influential regions. However, replacing a \((\delta,\tau)\) patch by a mean value can yield out-of-distribution surfaces that violate smoothness, cross-maturity/moneyness structure, and known no-arbitrage considerations for IV surfaces, risking misleading attributions (Homescu, 2011; Zhang et al., 2023; Cont & da Fonseca, 2002).  

Accordingly, parts of the high-saliency areas in our maps may reflect brittleness to unrealistic perturbations rather than genuine predictive leverage (even though the clusters look economically plausible).  
Attributions also vary with occluder size/stride and with the chosen replacement baseline; therefore the calculated importance scores can vary without changing the trained CNN.

To complement occlusion with a theory-grounded alternative, one should use **SHAP** (Lundberg & Lee, 2017; Shapley, 1953), which provides cooperative-game-theoretic feature attributions—i.e., the closest coefficient-like analogue to a linear model—for each grid cell.

### 7.4 Architecture & Resolution Constraints
A plain CNN is well suited to local spatial motifs but struggles with long-range dependencies across maturity and moneyness. Our CNN2 architecture alleviates this only partially and introduces its own boundary mechanics (such as padding and right-edge cropping), which can create mild artifacts at the longest maturities.  

Resolution further constrains what an encoder–decoder can learn. Given our fixed grid, we could support only a limited number of spatial contractions and expansions (e.g., two).  
A canonical **U-Net** with four down- and up-sampling stages is therefore underutilized (Ronneberger et al., 2015).  

We expect U-Net to benefit from finer IVS grids or higher sampling frequencies (intraday, even second-level), where deeper hierarchies can naturally capture structure across scales.  

Hybrid refiners—adversarial or diffusion heads attached to a U-Net encoder—could offer another path to model fine-scale features under explicit no-arbitrage control.  
This could be an arbitrage-aware generator like **VolGAN** (Zhang et al., 2023) that looks at market state and creates synthetic volatility surfaces that already obey the no-arbitrage shape rules.  
Then add only a small, cautiously weighted amount of these checked samples to our data—and re-verify the no-arbitrage rules and cross-maturity co-movement before training.


## 8 Reproducibility Quickstart

Follow the steps below to recreate the core results. CNN and CNN2 training ran on Azure ML GPU instances (see `azureml_outputs/`), while HAR baselines were executed locally on CPU.

1. **Setup and dependencies**  
   - Clone the repo and install Python packages with `pip install -r requirements.txt`.  
   - Adjust `config.yaml` paths to your local data/output locations.

2. **Create IV surface tensors (one per NaN strategy)**  
   - Place the raw OptionMetrics export (CSV) at `iv_surface.csv_path` in `config.yaml`.  
   - Run `Data/generate_iv_surface.py` to interpolate IV surfaces onto the fixed delta–maturity grid and apply the chosen `nan_treatment`, saving tensors such as `Data/v17_iv_tensor.pt`.

3. **Generate data splits for each NaN variant**  
   - Use `python run_all_splits.py` to create train/val/test `.pt` splits and HAR-friendly DataFrames in `Data/data_splits*` for every tensor listed in `pt_files`.  
   - Single-run alternative: call `Data/split_and_load.py` directly with a one-off config.

4. **Train models**  
   - CNN / CNN2: `python run_all_train.py` iterates over all NaN variants and writes checkpoints/metrics defined in `config.yaml` (cloud runs executed on Azure ML).  
   - HAR (OLS ridge): `python run_all_train_har_df.py` trains the vectorized HAR locally using the DataFrame splits.

5. **Evaluate and export results**  
   - Rolling windows: `Src/Model/moving_window.py` reuses the same config to produce horizon-specific metrics.  
   - Static tests and tensor-to-DataFrame exports are orchestrated by `run_all_test.py`, `run_all_test_har_df.py`, and `run_all_tensor_to_df.py`.

6. **Inspect outputs**  
   - Figures and saliency maps live in `outputs/` and `Results/`.  
   - Aggregated training logs are written to `azureml_outputs/` (cloud) and `Data/*logger.log` (local).

## References 

- Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). *Modeling and forecasting realized volatility.* Econometrica, 71(2), 579–625.

- Andreasen, J., & Huge, B. N. (2011). *Volatility interpolation.* Risk Magazine, 86–89.

- Audrino, F., & Colangelo, D. (2008). *Forecasting implied volatility surfaces.* SSRN Discussion Paper No. 2007-42.

- Aït-Sahalia, Y., & Lo, A. W. (1998). *Nonparametric estimation of state-price densities implicit in financial asset prices.*The Journal of Finance, 53(2), 499–547.

- Black, F., & Scholes, M. (1973). *The pricing of options and corporate liabilities.* Journal of Political Economy, 81(3), 637–654.

- Bollerslev, T. (1986). *Generalized autoregressive conditional heteroskedasticity.* Journal of Econometrics, 31(3), 307–327.

- Bollerslev, T., Hood, B., Huss, J., & Pedersen, L. H. (2018). *Risk everywhere: Modeling and managing volatility.* The Review of Financial Studies, 31(7), 2729–2773.

- Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2016). *Exploiting the errors: A simple approach for improved volatility forecasting.* Journal of Econometrics, 192(1), 1–18.

- Breiman, L. (2001). *Random forests.* Technical Report, UC Berkeley.

- Britten-Jones, M., & Neuberger, A. (2000). *Option prices, implied price processes, and stochastic volatility.*The Journal of Finance, 55(2), 839–866.

- Bucci, A. (2019). *Realized volatility forecasting with neural networks.* MPRA Paper 95443.

- Chen, Y., Grith, M., & Lai, H. L. H. (2025). *Neural tangent kernel in implied volatility forecasting.* Journal of Business & Economic Statistics.

- Christensen, B. J., & Prabhala, N. R. (1998). *The relation between implied and realized volatility.* Journal of Financial Economics, 50(2), 125–150.

- Christensen, K., Siggaard, M., & Veliyev, B. (2021). *A machine learning approach to volatility forecasting.* CREATES Research Paper 2021-03.

- Cont, R., & da Fonseca, J. (2002). *The dynamics of implied volatility surfaces.* Quantitative Finance, 2(1), 45–60.

- Corsi, F. (2009). *A simple approximate long-memory model of realized volatility.* Journal of Financial Econometrics, 7(2), 174–196.

- Dufays, A., Jacobs, K., & Rombouts, J. (2025). *A framework for real-time modeling and forecasting of large unbalanced option IV surfaces.* SSRN Working Paper.

- Fengler, M. R. (2005). *Semiparametric Modeling of Implied Volatility.* Mathematical Finance, 15(4), 497–517.

- Fengler, M. R., Härdle, W. K., & Villa, C. (2001). *The dynamics of implied volatilities: A principal components approach.* Review of Derivatives Research, 6(2), 179–202.

- Fukushima, K. (1980). *Neocognitron.* Biological Cybernetics, 36, 193–202.

- Gatheral, J. (2004). *A Parsimonious Implied Volatility Surface for Equity Options.* Conference Presentation.

- Gatheral, J., & Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance, 14(1), 59–71.

- Goldstein, D. G., & Taleb, N. N. (2007). *We don’t quite know what we are talking about when we talk about volatility.* Journal of Portfolio Management, 33(4), 84–86.

- Gu, S., Kelly, B., & Xiu, D. (2020). *Empirical asset pricing via machine learning.* The Review of Financial Studies, 33(5), 2223–2273.

- Gunnarsson, E. S., et al. (2024). *Prediction of realized volatility and implied volatility indices using AI and ML.* International Review of Financial Analysis, 93, 103221.

- Hagan, P. S., Kumar, D., Lesniewski, A. S., & Woodward, D. E. (2002). *Managing smile risk.* Wilmott Magazine, 9, 84–108.

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* CVPR, 770–778.

- Heston, S. L. (1993). *A closed-form solution for options with stochastic volatility.* Review of Financial Studies, 6(2), 327–343.

- Homescu, C. (2011). *Implied volatility surface: Construction methodologies and characteristics.* SSRN / arXiv.

- Jones, C. M. (1998). *The dynamics of option trading.* The Review of Financial Studies, 11(4), 657–687.

- Kelly, B., Kuznetsov, B., Malamud, S., & Xu, T. A. (2023). *Deep learning from implied volatility surfaces.* Swiss Finance Institute Research Paper 23-60.

- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE, 86(11), 2278–2324.

- Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS, 4765–4774.

- Marinelli, C., & d’Addona, S. (2017). *Nonparametric estimates of pricing functionals.* Journal of Empirical Finance, 44, 19–35.

- Medvedev, N., & Wang, Z. (2022). *Multistep forecast of the implied volatility surface using deep learning.* Futures & Derivatives, 4(1), 71–85.

- OptionMetrics. (2021). *IvyDB File and Data Reference Manual* (v5.0).

- Patton, A. J., & Sheppard, K. (2015). *Good volatility, bad volatility.* The Review of Economics and Statistics, 97(3), 683–697.

- Reisenhofer, R., Bayer, X., & Hautsch, N. (2022). *HARNET: A convolutional neural network for realized volatility forecasting.* CFS Working Paper 680.

- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI, 234–241.

- Rosenblatt, F. (1958). *The perceptron.* Psychological Review, 65(6), 386–408.

- Shang, H. L., & Kearney, F. (2022). *Dynamic functional time-series forecasts of FX implied volatility surfaces.* International Journal of Forecasting, 38(4), 1272–1290.

- Shapley, L. S. (1953). *A value for n-person games.* Princeton University Press.

- Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015). *Deep unsupervised learning using nonequilibrium thermodynamics.* ICML, 2256–2265.

- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout.* Journal of Machine Learning Research, 15, 1929–1958.

- Vuletić, M., & Cont, R. (2025). *VolGAN: A generative model for arbitrage-free implied volatility surfaces.* Applied Mathematical Finance (forthcoming).

- Yang, J., Xia, W., & Ye, W. (2023). *Forecasting realized volatility with implied volatility surface: An image-based approach.* Pacific-Basin Finance Journal, 79, 102034.

- Zeiler, M. D., & Fergus, R. (2014). *Visualizing and understanding convolutional networks.* ECCV, 818–833.

- Zhang, C., Zhang, Y., Cucuringu, M., & Qian, Z. (2024). *Volatility forecasting with machine learning and intraday commonality.* Journal of Financial Econometrics, 22(2), 492–530.

- Zhang, W., Li, L., & Zhang, G. (2023). *A two-step framework for arbitrage-free prediction of the implied volatility surface.* Quantitative Finance, 23(1), 21–34.

---
## Acknowledgements

This README.md combines elements of my master thesis with a practical project description intended for anyone beginning work on a similar topic or aiming to reproduce my results. I have included the information that I myself was desperately looking for when I started. While one can strive for a definitive version, I believe there is always room for improvement. Feel free to reach out via LinkedIn if you have questions or suggestions. I cannot update this repository continuously, but I will revise it from time to time. Thank you for your interest, and I hope you find the material helpful.

A special thank-you to my wonderful wife for her support throughout this journey and for helping me reach this personal milestone.
My thanks also go to Microsoft Azure, which kept my local CPU alive by allowing me to offload the five-day training job to the cloud free of charge.

---
## Contact

Vincent Heigl

🔗 [LinkedIn](https://www.linkedin.com/in/vincent-heigl-95b620178/) 

💻 [GitHub](https://github.com/klimax2000)
