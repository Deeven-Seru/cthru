"""Metrics Page for C-THRU.

Features:
- In-depth explanation of PSNR, SSIM, SAM, MSE
- Formulas, plain-language meaning, direction
- Exact project computation details (valid pixels only, composite and cloud mask)
- Baselines explanation (Cloudy unchanged, Train target mean)
- Note on dark winter scene PSNR inflation
- Real metrics read exclusively from results/metrics.json
"""

import json
import streamlit as st

from cthru.app_theme import render_breadcrumb, render_footer, render_instrument_card
from cthru.paths import resolve_path


def load_metrics_data() -> dict:
    p = resolve_path("results/metrics.json")
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def show_metrics():
    st.markdown(render_breadcrumb("Metrics"), unsafe_allow_html=True)
    st.markdown("## 📐 Quantitative Validation Metrics")
    st.caption("Mathematical definitions, computation protocol, and measured validation scores.")

    data = load_metrics_data()
    m_model = data.get("model", {})
    m_cloudy = data.get("baseline_cloudy", {})
    m_mean = data.get("baseline_mean", {})

    with st.container(border=True):
        st.markdown("### 🔍 Evaluation Protocol")
        st.markdown(
            "- **Valid Pixels Only**: Metrics are computed exclusively over valid data pixels (masking out sensor nodata margins where target reflectance is 0).\n"
            "- **Dual Evaluation Regions**:\n"
            "  1. **Cloud Region**: Masked strictly to pixels where the cirrus/brightness cloud detector flagged cloud contamination.\n"
            "  2. **Full Composite**: Evaluated over the full 256x256 composite where unmasked pixels remain original optical.\n"
            "- **Winter Dynamic Range Note**: Winter scenes naturally feature lower solar elevation and lower mean surface reflectance. "
            "Because PSNR scales inversely with mean squared error relative to peak signal ($1.0$), low absolute reflectance values can yield "
            "optimistic PSNR scores. Comparing directly against the **Cloudy Unchanged** and **Train-Mean** baselines ensures honest, calibrated assessment."
        )
        if data:
            st.caption(
                f"Source: `results/metrics.json` | Checkpoint: `{data.get('checkpoint_name', 'N/A')}` | "
                f"Tiles: `{data.get('tile_count', 'N/A')}` | Aggregation: `{data.get('aggregation_method', 'N/A')}`"
            )

    # Metric 1: PSNR
    with st.container(border=True):
        st.markdown("### 1. Peak Signal-to-Noise Ratio (PSNR)")
        st.latex(r"\text{PSNR} = 10 \cdot \log_{10}\left( \frac{\text{MAX}^2}{\text{MSE}} \right)")
        st.markdown(
            "- **Meaning**: Measures pixel-level reconstruction fidelity in decibels (dB), where $\\text{MAX} = 1.0$.\n"
            "- **Direction**: **Higher is better** (↑)."
        )
        if m_model and "psnr_cloud" in m_model:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    render_instrument_card(
                        "Cloud PSNR", "dB",
                        m_model["psnr_cloud"], m_cloudy.get("psnr_cloud", 0.0), m_mean.get("psnr_cloud", 0.0),
                        higher_is_better=True,
                    ),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    render_instrument_card(
                        "Full PSNR", "dB",
                        m_model["psnr_full"], m_cloudy.get("psnr_full", 0.0), m_mean.get("psnr_full", 0.0),
                        higher_is_better=True,
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.info("Pending: not yet evaluated")

    # Metric 2: SSIM
    with st.container(border=True):
        st.markdown("### 2. Structural Similarity Index Measure (SSIM)")
        st.latex(r"\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}")
        st.markdown(
            "- **Meaning**: Evaluates structural, luminance, and contrast consistency across local image windows ($11 \\times 11$ Gaussian kernel).\n"
            "- **Direction**: **Higher is better** (↑, range $[-1, 1]$)."
        )
        if m_model and "ssim_cloud" in m_model:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    render_instrument_card(
                        "Cloud SSIM", "Index [0-1]",
                        m_model["ssim_cloud"], m_cloudy.get("ssim_cloud", 0.0), m_mean.get("ssim_cloud", 0.0),
                        higher_is_better=True,
                    ),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    render_instrument_card(
                        "Full SSIM", "Index [0-1]",
                        m_model["ssim_full"], m_cloudy.get("ssim_full", 0.0), m_mean.get("ssim_full", 0.0),
                        higher_is_better=True,
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.info("Pending: not yet evaluated")

    # Metric 3: SAM
    with st.container(border=True):
        st.markdown("### 3. Spectral Angle Mapper (SAM)")
        st.latex(r"\text{SAM}(\mathbf{x}, \mathbf{y}) = \arccos\left( \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \right)")
        st.markdown(
            "- **Meaning**: Measures radiometric spectral distortion by treating the multispectral bands (Green, Red, NIR) as coordinate vectors.\n"
            "- **Direction**: **Lower is better** (↓, measured in radians)."
        )
        if m_model and "sam_cloud" in m_model:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    render_instrument_card(
                        "Cloud SAM", "rad",
                        m_model["sam_cloud"], m_cloudy.get("sam_cloud", 0.0), m_mean.get("sam_cloud", 0.0),
                        higher_is_better=False,
                    ),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    render_instrument_card(
                        "Full SAM", "rad",
                        m_model["sam_full"], m_cloudy.get("sam_full", 0.0), m_mean.get("sam_full", 0.0),
                        higher_is_better=False,
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.info("Pending: not yet evaluated")

    # Metric 4: MSE
    with st.container(border=True):
        st.markdown("### 4. Mean Squared Error (MSE)")
        st.latex(r"\text{MSE} = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2")
        st.markdown(
            "- **Meaning**: Average squared Euclidean difference between reconstructed and ground-truth surface reflectance.\n"
            "- **Direction**: **Lower is better** (↓)."
        )
        if m_model and "mse_cloud" in m_model:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    render_instrument_card(
                        "Cloud MSE", "Loss",
                        m_model["mse_cloud"], m_cloudy.get("mse_cloud", 0.0), m_mean.get("mse_cloud", 0.0),
                        higher_is_better=False,
                    ),
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    render_instrument_card(
                        "Full MSE", "Loss",
                        m_model["mse_full"], m_cloudy.get("mse_full", 0.0), m_mean.get("mse_full", 0.0),
                        higher_is_better=False,
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.info("Pending: not yet evaluated")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_metrics()
