"""Home Page for C-THRU.

Features:
- Hero with project name and tagline
- Procedural 3D planet hero (illustration) mounted via st.components.v1.html
- Real before/after strip from fixed seeded real val tiles
- Plain-language explanation of SAR + Optical fusion
- 5-step pipeline diagram
- Call-to-action links
"""

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from cthru.app_theme import clean_html, render_footer, render_hero_header
from cthru.data.geospatial import read_geotiff
from cthru.paths import resolve_path
from cthru.web.three_scenes import render_planet_hero_3d


def show_home():
    st.markdown(render_hero_header(), unsafe_allow_html=True)

    # Interactive 3D planet illustration mounted via iframe component so scripts execute cleanly
    components.html(render_planet_hero_3d(height_px=420), height=424, scrolling=False)
    st.caption("Illustration, not satellite data. Drag to rotate • Move your cursor to see through the clouds.")

    # 1. Plain language problem statement & concept
    with st.container(border=True):
        st.markdown("### 🌍 The Cloud Contamination Challenge")
        st.markdown(
            "Over 60% of optical Earth observation imagery is degraded by cloud cover and cirrus haze at any given moment. "
            "While optical sensors (such as Sentinel-2) measure visible and near-infrared reflectance of Earth's canopy and soil, "
            "clouds obstruct these wavelengths.\n\n"
            "**The Multimodal Solution: Sentinel-1 SAR + Optical Fusion**\n\n"
            "Synthetic Aperture Radar (SAR) signals operating at microwave frequencies (C-band ~5.4 GHz) penetrate clouds, "
            "rain, and atmospheric haze entirely unimpeded. SAR backscatter reveals surface roughness, moisture, and structural geometry. "
            "C-THRU trains a conditional generative adversarial network (cGAN) that conditions on cloud-penetrating SAR (VV/VH) "
            "together with the cloudy optical capture to synthesize cloud-free multispectral surface reflectance."
        )

    # 2. Real before/after strip rendered from fixed real validation tiles
    with st.container(border=True):
        st.markdown("### 🛰️ Real Validation Imagery (Scene 108 — Winter Val Split)")
        st.caption("Real calibrated Sentinel-2 and Sentinel-1 captures from the validation split. No simulated data.")

        val_cloudy_p = resolve_path("data/raw/sen12mscr/ROIs2017_winter_s2_cloudy/s2_cloudy_108/ROIs2017_winter_s2_cloudy_108_p13.tif")
        val_clear_p = resolve_path("data/raw/sen12mscr/ROIs2017_winter_s2/s2_108/ROIs2017_winter_s2_108_p13.tif")
        val_s1_p = resolve_path("data/raw/sen12mscr/ROIs2017_winter_s1/s1_108/ROIs2017_winter_s1_108_p13.tif")

        if val_cloudy_p.exists() and val_clear_p.exists() and val_s1_p.exists():
            s2_cloudy, _ = read_geotiff(val_cloudy_p)
            s2_clear, _ = read_geotiff(val_clear_p)
            s1_arr, _ = read_geotiff(val_s1_p)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Cloudy Optical (NIR/R/G)**")
                s2_c_norm = (s2_cloudy.astype(np.float32) / 10000.0).clip(0.0, 1.0)
                disp_cloudy = np.stack([s2_c_norm[7], s2_c_norm[3], s2_c_norm[2]], axis=-1)
                st.image(np.clip(disp_cloudy * 2.5, 0.0, 1.0), caption="Scene 108, Patch 13 (Cloudy Input)", width="stretch")

            with c2:
                st.markdown("**Sentinel-1 SAR VV (dB)**")
                sar_vv = np.clip((s1_arr[0] - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0)
                st.image(sar_vv, caption="Scene 108, Patch 13 (SAR Backscatter)", width="stretch")

            with c3:
                st.markdown("**Cloud-Free Ground Truth (NIR/R/G)**")
                s2_t_norm = (s2_clear.astype(np.float32) / 10000.0).clip(0.0, 1.0)
                disp_clear = np.stack([s2_t_norm[7], s2_t_norm[3], s2_t_norm[2]], axis=-1)
                st.image(np.clip(disp_clear * 2.5, 0.0, 1.0), caption="Scene 108, Patch 13 (Target Surface)", width="stretch")
        else:
            st.info("Validation imagery loading...")

    # 3. 5-step pipeline diagram
    with st.container(border=True):
        st.markdown("### ⚙️ 5-Step Deep Multimodal Fusion Pipeline")

        pipeline_html = clean_html("""
<div style="display: flex; flex-wrap: wrap; gap: 12px; justify-content: space-between; margin: 16px 0;">
<div style="flex: 1; min-width: 180px; background: rgba(124, 92, 255, 0.1); border: 1px solid rgba(124, 92, 255, 0.3); border-radius: 8px; padding: 14px;">
<div style="font-weight: 700; color: #22D3EE; font-size: 0.9rem;">Step 1: Intake & Alignment</div>
<div style="font-size: 0.8rem; color: #9AA4C7; margin-top: 6px;">Bilinear reprojection of 2-band SAR (VV/VH) to match the 13-band Sentinel-2 10 m raster grid.</div>
</div>
<div style="flex: 1; min-width: 180px; background: rgba(124, 92, 255, 0.1); border: 1px solid rgba(124, 92, 255, 0.3); border-radius: 8px; padding: 14px;">
<div style="font-weight: 700; color: #22D3EE; font-size: 0.9rem;">Step 2: Physics Masking</div>
<div style="font-size: 0.8rem; color: #9AA4C7; margin-top: 6px;">Band 10 cirrus detection + mean brightness thresholding to locate opaque clouds and thin cirrus.</div>
</div>
<div style="flex: 1; min-width: 180px; background: rgba(124, 92, 255, 0.1); border: 1px solid rgba(124, 92, 255, 0.3); border-radius: 8px; padding: 14px;">
<div style="font-weight: 700; color: #22D3EE; font-size: 0.9rem;">Step 3: 6-Channel Fusion</div>
<div style="font-size: 0.8rem; color: #9AA4C7; margin-top: 6px;">Concatenating Green, Red, NIR, cloud mask, and normalised SAR VV + VH into U-Net Generator.</div>
</div>
<div style="flex: 1; min-width: 180px; background: rgba(124, 92, 255, 0.1); border: 1px solid rgba(124, 92, 255, 0.3); border-radius: 8px; padding: 14px;">
<div style="font-weight: 700; color: #22D3EE; font-size: 0.9rem;">Step 4: Seamless Blending</div>
<div style="font-size: 0.8rem; color: #9AA4C7; margin-top: 6px;">2D Hann cosine taper tiling (256x256, 32 px overlap) to eliminate boundary edge artifacts.</div>
</div>
<div style="flex: 1; min-width: 180px; background: rgba(124, 92, 255, 0.1); border: 1px solid rgba(124, 92, 255, 0.3); border-radius: 8px; padding: 14px;">
<div style="font-weight: 700; color: #22D3EE; font-size: 0.9rem;">Step 5: Composite Output</div>
<div style="font-size: 0.8rem; color: #9AA4C7; margin-top: 6px;">Clear pixels kept verbatim; cloudy pixels filled with model predictions. Preserves input CRS.</div>
</div>
</div>
""")
        st.markdown(pipeline_html, unsafe_allow_html=True)

        cta_html = clean_html("""
<div style="display: flex; gap: 12px; margin-top: 12px; flex-wrap: wrap;">
<a href="/live-demo" target="_self" class="cthru-btn cthru-btn-primary">🚀 Launch Live Demo</a>
<a href="/account" target="_self" class="cthru-btn cthru-btn-outline">👤 Sign Up / Access</a>
</div>
""")
        st.markdown(cta_html, unsafe_allow_html=True)

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_home()
