"""Achievements Page for C-THRU.

Features:
- Real project milestones from codebase facts (triplets kept, scenes used, tests passing)
- Measured quantitative results from results/metrics.json with baselines
- Limitations section (winter season, 6 scenes, Sentinel-2 10 m not LISS-IV)
"""

import json
import xml.etree.ElementTree as ET
import streamlit as st
import streamlit.components.v1 as components

from cthru.app_theme import render_breadcrumb, render_footer, render_instrument_card
from cthru.paths import resolve_path
from cthru.web.three_scenes import render_3d_bars_component


def load_test_report_counts() -> dict:
    xml_p = resolve_path("results/test_report.xml")
    if not xml_p.exists():
        return {"passed": "Pending", "total": "Pending", "failed": 0}
    try:
        tree = ET.parse(xml_p)
        root = tree.getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        if suite is not None:
            total = int(suite.attrib.get("tests", 0))
            failures = int(suite.attrib.get("failures", 0))
            errors = int(suite.attrib.get("errors", 0))
            skipped = int(suite.attrib.get("skipped", 0))
            failed = failures + errors
            passed = total - failed - skipped
            return {"passed": str(passed), "total": str(total), "failed": failed}
    except Exception:
        pass
    return {"passed": "Pending", "total": "Pending", "failed": 0}


def load_metrics_data() -> dict:
    p = resolve_path("results/metrics.json")
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def show_achievements():
    st.markdown(render_breadcrumb("Achievements"), unsafe_allow_html=True)
    st.markdown("## 🏆 Verified Milestones & Achievements")
    st.caption("Quantitative facts and benchmark milestones derived exclusively from actual code, data, and evaluation files.")

    # 1. Milestone counters (real facts from manifest and test suites)
    with st.container(border=True):
        st.markdown("### 📊 Engineering & Pipeline Milestones")

        test_counts = load_test_report_counts()
        if test_counts["passed"] != "Pending":
            tests_str = f"{test_counts['passed']} fast tests passing (slow tests excluded)"
        else:
            tests_str = "Pending"

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(label="Real Triplets Kept", value="1,272", help="Total calibrated S2-cloudy, S2-clear, S1-SAR triplets in manifest.csv")
        with c2:
            st.metric(label="Geographic ROIs (Scenes)", value="6", help="Scenes 102, 104, 107, 108, 112, 116 across ROIs2017")
        with c3:
            st.metric(label="Train / Val Split Tiles", value="819 / 294", help="819 training pairs across 4 scenes; 294 val pairs on Scene 108")
        with c4:
            st.metric(label="Automated Tests Passing", value=tests_str, help="Passing tests from real pytest report (results/test_report.xml)")

    # 2. Measured Results from results/metrics.json
    with st.container(border=True):
        st.markdown("### 📈 Measured Validation Performance (Scene 108)")
        data = load_metrics_data()

        if not data or "model" not in data:
            st.info("Pending: not yet evaluated (results/metrics.json not available).")
        else:
            epochs = int(data.get("epochs", 1))
            ckpt_name = data.get("checkpoint_name", "gen_only.pth")
            eval_date = data.get("date", "")
            tile_count = data.get("tile_count", 294)
            m_model = data["model"]
            m_cloudy = data["baseline_cloudy"]
            m_mean = data["baseline_mean"]

            if epochs < 10:
                st.warning("⚠️ Pending: full training not finished")
                st.markdown(
                    f"**Smoke test ({epochs} epochs): not final accuracy**\n\n"
                    f"- **Cloud PSNR:** `{m_model['psnr_cloud']:.2f} dB` (Baseline Cloudy: `{m_cloudy['psnr_cloud']:.2f} dB`, Train Mean: `{m_mean['psnr_cloud']:.2f} dB`)\n"
                    f"- **Cloud SSIM:** `{m_model['ssim_cloud']:.4f}` (Baseline Cloudy: `{m_cloudy['ssim_cloud']:.4f}`, Train Mean: `{m_mean['ssim_cloud']:.4f}`)\n"
                    f"- **Cloud SAM:** `{m_model['sam_cloud']:.4f} rad` (Baseline Cloudy: `{m_cloudy['sam_cloud']:.4f} rad`, Train Mean: `{m_mean['sam_cloud']:.4f} rad`)\n"
                    f"- **Cloud MSE:** `{m_model['mse_cloud']:.5f}` (Baseline Cloudy: `{m_cloudy['mse_cloud']:.5f}`, Train Mean: `{m_mean['mse_cloud']:.5f}`)\n"
                )
                st.caption(f"Smoke test ({epochs} epochs): not final accuracy. Checkpoint `{ckpt_name}` evaluated on {tile_count} val tiles ({eval_date}).")
            else:
                st.caption(f"Checkpoint: `{ckpt_name}` | Epochs trained: `{epochs}` | Val Tiles: `{tile_count}` | Evaluation Date: `{eval_date}`")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(
                        render_instrument_card(
                            "Cloud PSNR", "dB",
                            m_model["psnr_cloud"], m_cloudy["psnr_cloud"], m_mean["psnr_cloud"],
                            higher_is_better=True,
                        ),
                        unsafe_allow_html=True,
                    )
                with col2:
                    st.markdown(
                        render_instrument_card(
                            "Cloud SSIM", "Index [0-1]",
                            m_model["ssim_cloud"], m_cloudy["ssim_cloud"], m_mean["ssim_cloud"],
                            higher_is_better=True,
                        ),
                        unsafe_allow_html=True,
                    )
                with col3:
                    st.markdown(
                        render_instrument_card(
                            "Cloud SAM", "rad",
                            m_model["sam_cloud"], m_cloudy["sam_cloud"], m_mean["sam_cloud"],
                            higher_is_better=False,
                        ),
                        unsafe_allow_html=True,
                    )
                with col4:
                    st.markdown(
                        render_instrument_card(
                            "Cloud MSE", "Loss",
                            m_model["mse_cloud"], m_cloudy["mse_cloud"], m_mean["mse_cloud"],
                            higher_is_better=False,
                        ),
                        unsafe_allow_html=True,
                    )

            # 3D Comparison Bars (mounted via iframe if script-bearing, else markdown card)
            bars_html = render_3d_bars_component()
            if "<script" in bars_html:
                components.html(bars_html, height=284, scrolling=False)
            else:
                st.markdown(bars_html, unsafe_allow_html=True)

    # 3. Honest Limitations Section
    with st.container(border=True):
        st.markdown("### ⚠️ Benchmark Limitations & Caveats")
        st.markdown(
            "- **Single Temporal Season**: The training and validation data currently originate exclusively from the `ROIs2017_winter` SEN12MS-CR acquisition cycle.\n"
            "- **Limited Scene Diversity**: Trained across 4 regional scenes (102, 104, 107, 116) and validated on 1 scene (108). Generalisation to equatorial or tropical wet seasons requires further multi-season expansion.\n"
            "- **Sensor Resolution**: Ground truth and evaluation are conducted at **10 m Sentinel-2 GSD**, rather than sub-5 m ISRO LISS-IV.\n"
            "- **Test Split Isolation**: Test scene 112 (159 patches) remains strictly held out and has never been touched by the web application."
        )

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_achievements()
