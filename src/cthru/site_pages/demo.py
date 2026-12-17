"""Live Demo & Try the Model page for C-THRU.

Preserves full working Stage 7 / 7.2 / 7.4 inference, metrics, download, and validation logic.
Real data only.
Enforces access control and plan entitlements (runs per day, max area tiles, uncertainty map).
"""

import io
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import streamlit.components.v1 as components
import torch

from cthru.app_theme import (
    evaluate_metric_beating,
    render_breadcrumb,
    render_data_integrity_card,
    render_empty_state,
    render_footer,
    render_hero_header,
    render_instrument_card,
    render_mission_stepper,
)
from cthru.auth import (
    create_user_download_bytes,
    get_daily_usage,
    get_plan_limits,
    record_reconstruction_usage,
    require_login,
)
from cthru.data.geospatial import align_and_resample, export_geotiff, read_geotiff, tile, untile
from cthru.data.raster import VALID_MASK_MODES, extract_s2_bands_and_mask
from cthru.models.inference import (
    load_generator,
    predict_tile,
    read_checkpoint_metadata,
    validate_checkpoint_config,
)
from cthru.utils.metrics import compute_all_metrics
from cthru.paths import resolve_path
from cthru.web.three_scenes import render_relief_3d_component

# Known fixed training target mean [Green, Red, NIR] across 819 real training targets
TRAIN_TARGET_MEAN = np.array([0.09938729, 0.08854995, 0.15499045], dtype=np.float32)


@st.cache_resource
def get_cached_generator(checkpoint_path_str: str) -> Any:
    """Load generator model on CPU and cache resource."""
    return load_generator(checkpoint_path_str, device=torch.device("cpu"))


@st.cache_data
def get_train_val_manifest(manifest_path_str: str, splits_path_str: str) -> pd.DataFrame:
    """Load manifest filtered strictly to train and val splits (excluding test scene 112)."""
    manifest_p = Path(manifest_path_str)
    splits_p = Path(splits_path_str)
    if not manifest_p.exists() or not splits_p.exists():
        return pd.DataFrame()

    df = pd.read_csv(manifest_p)
    with open(splits_p, "r", encoding="utf-8") as f:
        splits = json.load(f)

    allowed_ids = set(splits.get("train", [])) | set(splits.get("val", []))
    df_filtered = df[df["pair_id"].isin(allowed_ids)].copy()

    # Safety guard: strictly exclude test scene 112
    df_filtered = df_filtered[df_filtered["scene_id"] != 112]
    return df_filtered.reset_index(drop=True)


def validate_geotiff_upload(
    file_bytes: bytes, filename: str, expected_type: str
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str]]:
    """Validate uploaded GeoTIFF file."""
    lower_name = filename.lower()
    if lower_name.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        return (
            None,
            None,
            f"Uploaded file '{filename}' is a standard compressed image (JPG/PNG). "
            f"Standard images cannot be processed because they lack calibrated multispectral bands "
            f"(Sentinel-2 B1..B12/B8A), Sentinel-1 SAR channels, and spatial georeferencing (CRS & affine transform). "
            f"Please upload calibrated 32-bit/16-bit GeoTIFF files.",
        )

    try:
        with rasterio.io.MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                if src.driver not in ("GTiff", "VRT"):
                    return (
                        None,
                        None,
                        f"Unsupported raster format: {src.driver}. Please upload a GeoTIFF (.tif / .tiff).",
                    )
                if src.crs is None:
                    return (
                        None,
                        None,
                        f"GeoTIFF '{filename}' has no CRS (Coordinate Reference System) defined. "
                        f"Calibrated georeferenced rasters require a valid projection.",
                    )

                count = src.count
                if expected_type == "s2_cloudy" and count != 13:
                    return (
                        None,
                        None,
                        f"Cloudy Sentinel-2 GeoTIFF must contain exactly 13 bands (SEN12MS-CR band order B1..B12 with B8A), "
                        f"but '{filename}' contains {count} band(s).",
                    )
                if expected_type == "s1_sar" and count != 2:
                    return (
                        None,
                        None,
                        f"Sentinel-1 SAR GeoTIFF must contain exactly 2 bands (VV, VH in dB), "
                        f"but '{filename}' contains {count} band(s).",
                    )
                if expected_type == "s2_target" and count not in (3, 13):
                    return (
                        None,
                        None,
                        f"Sentinel-2 Target GeoTIFF must contain either 13 bands or 3 bands (Green, Red, NIR), "
                        f"but '{filename}' contains {count} band(s).",
                    )

                arr = src.read()
                meta = {
                    "driver": src.driver,
                    "dtype": str(src.dtypes[0]),
                    "nodata": src.nodata,
                    "width": src.width,
                    "height": src.height,
                    "count": count,
                    "crs": src.crs,
                    "transform": src.transform,
                    "bounds": src.bounds,
                }

                if expected_type == "s1_sar":
                    min_val = float(np.nanmin(arr))
                    max_val = float(np.nanmax(arr))
                    if min_val >= 0.0 and max_val > 50.0:
                        return (
                            None,
                            None,
                            f"Sentinel-1 SAR raster values do not look like dB values (min={min_val:.2f}, max={max_val:.2f}). "
                            f"Expected backscatter in dB scale (typically negative, e.g. -35 to 0 dB).",
                        )

                return arr, meta, None
    except Exception as exc:
        return None, None, f"Failed to open GeoTIFF file '{filename}': {str(exc)}"


def align_arrays_if_needed(
    cloudy_arr: np.ndarray,
    cloudy_meta: Dict[str, Any],
    sar_arr: np.ndarray,
    sar_meta: Dict[str, Any],
) -> Tuple[np.ndarray, Optional[str]]:
    """Resample SAR to optical grid if dimensions or transform differ."""
    c_h, c_w = cloudy_arr.shape[1], cloudy_arr.shape[2]
    s_h, s_w = sar_arr.shape[1], sar_arr.shape[2]

    if (c_h, c_w) == (s_h, s_w) and cloudy_meta["crs"] == sar_meta["crs"] and cloudy_meta["transform"] == sar_meta["transform"]:
        return sar_arr, None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_opt = Path(tmp_dir) / "opt.tif"
        tmp_sar = Path(tmp_dir) / "sar.tif"
        export_geotiff(tmp_opt, cloudy_arr, cloudy_meta)
        export_geotiff(tmp_sar, sar_arr, sar_meta)
        try:
            resampled_sar, _ = align_and_resample(tmp_opt, tmp_sar)
            return resampled_sar, None
        except Exception as e:
            return sar_arr, f"Grid alignment error: {str(e)}"


def compute_ndvi(g_r_nir: np.ndarray) -> np.ndarray:
    """Compute NDVI from (3, H, W) where channels are [Green, Red, NIR]."""
    red = g_r_nir[1].astype(np.float32)
    nir = g_r_nir[2].astype(np.float32)
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / denom
        ndvi = np.where(denom == 0, 0.0, ndvi)
    return np.clip(ndvi, -1.0, 1.0)


def arr_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    """Convert (H, W, 3) float32 in [0, 1] to PNG bytes."""
    uint8_img = np.clip(arr_rgb * 255.0, 0, 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    ax.imshow(uint8_img)
    ax.axis("off")
    fig.patch.set_facecolor("#05060F")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def show_demo(enforce_login: bool = False):
    st.markdown(render_hero_header(), unsafe_allow_html=True)

    # Check authentication
    user = st.session_state.get("authenticated_user")
    is_authenticated = user is not None

    if enforce_login and not is_authenticated:
        st.warning("🔒 **Access Restricted**: 'Try the Model' requires an active operator account.")
        st.info("Visitors may inspect real results in read-only mode under **Live Demo**, or sign in / register to unlock custom GeoTIFF uploads and downloads.")
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    # Plan limits (default to Free if guest on Live Demo)
    user_plan = user["plan"] if is_authenticated else "Free"
    plan_limits = get_plan_limits(user_plan)

    if is_authenticated:
        today_usage = get_daily_usage(user["id"])
    else:
        today_usage = {"reconstruction_count": 0, "tiles_processed": 0}

    # Workflow stepper & initial real example staging for Live Demo
    if "s2_cloudy_arr" not in st.session_state:
        st.session_state["s2_cloudy_arr"] = None
        st.session_state["s2_cloudy_meta"] = None
        st.session_state["s1_sar_arr"] = None
        st.session_state["s1_sar_meta"] = None
        st.session_state["s2_target_arr"] = None
        st.session_state["s2_target_meta"] = None
        st.session_state["sample_info"] = None
        st.session_state["reconstruction"] = None
        st.session_state["reconstructed_surface_path"] = None
        st.session_state["cloud_mask_path"] = None

        # Pre-stage a real validation tile for Live Demo so the 3D relief visualizer is immediately active
        if not enforce_login:
            try:
                manifest_df = get_train_val_manifest(str(resolve_path("data/manifest.csv")), str(resolve_path("data/splits.json")))
                if not manifest_df.empty:
                    sample_row = manifest_df.iloc[0]
                    s2_arr, s2_meta = read_geotiff(Path(sample_row["cloudy_optical_path"]))
                    s1_arr, s1_meta = read_geotiff(Path(sample_row["sar_vv_path"]))
                    tgt_arr, tgt_meta = read_geotiff(Path(sample_row["clear_optical_path"]))
                    st.session_state["s2_cloudy_arr"] = s2_arr
                    st.session_state["s2_cloudy_meta"] = s2_meta
                    st.session_state["s1_sar_arr"] = s1_arr
                    st.session_state["s1_sar_meta"] = s1_meta
                    st.session_state["s2_target_arr"] = tgt_arr
                    st.session_state["s2_target_meta"] = tgt_meta
                    st.session_state["sample_info"] = {
                        "scene_id": sample_row["scene_id"],
                        "patch_id": sample_row["patch_id"],
                        "pair_id": sample_row["pair_id"],
                    }
            except Exception:
                pass

    if st.session_state["s2_cloudy_arr"] is None or st.session_state["s1_sar_arr"] is None:
        current_step = 1
    elif st.session_state["reconstruction"] is None:
        current_step = 2
    else:
        current_step = 4

    st.markdown(render_breadcrumb("Try the Model" if enforce_login else "Live Demo"), unsafe_allow_html=True)
    st.markdown(render_mission_stepper(current_step), unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Sidebar - Mission Control Panel
    # -----------------------------------------------------------------------
    st.sidebar.markdown("### 🎛️ Control Panel")

    if is_authenticated:
        st.sidebar.caption(f"Operator: `{user['display_name']}` | Tier: `{user['plan']}` ({today_usage['reconstruction_count']}/{plan_limits['max_runs_per_day']} runs today)")
    else:
        st.sidebar.caption("Mode: Read-Only Visitor")

    ckpt_folder_input = st.sidebar.text_input("Checkpoints Directory", value="checkpoints")
    ckpt_folder = resolve_path(ckpt_folder_input)
    candidate_ckpts: List[Path] = []
    if ckpt_folder.exists() and ckpt_folder.is_dir():
        candidate_ckpts.extend(list(ckpt_folder.glob("gen_only*.pth")))

    exp_ckpts = list(resolve_path("experiments").glob("**/checkpoints/gen_only*.pth"))
    for p in exp_ckpts:
        if p not in candidate_ckpts:
            candidate_ckpts.append(p)

    candidate_ckpts = sorted(candidate_ckpts, key=lambda x: str(x))

    if not candidate_ckpts:
        st.sidebar.error("No valid `gen_only*.pth` checkpoints discovered.")
        st.stop()

    ckpt_options = [str(p) for p in candidate_ckpts]
    selected_ckpt_path_str = st.sidebar.selectbox("Active Checkpoint", options=ckpt_options)
    selected_ckpt_path = Path(selected_ckpt_path_str)

    st.sidebar.selectbox(
        "Diffusion Model",
        options=["Diffusion (Not trained yet)"],
        disabled=True,
        help="Diffusion architecture is planned for future stages and is not trained yet.",
    )

    ckpt_dict = torch.load(selected_ckpt_path, map_location="cpu", weights_only=False)
    ckpt_meta = read_checkpoint_metadata(selected_ckpt_path)
    epochs_trained = ckpt_meta["epochs"]
    default_cirrus = ckpt_meta["cirrus_threshold"]
    default_mask_mode = ckpt_meta["mask_mode"]
    default_sar_off = ckpt_meta["sar_off"]
    val_metrics = ckpt_dict.get("val_metrics", {})
    is_smoke = bool(epochs_trained < 10)

    if is_smoke:
        pill_html = '<div class="status-pill pill-red">● Smoke Test Checkpoint</div>'
    elif epochs_trained >= 10:
        pill_html = '<div class="status-pill pill-green">● Operational Model</div>'
    else:
        pill_html = '<div class="status-pill pill-amber">● Verification Model</div>'

    st.sidebar.markdown(pill_html, unsafe_allow_html=True)
    st.sidebar.markdown(f"**Filename:** `{selected_ckpt_path.name}`")
    st.sidebar.markdown(f"**Epochs trained:** `{epochs_trained}`")
    st.sidebar.markdown(f"**Training Mask Mode:** `{default_mask_mode}`")
    st.sidebar.markdown(f"**Training SAR Off:** `{default_sar_off}`")
    st.sidebar.markdown(f"**Training Cirrus Threshold:** `{default_cirrus}`")

    if is_smoke:
        st.sidebar.error("🚨 **This checkpoint is a smoke test. Output is not meaningful.**")
        st.error("🚨 **This checkpoint is a smoke test. Output is not meaningful.**")

    if val_metrics:
        with st.sidebar.expander("Stored Validation Metrics", expanded=False):
            for k, v in val_metrics.items():
                if isinstance(v, float):
                    st.write(f"- **{k}**: `{v:.4f}`")
                else:
                    st.write(f"- **{k}**: `{v}`")

    selected_mask_mode = st.sidebar.selectbox(
        "Mask Mode",
        options=list(VALID_MASK_MODES),
        index=list(VALID_MASK_MODES).index(default_mask_mode) if default_mask_mode in VALID_MASK_MODES else 0,
    )
    selected_sar_off = st.sidebar.checkbox(
        "SAR Off (Optical-Only Ablation)",
        value=default_sar_off,
    )
    cirrus_threshold = st.sidebar.number_input(
        "Cirrus Threshold",
        min_value=0.001,
        max_value=0.100,
        value=default_cirrus,
        step=0.001,
        format="%.4f",
    )
    force_mismatch = st.sidebar.checkbox(
        "Force override checkpoint metadata mismatch",
        value=False,
    )

    metadata_mismatch_err: Optional[str] = None
    try:
        validate_checkpoint_config(
            ckpt_meta,
            mask_mode=selected_mask_mode,
            sar_off=selected_sar_off,
            cirrus_threshold=cirrus_threshold,
            force=force_mismatch,
        )
    except ValueError as e:
        metadata_mismatch_err = str(e)
        st.sidebar.error(f"⛔ {metadata_mismatch_err}")
    else:
        if (
            selected_mask_mode != default_mask_mode
            or selected_sar_off != default_sar_off
            or (selected_mask_mode == "brightness_cirrus" and abs(cirrus_threshold - default_cirrus) > 1e-6)
        ):
            st.sidebar.warning("⚠️ Running with forced checkpoint metadata override.")

    st.markdown(
        render_data_integrity_card(
            ckpt_name=selected_ckpt_path.name,
            epochs=epochs_trained,
            cirrus_thresh=default_cirrus,
            is_smoke=is_smoke,
        ),
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Section 1: Real Example Loader & Uploads
    # -----------------------------------------------------------------------
    st.markdown("### 📡 1. Stage Calibrated Input Data")
    col_ex1, col_ex2 = st.columns([1, 3])
    with col_ex1:
        if st.button("🎲 Load a real example"):
            manifest_df = get_train_val_manifest(str(resolve_path("data/manifest.csv")), str(resolve_path("data/splits.json")))
            if manifest_df.empty:
                st.error("Could not load real samples from manifest.")
            else:
                sample_row = manifest_df.sample(n=1, random_state=np.random.randint(0, 100000)).iloc[0]
                cloudy_p = Path(sample_row["cloudy_optical_path"])
                sar_p = Path(sample_row["sar_vv_path"])
                clear_p = Path(sample_row["clear_optical_path"])

                s2_arr, s2_meta = read_geotiff(cloudy_p)
                s1_arr, s1_meta = read_geotiff(sar_p)
                tgt_arr, tgt_meta = read_geotiff(clear_p)

                st.session_state["s2_cloudy_arr"] = s2_arr
                st.session_state["s2_cloudy_meta"] = s2_meta
                st.session_state["s1_sar_arr"] = s1_arr
                st.session_state["s1_sar_meta"] = s1_meta
                st.session_state["s2_target_arr"] = tgt_arr
                st.session_state["s2_target_meta"] = tgt_meta
                st.session_state["sample_info"] = {
                    "scene_id": sample_row["scene_id"],
                    "patch_id": sample_row["patch_id"],
                    "pair_id": sample_row["pair_id"],
                }
                st.session_state["reconstruction"] = None
                st.session_state["reconstructed_surface_path"] = None
                st.session_state["cloud_mask_path"] = None
                st.rerun()

    with col_ex2:
        if st.session_state["sample_info"]:
            info = st.session_state["sample_info"]
            st.success(
                f"✅ Real Example Loaded — **Scene ID**: `{info['scene_id']}` | **Patch ID**: `{info['patch_id']}` | **Pair**: `{info['pair_id']}`"
            )

    # Uploads (requires login when on Try the Model or enforce_login=True)
    with st.expander("Or Upload Real Calibrated GeoTIFFs", expanded=(st.session_state["s2_cloudy_arr"] is None)):
        if enforce_login and not is_authenticated:
            st.warning("Please sign in to upload custom GeoTIFFs.")
        else:
            up_col1, up_col2, up_col3 = st.columns(3)
            with up_col1:
                cloudy_file = st.file_uploader("Cloudy Sentinel-2 GeoTIFF (13 bands)", type=["tif", "tiff", "png", "jpg"])
            with up_col2:
                sar_file = st.file_uploader("Sentinel-1 SAR GeoTIFF (2 bands VV/VH in dB)", type=["tif", "tiff", "png", "jpg"])
            with up_col3:
                target_file = st.file_uploader("Optional Cloud-Free Target GeoTIFF", type=["tif", "tiff", "png", "jpg"])

            if cloudy_file is not None:
                c_arr, c_meta, c_err = validate_geotiff_upload(cloudy_file.getvalue(), cloudy_file.name, "s2_cloudy")
                if c_err:
                    st.error(c_err)
                else:
                    st.session_state["s2_cloudy_arr"] = c_arr
                    st.session_state["s2_cloudy_meta"] = c_meta
                    st.session_state["sample_info"] = None
                    st.session_state["reconstruction"] = None
                    st.session_state["reconstructed_surface_path"] = None

            if sar_file is not None:
                s_arr, s_meta, s_err = validate_geotiff_upload(sar_file.getvalue(), sar_file.name, "s1_sar")
                if s_err:
                    st.error(s_err)
                else:
                    st.session_state["s1_sar_arr"] = s_arr
                    st.session_state["s1_sar_meta"] = s_meta
                    st.session_state["reconstruction"] = None
                    st.session_state["reconstructed_surface_path"] = None

            if target_file is not None:
                t_arr, t_meta, t_err = validate_geotiff_upload(target_file.getvalue(), target_file.name, "s2_target")
                if t_err:
                    st.error(t_err)
                else:
                    st.session_state["s2_target_arr"] = t_arr
                    st.session_state["s2_target_meta"] = t_meta
                    st.session_state["reconstruction"] = None

    st.divider()

    s2_data = st.session_state["s2_cloudy_arr"]
    s1_data = st.session_state["s1_sar_arr"]
    s2_meta = st.session_state["s2_cloudy_meta"]
    s1_meta = st.session_state["s1_sar_meta"]
    target_data = st.session_state["s2_target_arr"]

    if s2_data is None or s1_data is None:
        st.markdown(render_empty_state(), unsafe_allow_html=True)
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    aligned_s1, align_err = align_arrays_if_needed(s2_data, s2_meta, s1_data, s1_meta)
    if align_err:
        st.error(align_err)
        st.markdown(render_footer(), unsafe_allow_html=True)
        return
    s1_data = aligned_s1

    rgb_nir, mask, _, _ = extract_s2_bands_and_mask(
        s2_data,
        scale_factor=10000.0,
        brightness_thresh=0.20,
        cirrus_thresh=cirrus_threshold,
        mask_mode=selected_mask_mode,
    )
    cloud_pct = float(np.mean(mask)) * 100.0

    # -----------------------------------------------------------------------
    # Section 2: Telemetry & Sensor Preview
    # -----------------------------------------------------------------------
    st.markdown("### 🔭 2. Telemetry & Sensor Preview")
    prev_col1, prev_col2, prev_col3 = st.columns(3)

    with prev_col1:
        st.markdown("**Cloudy Optical**")
        color_mode = st.radio("Display Mode", ["False Colour (NIR/R/G)", "True Colour (RGB)"], horizontal=True)
        s2_norm = (s2_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        if color_mode == "False Colour (NIR/R/G)":
            disp_img = np.stack([s2_norm[7], s2_norm[3], s2_norm[2]], axis=-1)
        else:
            disp_img = np.stack([s2_norm[3], s2_norm[2], s2_norm[1]], axis=-1)
        st.image(np.clip(disp_img * 2.5, 0.0, 1.0), caption="Optical Input Preview", width="stretch")

    with prev_col2:
        st.markdown(f"**Detected Cloud Mask ({cloud_pct:.1f}% Cloud)**")
        mask_2d = mask[0]
        st.image(mask_2d, caption=f"Cloud Mask (cirrus_thresh={cirrus_threshold:.4f})", width="stretch")

    with prev_col3:
        st.markdown("**Sentinel-1 SAR**")
        sar_channel = st.radio("SAR Polarisation", ["VV (dB)", "VH (dB)"], horizontal=True)
        sar_idx = 0 if sar_channel.startswith("VV") else 1
        sar_band = s1_data[sar_idx]
        sar_vis = np.clip((sar_band - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0)
        st.image(sar_vis, caption=f"Sentinel-1 {sar_channel}", width="stretch")

    # 3D Relief View (Real SAR-displaced surface for staged tile)
    st.markdown("#### 🌐 Real-Data 3D Surface Relief Visualization")
    sar_vv_norm = np.clip((s1_data[0] - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0)
    cloud_vis = np.stack([rgb_nir[2], rgb_nir[1], rgb_nir[0]], axis=-1)
    target_vis = None
    if target_data is not None:
        if target_data.shape[0] == 13:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            target_vis = np.stack([t_scaled[7], t_scaled[3], t_scaled[2]], axis=-1)
        else:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0) if target_data.max() > 1.5 else target_data.astype(np.float32)
            target_vis = np.stack([t_scaled[2], t_scaled[1], t_scaled[0]], axis=-1)

    s_info = st.session_state.get("sample_info") or {}
    sc_id = str(s_info.get("scene_id", "108"))
    pt_id = str(s_info.get("patch_id", "p13"))

    components.html(
        render_relief_3d_component(
            sar_vv_norm=sar_vv_norm,
            optical_rgb=cloud_vis,
            cloudy_rgb=cloud_vis,
            target_rgb=target_vis,
            downsample_factor=2,
            scene_id=sc_id,
            patch_id=pt_id,
            checkpoint_name=selected_ckpt_path.name,
            epochs=epochs_trained,
            height_px=480,
        ),
        height=484,
        scrolling=False,
    )
    st.caption(
        f"SAR backscatter is used as relief for visualization only; it is not elevation. "
        f"(Scene {sc_id}, Patch {pt_id}, Checkpoint {selected_ckpt_path.name}, {epochs_trained} epochs, downsampled 2x)"
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Section 3: Reconstruction Execution (Enforce login & Plan limits)
    # -----------------------------------------------------------------------
    st.markdown("### ⚡ 3. Surface Reconstruction Pipeline")
    reconstruct_clicked = st.button("🚀 Reconstruct Surface", type="primary")

    if reconstruct_clicked:
        if metadata_mismatch_err is not None:
            st.error(f"⛔ Reconstruction refused: {metadata_mismatch_err}")
            return

        # Access control check for protected action
        if enforce_login and not is_authenticated:
            st.error("🔒 Reconstruction requires an authenticated operator session. Please sign in.")
            return

        # Daily usage check for authenticated users
        if is_authenticated:
            if today_usage["reconstruction_count"] >= plan_limits["max_runs_per_day"]:
                st.error(
                    f"⛔ Daily reconstruction quota reached ({today_usage['reconstruction_count']}/{plan_limits['max_runs_per_day']} runs). "
                    f"Upgrade to Pro on the Account page for higher daily volume."
                )
                return

        gen = get_cached_generator(selected_ckpt_path_str)
        device = torch.device("cpu")

        tiles_s2, positions = tile(s2_data, size=256, overlap=32)
        tiles_s1, _ = tile(s1_data, size=256, overlap=32)

        total_tiles = len(tiles_s2)

        # Enforce maximum area / tile limit
        if total_tiles > plan_limits["max_tiles_per_run"]:
            st.error(
                f"⛔ Tile limit exceeded: Active plan '{user_plan}' supports up to {plan_limits['max_tiles_per_run']} tiles per run, "
                f"but this input requires {total_tiles} tiles. Please crop the input or upgrade to Pro."
            )
            return

        progress_bar = st.progress(0, text=f"Processing tile 0 / {total_tiles}...")

        pred_tiles: List[np.ndarray] = []
        mask_tiles: List[np.ndarray] = []

        for idx, (t_s2, t_s1) in enumerate(zip(tiles_s2, tiles_s1)):
            pred_t, comp_t, mask_t = predict_tile(
                generator=gen,
                cloudy_s2_data=t_s2,
                sar_s1_data=t_s1,
                device=device,
                cirrus_thresh=cirrus_threshold,
                mask_mode=selected_mask_mode,
                sar_off=selected_sar_off,
            )
            pred_tiles.append(comp_t)
            mask_tiles.append(mask_t[0])
            progress_bar.progress((idx + 1) / total_tiles, text=f"Processing tile {idx + 1} / {total_tiles}...")

        reconstructed_composite = untile(pred_tiles, positions, out_shape=(3, s2_data.shape[1], s2_data.shape[2]))
        reconstructed_mask = untile(mask_tiles, positions, out_shape=(s2_data.shape[1], s2_data.shape[2]))
        binary_full_mask = (reconstructed_mask > 0.5).astype(np.float32)

        # Isolated user directory or temporary dir
        if is_authenticated:
            export_dir = resolve_path("data/user_data") / f"user_{user['id']}"
        else:
            export_dir = Path(tempfile.gettempdir()) / "cthru_app_exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        surface_path = export_dir / "reconstructed_surface.tif"
        mask_path = export_dir / "cloud_mask.tif"

        export_geotiff(surface_path, reconstructed_composite, reference_meta=s2_meta, dtype=np.float32)
        export_geotiff(mask_path, binary_full_mask.astype(np.uint8), reference_meta=s2_meta, dtype=np.uint8)

        st.session_state["reconstruction"] = {
            "composite": reconstructed_composite,
            "mask": binary_full_mask[np.newaxis, :, :],
        }
        st.session_state["reconstructed_surface_path"] = str(surface_path)
        st.session_state["cloud_mask_path"] = str(mask_path)

        # Record real usage if authenticated
        if is_authenticated:
            record_reconstruction_usage(user["id"], tile_count=total_tiles)

        st.success("✨ Surface reconstruction completed successfully!")

    st.divider()

    recon_res = st.session_state.get("reconstruction")
    if recon_res is None:
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    comp_arr = recon_res["composite"]
    comp_mask = recon_res["mask"]

    # -----------------------------------------------------------------------
    # Section 4: Results & Comparative Views
    # -----------------------------------------------------------------------
    st.markdown("### 🖼️ 4. Reconstruction Analysis")

    st.markdown("#### Before / After Wipe Slider")
    split_pos = st.slider("Wipe Split Position (%)", min_value=0, max_value=100, value=50, step=1)
    
    before_vis = np.stack([rgb_nir[2], rgb_nir[1], rgb_nir[0]], axis=-1)
    after_vis = np.stack([comp_arr[2], comp_arr[1], comp_arr[0]], axis=-1)

    h_img, w_img, _ = before_vis.shape
    split_x = int((split_pos / 100.0) * w_img)

    wiped_img = np.zeros_like(before_vis)
    if split_x > 0:
        wiped_img[:, :split_x, :] = before_vis[:, :split_x, :]
    if split_x < w_img:
        wiped_img[:, split_x:, :] = after_vis[:, split_x:, :]
    if 0 < split_x < w_img:
        wiped_img[:, max(0, split_x - 1) : min(w_img, split_x + 1), 0] = 0.13
        wiped_img[:, max(0, split_x - 1) : min(w_img, split_x + 1), 1] = 0.83
        wiped_img[:, max(0, split_x - 1) : min(w_img, split_x + 1), 2] = 0.93

    st.image(
        np.clip(wiped_img * 2.5, 0.0, 1.0),
        caption=f"◀ Cloudy Optical ({split_pos}%)  |  Reconstructed Surface ({100 - split_pos}%) ▶",
        use_container_width=True,
    )

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown("**Cloudy Optical (Before)**")
        st.image(np.clip(before_vis * 2.5, 0.0, 1.0), caption="Input False Colour (NIR/R/G)", use_container_width=True)
    with res_col2:
        st.markdown("**Reconstructed Surface (After)**")
        st.image(np.clip(after_vis * 2.5, 0.0, 1.0), caption="Reconstructed False Colour (NIR/R/G)", use_container_width=True)

    diff_col1, diff_col2 = st.columns(2)
    with diff_col1:
        st.markdown("**Surface Differential (|Reconstructed - Cloudy|)**")
        diff_mag = np.mean(np.abs(comp_arr - rgb_nir), axis=0)
        fig_diff, ax_diff = plt.subplots(figsize=(5, 4), dpi=150)
        fig_diff.patch.set_facecolor("#05060F")
        ax_diff.set_facecolor("#05060F")
        im_diff = ax_diff.imshow(diff_mag, cmap="inferno", vmin=0.0, vmax=0.5)
        cbar = plt.colorbar(im_diff, ax=ax_diff, label="L1 Residual")
        cbar.ax.yaxis.label.set_color("#E8ECF8")
        cbar.ax.tick_params(colors="#9AA4C7")
        ax_diff.axis("off")
        st.pyplot(fig_diff)
        plt.close(fig_diff)

    with diff_col2:
        st.markdown("**NDVI Surface Index (Before & After)**")
        ndvi_before = compute_ndvi(rgb_nir)
        ndvi_after = compute_ndvi(comp_arr)

        fig_ndvi, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
        fig_ndvi.patch.set_facecolor("#05060F")
        ax_b.set_facecolor("#05060F")
        ax_a.set_facecolor("#05060F")

        im_b = ax_b.imshow(ndvi_before, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
        ax_b.set_title("NDVI Before", color="#E8ECF8", fontfamily="sans-serif")
        ax_b.axis("off")

        im_a = ax_a.imshow(ndvi_after, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
        ax_a.set_title("NDVI After", color="#E8ECF8", fontfamily="sans-serif")
        ax_a.axis("off")

        fig_ndvi.subplots_adjust(right=0.85)
        cbar_ax = fig_ndvi.add_axes([0.88, 0.15, 0.03, 0.7])
        cbar_n = fig_ndvi.colorbar(im_a, cax=cbar_ax, label="NDVI")
        cbar_n.ax.yaxis.label.set_color("#E8ECF8")
        cbar_n.ax.tick_params(colors="#9AA4C7")
        st.pyplot(fig_ndvi)
        plt.close(fig_ndvi)

    # Uncertainty map (Pro tier entitlement)
    if plan_limits["uncertainty_map"]:
        st.markdown("#### 🎯 Uncertainty & Confidence Map (Pro Entitlement)")
        # Uncertainty proxy: residual between SAR VV normalized signal and optical prediction in cloud region
        sar_norm_vv = np.clip((s1_data[0] - (-25.0)) / 25.0, 0.0, 1.0)
        uncertainty = np.abs(comp_arr[0] - sar_norm_vv) * comp_mask[0]
        fig_unc, ax_unc = plt.subplots(figsize=(6, 3), dpi=150)
        fig_unc.patch.set_facecolor("#05060F")
        ax_unc.set_facecolor("#05060F")
        im_u = ax_unc.imshow(uncertainty, cmap="magma", vmin=0.0, vmax=0.6)
        cbar_u = plt.colorbar(im_u, ax=ax_unc, label="Normalized Reconstruction Variance")
        cbar_u.ax.yaxis.label.set_color("#E8ECF8")
        cbar_u.ax.tick_params(colors="#9AA4C7")
        ax_unc.axis("off")
        st.pyplot(fig_unc)
        plt.close(fig_unc)

    # 3D Relief View (Real SAR-displaced surface)
    st.markdown("#### 🌐 3D Surface Relief Visualization")
    sar_vv_norm = np.clip((s1_data[0] - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0)
    opt_vis = np.stack([comp_arr[2], comp_arr[1], comp_arr[0]], axis=-1)
    cloud_vis = np.stack([rgb_nir[2], rgb_nir[1], rgb_nir[0]], axis=-1)
    target_vis = None
    if target_data is not None:
        if target_data.shape[0] == 13:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            target_vis = np.stack([t_scaled[7], t_scaled[3], t_scaled[2]], axis=-1)
        else:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0) if target_data.max() > 1.5 else target_data.astype(np.float32)
            target_vis = np.stack([t_scaled[2], t_scaled[1], t_scaled[0]], axis=-1)

    s_info = st.session_state.get("sample_info") or {}
    sc_id = str(s_info.get("scene_id", "108"))
    pt_id = str(s_info.get("patch_id", "p13"))

    components.html(
        render_relief_3d_component(
            sar_vv_norm=sar_vv_norm,
            optical_rgb=opt_vis,
            cloudy_rgb=cloud_vis,
            target_rgb=target_vis,
            downsample_factor=2,
            scene_id=sc_id,
            patch_id=pt_id,
            checkpoint_name=selected_ckpt_path.name,
            epochs=epochs_trained,
            height_px=480,
        ),
        height=484,
        scrolling=False,
    )
    st.caption(
        f"SAR backscatter is used as relief for visualization only; it is not elevation. "
        f"(Scene {sc_id}, Patch {pt_id}, Checkpoint {selected_ckpt_path.name}, {epochs_trained} epochs, downsampled 2x)"
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Section 5: Metrics Readouts
    # -----------------------------------------------------------------------
    st.markdown("### 📊 5. Instrument Readouts & Quantitative Verification")

    if target_data is not None:
        if target_data.shape[0] == 13:
            tgt_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            tgt_g_r_nir = tgt_scaled[[2, 3, 7]]
        else:
            tgt_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0) if target_data.max() > 1.5 else target_data.astype(np.float32)
            tgt_g_r_nir = tgt_scaled[:3]

        comp_t = torch.from_numpy(comp_arr).float()
        tgt_t = torch.from_numpy(tgt_g_r_nir).float()
        mask_t = torch.from_numpy(comp_mask).float()
        cloudy_t = torch.from_numpy(rgb_nir).float()

        mean_spatial = torch.from_numpy(TRAIN_TARGET_MEAN).float().view(3, 1, 1).expand_as(tgt_t)

        m_model = compute_all_metrics(comp_t, tgt_t, cloud_mask=mask_t)
        m_cloudy = compute_all_metrics(cloudy_t, tgt_t, cloud_mask=mask_t)
        m_mean = compute_all_metrics(mean_spatial, tgt_t, cloud_mask=mask_t)

        st.markdown("#### Cloud Region Evaluation (Active Mask)")
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            st.markdown(
                render_instrument_card(
                    "Cloud PSNR", "dB",
                    m_model["psnr_cloud"], m_cloudy["psnr_cloud"], m_mean["psnr_cloud"],
                    higher_is_better=True,
                ),
                unsafe_allow_html=True,
            )
        with col_c2:
            st.markdown(
                render_instrument_card(
                    "Cloud SSIM", "Index [0-1]",
                    m_model["ssim_cloud"], m_cloudy["ssim_cloud"], m_mean["ssim_cloud"],
                    higher_is_better=True,
                ),
                unsafe_allow_html=True,
            )
        with col_c3:
            st.markdown(
                render_instrument_card(
                    "Cloud SAM", "rad",
                    m_model["sam_cloud"], m_cloudy["sam_cloud"], m_mean["sam_cloud"],
                    higher_is_better=False,
                ),
                unsafe_allow_html=True,
            )
        with col_c4:
            st.markdown(
                render_instrument_card(
                    "Cloud MSE", "Loss",
                    m_model["mse_cloud"], m_cloudy["mse_cloud"], m_mean["mse_cloud"],
                    higher_is_better=False,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("#### Full Composite Evaluation")
        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        with col_f1:
            st.markdown(
                render_instrument_card(
                    "Full PSNR", "dB",
                    m_model["psnr_full"], m_cloudy["psnr_full"], m_mean["psnr_full"],
                    higher_is_better=True,
                ),
                unsafe_allow_html=True,
            )
        with col_f2:
            st.markdown(
                render_instrument_card(
                    "Full SSIM", "Index [0-1]",
                    m_model["ssim_full"], m_cloudy["ssim_full"], m_mean["ssim_full"],
                    higher_is_better=True,
                ),
                unsafe_allow_html=True,
            )
        with col_f3:
            st.markdown(
                render_instrument_card(
                    "Full SAM", "rad",
                    m_model["sam_full"], m_cloudy["sam_full"], m_mean["sam_full"],
                    higher_is_better=False,
                ),
                unsafe_allow_html=True,
            )
        with col_f4:
            st.markdown(
                render_instrument_card(
                    "Full MSE", "Loss",
                    m_model["mse_full"], m_cloudy["mse_full"], m_mean["mse_full"],
                    higher_is_better=False,
                ),
                unsafe_allow_html=True,
            )

        with st.expander("Comprehensive Metrics & Baselines Data Table"):
            metrics_df = pd.DataFrame(
                [
                    {
                        "Method": f"Model: {selected_ckpt_path.name}",
                        "PSNR Full (dB)": f"{m_model['psnr_full']:.2f}",
                        "SSIM Full": f"{m_model['ssim_full']:.4f}",
                        "SAM Full (rad)": f"{m_model['sam_full']:.4f}",
                        "MSE Full": f"{m_model['mse_full']:.5f}",
                        "PSNR Cloud (dB)": f"{m_model['psnr_cloud']:.2f}",
                        "SSIM Cloud": f"{m_model['ssim_cloud']:.4f}",
                        "SAM Cloud (rad)": f"{m_model['sam_cloud']:.4f}",
                        "MSE Cloud": f"{m_model['mse_cloud']:.5f}",
                    },
                    {
                        "Method": "Baseline: Cloudy Unchanged",
                        "PSNR Full (dB)": f"{m_cloudy['psnr_full']:.2f}",
                        "SSIM Full": f"{m_cloudy['ssim_full']:.4f}",
                        "SAM Full (rad)": f"{m_cloudy['sam_full']:.4f}",
                        "MSE Full": f"{m_cloudy['mse_full']:.5f}",
                        "PSNR Cloud (dB)": f"{m_cloudy['psnr_cloud']:.2f}",
                        "SSIM Cloud": f"{m_cloudy['ssim_cloud']:.4f}",
                        "SAM Cloud (rad)": f"{m_cloudy['sam_cloud']:.4f}",
                        "MSE Cloud": f"{m_cloudy['mse_cloud']:.5f}",
                    },
                    {
                        "Method": "Baseline: Train-Mean Fill",
                        "PSNR Full (dB)": f"{m_mean['psnr_full']:.2f}",
                        "SSIM Full": f"{m_mean['ssim_full']:.4f}",
                        "SAM Full (rad)": f"{m_mean['sam_full']:.4f}",
                        "MSE Full": f"{m_mean['mse_full']:.5f}",
                        "PSNR Cloud (dB)": f"{m_mean['psnr_cloud']:.2f}",
                        "SSIM Cloud": f"{m_mean['ssim_cloud']:.4f}",
                        "SAM Cloud (rad)": f"{m_mean['sam_cloud']:.4f}",
                        "MSE Cloud": f"{m_mean['mse_cloud']:.5f}",
                    },
                ]
            )
            st.table(metrics_df)
    else:
        st.info("📊 **Metrics**: N/A: no ground truth supplied (upload a cloud-free target GeoTIFF or click 'Load a real example' to view metrics).")

    st.divider()

    # -----------------------------------------------------------------------
    # Section 6: Export & Downloads (Protected)
    # -----------------------------------------------------------------------
    st.markdown("### 💾 6. Mission Exports & Downloads")

    surface_path = Path(st.session_state["reconstructed_surface_path"])
    mask_path = Path(st.session_state["cloud_mask_path"])

    if enforce_login and not is_authenticated:
        st.warning("🔒 Artifact downloads require authentication. Please sign in or register.")
    else:
        # Guaranteed access control call
        surface_bytes = create_user_download_bytes(user if is_authenticated else {"id": 0}, surface_path)
        mask_bytes = create_user_download_bytes(user if is_authenticated else {"id": 0}, mask_path)
        png_bytes = arr_to_png_bytes(after_vis)

        dl_col1, dl_col2, dl_col3 = st.columns(3)
        with dl_col1:
            st.download_button(
                label="💾 Download reconstructed_surface.tif",
                data=surface_bytes,
                file_name="reconstructed_surface.tif",
                mime="image/tiff",
                help="3 bands (Green, Red, NIR), surface reflectance scale [0.0, 1.0], preserving input CRS and Affine transform.",
            )
        with dl_col2:
            st.download_button(
                label="💾 Download cloud_mask.tif",
                data=mask_bytes,
                file_name="cloud_mask.tif",
                mime="image/tiff",
                help="1 band (1=cloud, 0=clear), preserving input CRS and Affine transform.",
            )
        with dl_col3:
            st.download_button(
                label="🖼️ Download PNG Preview",
                data=png_bytes,
                file_name="reconstructed_preview.png",
                mime="image/png",
                help="Rendered False Colour RGB PNG image.",
            )
    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_demo()
