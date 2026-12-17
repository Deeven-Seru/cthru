import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import runpy
    import shutil
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    mo.md(
        """
        # C-THRU: SAR-Conditioned Cloud Removal for Optical Satellite Imagery
        ### End-to-End Data Science Major Project Notebook (GitHub-Standalone / Marimo Cloud)

        **Project Scope:**
        1. **GitHub-Standalone Ingestion & SHA-256 Audit** — Clones `Deeven-Seru/cthru` and downloads `colab_pack.zip` from GitHub Releases (`v1.0`) — zero Drive, Kaggle, or local setup required.
        2. **Exploratory Data Analysis (EDA)** — Split distribution (`train`: 819, `val` Scene 108: 294, held-out `test` Scene 112) and multi-modal tile visualization (Cloudy Optical, Cloud Mask, SAR VV/VH, Clear Ground Truth).
        3. **Classical Baselines** — Evaluates non-deep baselines (`scripts/eval_baselines.py`) with bootstrap 95% confidence intervals.
        4. **Phase 4 Deep Learning Ablations** — Trains `SARConditionedUNet` (`L1 + 0.5*(1-SSIM)`, `float32`, gradient clipping `1.0`) across **3 seeds (`[42, 137, 2026]`)**:
           - **Ablation A (`unet_opt_mask`):** 4-channel `[B3_Green, B4_Red, B8_NIR, CloudMask]` (No SAR)
           - **Ablation B (`unet_sar_opt_mask`):** 6-channel `[B3_Green, B4_Red, B8_NIR, CloudMask, SAR_VV, SAR_VH]` (SAR-conditioned)
        5. **Learning Curves & Held-Out Test Evaluation** — Convergence plots, Scene 112 test evaluation (`scripts/eval_unet.py --split test --final-test`), and summary tables.
        """
    )
    return (
        Path,
        json,
        mo,
        np,
        os,
        pd,
        plt,
        runpy,
        shutil,
        subprocess,
        sys,
        torch,
        zipfile,
    )


@app.cell
def _(mo, torch):
    _gpu_info = (
        f"CUDA: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        if torch.cuda.is_available()
        else "CPU ONLY"
    )
    models_ui = mo.ui.multiselect(
        options=["unet_sar_opt_mask", "unet_opt_mask"],
        value=["unet_sar_opt_mask", "unet_opt_mask"],
        label="Ablation Models",
    )
    seeds_ui = mo.ui.slider(1, 3, value=3, step=1, label="Seeds (3 = full reportable [42, 137, 2026])")
    workers_ui = mo.ui.slider(0, 8, value=4, step=1, label="DataLoader Workers")
    run_final_test_ui = mo.ui.checkbox(value=True, label="Run Final Held-Out Test Evaluation (Scene 112) after training")
    quick_test_ui = mo.ui.checkbox(value=False, label="Quick Test (2 epochs, 1 seed — sanity check only)")
    setup_btn = mo.ui.run_button(label="1. Clone GitHub Repo, Download Data & Run EDA")
    train_btn = mo.ui.run_button(label="2. Run Full Training & Evaluation")

    mo.vstack([
        mo.md(f"**Detected Hardware:** `{_gpu_info}` | **Source:** `https://github.com/Deeven-Seru/cthru`"),
        models_ui,
        seeds_ui,
        workers_ui,
        run_final_test_ui,
        quick_test_ui,
        mo.hstack([setup_btn, train_btn]),
    ])
    return (
        models_ui,
        quick_test_ui,
        run_final_test_ui,
        seeds_ui,
        setup_btn,
        train_btn,
        workers_ui,
    )


@app.cell
def _(
    Path,
    mo,
    os,
    runpy,
    setup_btn,
    subprocess,
    sys,
    train_btn,
    zipfile,
):
    mo.stop(not (setup_btn.value or train_btn.value), mo.md("Click **1. Clone GitHub Repo, Download Data & Run EDA** to initialize."))

    _work_dir = Path("/workspace/cthru_run") if Path("/workspace").exists() else Path("./cthru_run").resolve()
    REPO_DIR = _work_dir / "CTHRU"
    PACK_DIR = _work_dir / "colab_pack"
    OUT_ROOT = _work_dir / "runs"
    RESULTS_DIR = _work_dir / "results"
    _pack_zip = _work_dir / "colab_pack.zip"
    for _d in (_work_dir, OUT_ROOT, RESULTS_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    # 1. Clone repo from GitHub
    _repo_url = "https://github.com/Deeven-Seru/cthru.git"
    if not (REPO_DIR / "scripts/train_unet.py").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", _repo_url, str(REPO_DIR)])
    else:
        subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])

    # 2. Download colab_pack.zip from GitHub Release v1.0
    _release_url = "https://github.com/Deeven-Seru/cthru/releases/download/v1.0/colab_pack.zip"
    if not (PACK_DIR / "pack_manifest.json").exists():
        if not _pack_zip.exists():
            subprocess.check_call(["curl", "-fL", _release_url, "-o", str(_pack_zip)])
        PACK_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(_pack_zip, "r") as _zf:
            _zf.extractall(PACK_DIR)

    # 3. Install pinned dependencies & editable package
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "rasterio==1.5.0", "pyyaml==6.0.3", "pandas==3.0.3", "scipy==1.17.1", "matplotlib==3.11.0",
    ])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(REPO_DIR)])
    os.chdir(REPO_DIR)
    if str(REPO_DIR / "src") not in sys.path:
        sys.path.insert(0, str(REPO_DIR / "src"))

    # 4. Verify pack SHA-256
    _mod = runpy.run_path("scripts/build_colab_pack.py")
    _verify_res = _mod["verify_colab_pack"](PACK_DIR)
    assert _verify_res["ok"], f"PACK VERIFICATION FAILED: {_verify_res['errors'][:5]}"

    mo.md(
        f"**Setup Complete (GitHub):** Cloned `Deeven-Seru/cthru` and verified "
        f"`{_verify_res['verified_files']}/{_verify_res['total_files']}` pack files "
        f"(Manifest SHA-256: `{_verify_res['pack_manifest_sha256'][:16]}...`)."
    )
    return OUT_ROOT, PACK_DIR, REPO_DIR, RESULTS_DIR


@app.cell
def _(PACK_DIR, json, mo, np, pd, plt):
    from cthru.data.dataset import SatelliteFusionDataset
    from cthru.data.preprocess import load_preprocess_config

    _splits = json.loads((PACK_DIR / "meta/splits.json").read_text())
    _manifest_df = pd.read_csv(PACK_DIR / "meta/manifest.csv")
    _pre_cfg = load_preprocess_config(PACK_DIR / "meta/preprocess.yaml")

    _split_rows = [
        {"split": _k, "tiles": len(_v)} for _k, _v in _splits.items() if isinstance(_v, list)
    ]

    _val_ds = SatelliteFusionDataset(
        manifest_csv=PACK_DIR / "meta/manifest.csv",
        split_pair_ids=[str(_p) for _p in _splits["val"][:4]],
        pack_dir=PACK_DIR,
        preprocess_config=_pre_cfg,
        augment=False,
        crop_size=None,
    )
    _sample = _val_ds[0]
    _cloudy_rgb = np.clip(_sample["cloudy_optical"].numpy().transpose(1, 2, 0), 0, 1)
    _clear_rgb = np.clip(_sample["clear_optical"].numpy().transpose(1, 2, 0), 0, 1)
    _cloud_mask = _sample["mask"].numpy()[0]
    _sar_vv = _sample["x"].numpy()[4]
    _sar_vh = _sample["x"].numpy()[5]

    _fig, _axes = plt.subplots(1, 5, figsize=(18, 3.6))
    _titles = ["Cloudy Optical (G/R/NIR)", "Cloud Mask", "SAR VV (norm)", "SAR VH (norm)", "Clear Ground Truth"]
    _imgs = [_cloudy_rgb, _cloud_mask, _sar_vv, _sar_vh, _clear_rgb]
    _cmaps = [None, "gray", "viridis", "viridis", None]
    for _ax, _t, _im, _cm in zip(_axes, _titles, _imgs, _cmaps):
        _ax.imshow(_im, cmap=_cm)
        _ax.set_title(_t, fontsize=10)
        _ax.axis("off")
    plt.tight_layout()

    mo.vstack([
        mo.md("## 1. Exploratory Data Analysis (SEN12MS-CR Pack)"),
        mo.ui.table(_split_rows),
        mo.md(
            f"**Manifest rows:** `{len(_manifest_df)}` | "
            f"**Preprocess:** SAR VV `[{_pre_cfg.sar_vv_db_min}, {_pre_cfg.sar_vv_db_max}] dB`, "
            f"VH `[{_pre_cfg.sar_vh_db_min}, {_pre_cfg.sar_vh_db_max}] dB`"
        ),
        _fig,
    ])
    return


@app.cell
def _(
    OUT_ROOT,
    PACK_DIR,
    REPO_DIR,
    RESULTS_DIR,
    mo,
    models_ui,
    os,
    quick_test_ui,
    run_final_test_ui,
    seeds_ui,
    subprocess,
    sys,
    train_btn,
    workers_ui,
):
    mo.stop(not train_btn.value, mo.md("Click **2. Run Full Training & Evaluation** to run baselines, training, and test evaluation."))

    os.chdir(REPO_DIR)

    subprocess.check_call([
        sys.executable, "-u", "scripts/eval_baselines.py",
        "--manifest", str(PACK_DIR / "meta/manifest.csv"),
        "--splits", str(PACK_DIR / "meta/splits.json"),
        "--preprocess-config", str(PACK_DIR / "meta/preprocess.yaml"),
        "--pack-dir", str(PACK_DIR),
        "--out-dir", str(RESULTS_DIR),
    ])

    _config_paths = {
        "unet_sar_opt_mask": "configs/unet_sar_opt_mask.yaml",
        "unet_opt_mask": "configs/unet_opt_mask.yaml",
    }
    for _model_name in models_ui.value:
        _cmd = [
            sys.executable, "-u", "scripts/train_unet.py",
            "--config", _config_paths[_model_name],
            "--pack-dir", str(PACK_DIR),
            "--out-root", str(OUT_ROOT),
            "--num-seeds", str(int(seeds_ui.value)),
            "--num-workers", str(int(workers_ui.value)),
            "--resume",
        ]
        if quick_test_ui.value:
            _cmd.append("--quick-test")
        print("=" * 80)
        print("TRAINING:", " ".join(_cmd))
        print("=" * 80)
        _proc = subprocess.Popen(_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert _proc.stdout is not None
        for _line in _proc.stdout:
            print(_line, end="", flush=True)
        if _proc.wait() != 0:
            raise RuntimeError(f"Training failed for {_model_name}")

    _eval_splits = ["val", "test"] if run_final_test_ui.value else ["val"]
    for _run_dir in sorted(OUT_ROOT.iterdir()):
        _best_ckpt = _run_dir / "checkpoints/best.pth"
        if not _best_ckpt.exists():
            continue
        for _sp in _eval_splits:
            _ev_cmd = [
                sys.executable, "-u", "scripts/eval_unet.py",
                "--run-dir", str(_run_dir),
                "--split", _sp,
                "--manifest", str(PACK_DIR / "meta/manifest.csv"),
                "--splits", str(PACK_DIR / "meta/splits.json"),
                "--preprocess-config", str(PACK_DIR / "meta/preprocess.yaml"),
                "--baselines-per-tile", str(RESULTS_DIR / "baselines_per_tile.csv"),
                "--pack-dir", str(PACK_DIR),
                "--out-dir", str(RESULTS_DIR / _run_dir.name / _sp),
            ]
            if _sp == "test":
                _ev_cmd.append("--final-test")
            subprocess.check_call(_ev_cmd)

    eval_done = True
    mo.md("**Training & Evaluation Complete!** Scroll down for learning curves and final test metrics.")
    return (eval_done,)


@app.cell
def _(OUT_ROOT, RESULTS_DIR, eval_done, mo, pd, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 4.5))
    _summary_rows = []
    for _csv_p in sorted(OUT_ROOT.rglob("train_log.csv")):
        _df = pd.read_csv(_csv_p)
        if _df.empty:
            continue
        _rid = _csv_p.parent.name
        _axes[0].plot(_df["epoch"], _df["val_loss"], label=_rid)
        _axes[1].plot(_df["epoch"], _df["val_comp_psnr_cloud"], label=_rid)
        _best = _df.sort_values("val_loss").iloc[0]
        _summary_rows.append({
            "run_id": _rid,
            "epochs": int(_df["epoch"].max()),
            "best_ep": int(_best["epoch"]),
            "best_val_loss": round(float(_best["val_loss"]), 5),
            "val_psnr_cloud_dB": round(float(_best["val_comp_psnr_cloud"]), 2),
            "val_ssim_cloud": round(float(_best["val_comp_ssim_cloud"]), 4),
        })

    _axes[0].set_title("Validation Loss (L1 + 0.5*(1-SSIM))")
    _axes[0].set_xlabel("Epoch")
    _axes[0].set_ylabel("val_loss")
    _axes[0].legend(fontsize=8)
    _axes[0].grid(alpha=0.3)

    _axes[1].set_title("Validation Cloud-Region PSNR (Composited)")
    _axes[1].set_xlabel("Epoch")
    _axes[1].set_ylabel("PSNR (dB)")
    _axes[1].legend(fontsize=8)
    _axes[1].grid(alpha=0.3)
    plt.tight_layout()

    _test_tables = []
    for _sum_csv in sorted(RESULTS_DIR.rglob("test/*summary*.csv")):
        _tdf = pd.read_csv(_sum_csv)
        _tdf.insert(0, "run_id", _sum_csv.parent.parent.name)
        _test_tables.append(_tdf)
    _test_df = pd.concat(_test_tables, ignore_index=True) if _test_tables else pd.DataFrame()

    mo.vstack([
        mo.md("## 2. Training Convergence & Validation Summary"),
        _fig,
        mo.ui.table(_summary_rows) if _summary_rows else mo.md("No runs yet."),
        mo.md("## 3. Held-Out Test Split Results (Scene 112)"),
        mo.ui.table(_test_df.to_dict("records")) if not _test_df.empty else mo.md("Test evaluation not run yet."),
    ])
    return


if __name__ == "__main__":
    app.run()
