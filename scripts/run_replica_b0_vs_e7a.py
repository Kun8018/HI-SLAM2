import ast
import json
import os
import subprocess
import sys

import numpy as np
import open3d as o3d


SCENES = ["room0", "room1", "room2", "office0", "office1", "office2", "office3", "office4"]
CALIB = "calib/replica.txt"
VOXEL_SIZE = "0.01"
WEIGHT = 2
WEIGHT_TAG = f"w{WEIGHT:.1f}"
REPORT_MD = "EXPERIMENT_LOG_replica8.md"


METHODS = [
    {
        "key": "B0",
        "name": "HI-SLAM2 Baseline",
        "config": "config/replica_config.yaml",
        "root": "outputs/replica_B0",
        "reuse": {"room0": "outputs/room0_steps4000"},
    },
    {
        "key": "E7a",
        "name": "Ours (4-view DA3 Fusion w=0.8 + Conf)",
        "config": "config/replica_exp7a_da3_fuse08.yaml",
        "root": "outputs/replica_E7a",
        "reuse": {"room0": "outputs/room0_E7a_da3_fuse08"},
    },
]


def run_cmd(cmd, env=None, log_path=None):
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    if log_path is not None:
        with open(log_path, "w") as f:
            subprocess.run(cmd, check=True, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True, env=env)


def run_and_eval_one(method, scene):
    seq = f"data/Replica/{scene}"
    gt_mesh = f"data/Replica/gt_mesh_culled/{scene}.ply"
    out = method["reuse"].get(scene, os.path.join(method["root"], scene))
    os.makedirs(out, exist_ok=True)

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")

    traj_full = os.path.join(out, "traj_full.txt")
    if not os.path.exists(traj_full):
        cmd = [
            sys.executable, "demo.py",
            "--imagedir", f"{seq}/colors",
            "--gtdepthdir", f"{seq}/depths",
            "--config", method["config"],
            "--calib", CALIB,
            "--output", out,
        ]
        run_cmd(cmd, env=env, log_path=os.path.join(out, "log.txt"))

    # 1. ATE & Sim3 alignment
    ape_txt = os.path.join(out, "ape.txt")
    evo_zip = os.path.join(out, "evo.zip")
    evo_dir = os.path.join(out, "evo")
    if not os.path.exists(ape_txt) or len(open(ape_txt).readlines()) < 10:
        if os.path.exists(evo_zip):
            os.remove(evo_zip)
        run_cmd(
            [
                "evo_ape", "tum", f"{seq}/traj_tum.txt", traj_full,
                "-vas", "--save_results", evo_zip, "--no_warnings",
            ],
            env=env,
            log_path=ape_txt,
        )
        os.makedirs(evo_dir, exist_ok=True)
        run_cmd(["unzip", "-qo", evo_zip, "-d", evo_dir], env=env)

    ate_cm = 0.0
    for line in open(ape_txt).readlines():
        if "rmse" in line:
            ate_cm = float(line.strip().split()[-1]) * 100.0
            break

    # 2. TSDF mesh extraction & Sim3 alignment
    mesh_raw = os.path.join(out, f"tsdf_mesh_{WEIGHT_TAG}.ply")
    if not os.path.exists(mesh_raw):
        run_cmd(
            [
                sys.executable, "tsdf_integrate.py",
                "--result", out,
                "--voxel_size", VOXEL_SIZE,
                "--weight", str(WEIGHT),
            ],
            env=env,
        )

    mesh_aligned = os.path.join(out, f"tsdf_mesh_{WEIGHT_TAG}_aligned.ply")
    if not os.path.exists(mesh_aligned):
        ply = o3d.io.read_triangle_mesh(mesh_raw)
        sim3 = np.load(os.path.join(evo_dir, "alignment_transformation_sim3.npy"))
        ply = ply.transform(sim3)
        o3d.io.write_triangle_mesh(mesh_aligned, ply)

    # 3. 3D geometric evaluation
    recon_txt = os.path.join(out, f"eval_recon_{WEIGHT_TAG}.txt")
    if not os.path.exists(recon_txt):
        run_cmd(
            [
                sys.executable, "scripts/eval_recon.py",
                mesh_aligned, gt_mesh,
                "--eval_3d",
                "--save", recon_txt,
            ],
            env=env,
        )

    recon = ast.literal_eval(open(recon_txt).read())
    render_json = os.path.join(out, "psnr", "after_opt", "final_result.json")
    render_res = json.load(open(render_json)) if os.path.exists(render_json) else {}

    return {
        "ate_cm": ate_cm,
        "acc": recon["mean precision"] * 100.0,
        "comp": recon["mean recall"] * 100.0,
        "comp_ratio": recon["recall"] * 100.0,
        "fscore": recon["f-score"] * 100.0,
        "psnr": render_res.get("mean_psnr", 0.0),
        "ssim": render_res.get("mean_ssim", 0.0),
        "lpips": render_res.get("mean_lpips", 0.0),
    }


def write_report(all_res):
    lines = [
        "# HI-SLAM2 Replica 全 8 场景对比实验报告（B0 vs E7a）",
        "",
        f"> 统一评测设置：`position_lr_max_steps = 4000`，TSDF `voxel_size = {VOXEL_SIZE}`, `weight = {WEIGHT:.1f}`，`eval_recon.py` (`dist_threshold = 0.05m`)。",
        "> - **B0**: HI-SLAM2 原始基线（Omnidata 先验 + 默认 Loss）",
        "> - **E7a**: 4-view DA3-Base 多视角先验 + 高分辨率仿射对齐融合 (`w=0.8`) + 深度/法线置信度加权",
        "",
        "---",
        "",
        "## 一、逐场景详细对比",
        "",
        "| 场景 | 方法 | ATE (cm) ↓ | Acc (cm) ↓ | Comp (cm) ↓ | Comp Ratio (<5cm) ↑ | F-score ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    completed_scenes = []
    for scene in SCENES:
        has_both = True
        for m in METHODS:
            k = m["key"]
            if scene in all_res.get(k, {}):
                r = all_res[k][scene]
                label = f"**{k}**" if k == "E7a" else k
                lines.append(
                    f"| {scene} | {label} | {r['ate_cm']:.3f} | {r['acc']:.2f} | {r['comp']:.2f} | "
                    f"{r['comp_ratio']:.2f}% | {r['fscore']:.2f}% | {r['psnr']:.3f} | {r['ssim']:.4f} | {r['lpips']:.4f} |"
                )
            else:
                has_both = False
        if has_both:
            completed_scenes.append(scene)

    if completed_scenes:
        lines.extend([
            "",
            f"## 二、平均指标汇总（已完成 {len(completed_scenes)}/{len(SCENES)} 场景）",
            "",
            "| 方法 | ATE (cm) ↓ | Acc (cm) ↓ | Comp (cm) ↓ | Comp Ratio (<5cm) ↑ | F-score ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        avgs = {}
        for m in METHODS:
            k = m["key"]
            vals = [all_res[k][s] for s in completed_scenes]
            avg = {field: float(np.mean([v[field] for v in vals])) for field in vals[0].keys()}
            avgs[k] = avg
            lines.append(
                f"| **{k}** ({m['name']}) | {avg['ate_cm']:.3f} | {avg['acc']:.2f} | {avg['comp']:.2f} | "
                f"{avg['comp_ratio']:.2f}% | {avg['fscore']:.2f}% | {avg['psnr']:.3f} | {avg['ssim']:.4f} | {avg['lpips']:.4f} |"
            )

        if "B0" in avgs and "E7a" in avgs:
            b, e = avgs["B0"], avgs["E7a"]
            lines.append(
                f"| **Δ (E7a - B0)** | {e['ate_cm']-b['ate_cm']:+.3f} | {e['acc']-b['acc']:+.2f} | "
                f"{e['comp']-b['comp']:+.2f} | {e['comp_ratio']-b['comp_ratio']:+.2f}% | "
                f"{e['fscore']-b['fscore']:+.2f}% | {e['psnr']-b['psnr']:+.3f} | "
                f"{e['ssim']-b['ssim']:+.4f} | {e['lpips']-b['lpips']:+.4f} |"
            )

    with open(REPORT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    all_res = {"B0": {}, "E7a": {}}
    for scene in SCENES:
        for m in METHODS:
            print(f"\n========== [{scene}] {m['key']}: {m['name']} ==========", flush=True)
            res = run_and_eval_one(m, scene)
            all_res[m["key"]][scene] = res
            write_report(all_res)
            print(
                f"-> [{scene} {m['key']}] ATE={res['ate_cm']:.3f}cm | Acc={res['acc']:.2f}cm | "
                f"Comp={res['comp']:.2f}cm | CR={res['comp_ratio']:.2f}% | F1={res['fscore']:.2f}% | PSNR={res['psnr']:.3f}",
                flush=True,
            )

    print("\n\nAll 8 Replica scenes completed! Report saved to", REPORT_MD, flush=True)


if __name__ == "__main__":
    main()
