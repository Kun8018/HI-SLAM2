import ast
import json
import os
import subprocess
import sys

import numpy as np
import open3d as o3d


SEQ = "data/Replica/room0"
GT_MESH = "data/Replica/gt_mesh_culled/room0.ply"
CALIB = "calib/replica.txt"
WEIGHT = 2
WEIGHT_TAG = f"w{WEIGHT:.1f}"


EXPERIMENTS = [
    {
        "id": "B0",
        "desc": "Baseline (steps4000)",
        "out": "outputs/room0_steps4000",
        "run_demo": False,
        "gt_pose": False,
    },
    {
        "id": "B1a",
        "desc": "GT Pose + Aligned SLAM Depth",
        "out": "outputs/room0_B1a_gtpose_slamdepth",
        "run_demo": True,
        "gt_pose": True,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--gt_pose", f"{SEQ}/traj_tum.txt",
            "--config", "config/replica_config.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_B1a_gtpose_slamdepth",
        ],
    },
    {
        "id": "B1b",
        "desc": "GT Pose + GT Depth",
        "out": "outputs/room0_B1b_gtpose_gtdepth",
        "run_demo": True,
        "gt_pose": True,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--gt_pose", f"{SEQ}/traj_tum.txt",
            "--use_gt_depth",
            "--config", "config/replica_config.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_B1b_gtpose_gtdepth",
        ],
    },
    {
        "id": "E1",
        "desc": "Mono SLAM + Flat Scale + depth_reg",
        "out": "outputs/room0_E1_flat_depthreg",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp1_flat_depthreg.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E1_flat_depthreg",
        ],
    },
    {
        "id": "E2a",
        "desc": "Mono SLAM + Depth/Normal Conf Weight",
        "out": "outputs/room0_E2a_conf_mono",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp2_conf_weight.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E2a_conf_mono",
        ],
    },
    {
        "id": "E2b",
        "desc": "GT Pose + Aligned SLAM Depth + Conf Weight",
        "out": "outputs/room0_E2b_conf_gtpose",
        "run_demo": True,
        "gt_pose": True,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--gt_pose", f"{SEQ}/traj_tum.txt",
            "--config", "config/replica_exp2_conf_weight.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E2b_conf_gtpose",
        ],
    },
    {
        "id": "E3a",
        "desc": "Mono SLAM + MV Consistency & Init Filter",
        "out": "outputs/room0_E3a_mv_mono",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp3_mv_consistency.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E3a_mv_mono",
        ],
    },
    {
        "id": "E3b",
        "desc": "GT Pose + Aligned SLAM Depth + MV Consistency",
        "out": "outputs/room0_E3b_mv_gtpose",
        "run_demo": True,
        "gt_pose": True,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--gt_pose", f"{SEQ}/traj_tum.txt",
            "--config", "config/replica_exp3_mv_consistency.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E3b_mv_gtpose",
        ],
    },
    {
        "id": "E4a",
        "desc": "Mono SLAM + DA2 Metric Indoor Depth",
        "out": "outputs/room0_E4a_dav2_only",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp4a_dav2_only.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E4a_dav2_only",
        ],
    },
    {
        "id": "E4b",
        "desc": "Mono SLAM + DA2 Depth + E2 Conf Weight",
        "out": "outputs/room0_E4b_dav2_conf",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp4b_dav2_conf.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E4b_dav2_conf",
        ],
    },
    {
        "id": "E5a",
        "desc": "Mono SLAM + DA2 High-Res Fusion (w=0.5) + Conf",
        "out": "outputs/room0_E5a_da2_fuse05",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp5a_da2_fuse05.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E5a_da2_fuse05",
        ],
    },
    {
        "id": "E5b",
        "desc": "Mono SLAM + DA2 High-Res Fusion (w=0.8) + Conf",
        "out": "outputs/room0_E5b_da2_fuse08",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp5b_da2_fuse08.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E5b_da2_fuse08",
        ],
    },
    {
        "id": "E6a",
        "desc": "Mono SLAM + DA3-Base (4-view) + Conf",
        "out": "outputs/room0_E6a_da3_mv_conf",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp6a_da3_mv_conf.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E6a_da3_mv_conf",
        ],
    },
    {
        "id": "E6b",
        "desc": "Mono SLAM + DA3-Base (4-view) High-Res Fusion (w=0.5) + Conf",
        "out": "outputs/room0_E6b_da3_mv_fuse05",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp6b_da3_mv_fuse05.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E6b_da3_mv_fuse05",
        ],
    },
    {
        "id": "E7a",
        "desc": "Mono SLAM + DA3-Base (4-view) High-Res Fusion (w=0.8) + Conf",
        "out": "outputs/room0_E7a_da3_fuse08",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp7a_da3_fuse08.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E7a_da3_fuse08",
        ],
    },
    {
        "id": "E7b",
        "desc": "Mono SLAM + Pose-Cond DA3-Base (4-view) Fusion (w=0.5) + Conf",
        "out": "outputs/room0_E7b_da3_posecond_fuse05",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp7b_da3_posecond_fuse05.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E7b_da3_posecond_fuse05",
        ],
    },
    {
        "id": "E7c",
        "desc": "Mono SLAM + Pose-Cond DA3-Base (4-view) Fusion (w=0.8) + Conf",
        "out": "outputs/room0_E7c_da3_posecond_fuse08",
        "run_demo": True,
        "gt_pose": False,
        "cmd": [
            sys.executable, "demo.py",
            "--imagedir", f"{SEQ}/colors",
            "--gtdepthdir", f"{SEQ}/depths",
            "--config", "config/replica_exp7c_da3_posecond_fuse08.yaml",
            "--calib", CALIB,
            "--output", "outputs/room0_E7c_da3_posecond_fuse08",
        ],
    },
]


def run_cmd(cmd, env=None, log_path=None):
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    if log_path is not None:
        with open(log_path, "w") as f:
            subprocess.run(cmd, check=True, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True, env=env)


def evaluate_experiment(exp):
    out = exp["out"]
    os.makedirs(out, exist_ok=True)
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")

    traj_full = os.path.join(out, "traj_full.txt")
    if exp["run_demo"] and not os.path.exists(traj_full):
        run_cmd(exp["cmd"], env=env, log_path=os.path.join(out, "log.txt"))

    if not os.path.exists(traj_full):
        print(f"[SKIP] {exp['id']}: {traj_full} not found", flush=True)
        return None

    # 1. ATE & Sim3 alignment (only needed for monocular SLAM runs; GT pose is already aligned)
    ate_cm = 0.0
    if not exp["gt_pose"]:
        ape_txt = os.path.join(out, "ape.txt")
        evo_zip = os.path.join(out, "evo.zip")
        evo_dir = os.path.join(out, "evo")
        if not os.path.exists(ape_txt) or len(open(ape_txt).readlines()) < 10:
            if os.path.exists(evo_zip):
                os.remove(evo_zip)
            run_cmd(
                [
                    "evo_ape", "tum", f"{SEQ}/traj_tum.txt", traj_full,
                    "-vas", "--save_results", evo_zip, "--no_warnings",
                ],
                env=env,
                log_path=ape_txt,
            )
            os.makedirs(evo_dir, exist_ok=True)
            run_cmd(["unzip", "-qo", evo_zip, "-d", evo_dir], env=env)
        for line in open(ape_txt).readlines():
            if "rmse" in line:
                ate_cm = float(line.strip().split()[-1]) * 100.0
                break

    # 2. TSDF mesh extraction
    mesh_raw = os.path.join(out, f"tsdf_mesh_{WEIGHT_TAG}.ply")
    if not os.path.exists(mesh_raw):
        run_cmd(
            [
                sys.executable, "tsdf_integrate.py",
                "--result", out,
                "--voxel_size", "0.01",
                "--weight", str(WEIGHT),
            ],
            env=env,
        )

    if exp["gt_pose"]:
        mesh_eval = mesh_raw
    else:
        mesh_eval = os.path.join(out, f"tsdf_mesh_{WEIGHT_TAG}_aligned.ply")
        if not os.path.exists(mesh_eval):
            ply = o3d.io.read_triangle_mesh(mesh_raw)
            sim3 = np.load(os.path.join(out, "evo", "alignment_transformation_sim3.npy"))
            ply = ply.transform(sim3)
            o3d.io.write_triangle_mesh(mesh_eval, ply)

    # 3. 3D geometric evaluation
    recon_txt = os.path.join(out, f"eval_recon_{WEIGHT_TAG}.txt")
    if not os.path.exists(recon_txt):
        run_cmd(
            [
                sys.executable, "scripts/eval_recon.py",
                mesh_eval, GT_MESH,
                "--eval_3d",
                "--save", recon_txt,
            ],
            env=env,
        )

    recon = ast.literal_eval(open(recon_txt).read())
    render_json = os.path.join(out, "psnr", "after_opt", "final_result.json")
    render_res = json.load(open(render_json)) if os.path.exists(render_json) else {}

    return {
        "id": exp["id"],
        "desc": exp["desc"],
        "ate_cm": None if exp["gt_pose"] else ate_cm,
        "acc": recon["mean precision"] * 100.0,
        "comp": recon["mean recall"] * 100.0,
        "comp_ratio": recon["recall"] * 100.0,
        "fscore": recon["f-score"] * 100.0,
        "psnr": render_res.get("mean_psnr"),
        "ssim": render_res.get("mean_ssim"),
        "lpips": render_res.get("mean_lpips"),
    }


def main():
    results = []
    for exp in EXPERIMENTS:
        print(f"\n========== {exp['id']}: {exp['desc']} ==========", flush=True)
        res = evaluate_experiment(exp)
        if res is not None:
            results.append(res)

    print("\n\n=== Replica room0 Ablation Summary ===", flush=True)
    header = "| Exp | Setup | ATE (cm) ↓ | Acc (cm) ↓ | Comp (cm) ↓ | Comp Ratio (<5cm) ↑ | F-score ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |"
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    print(header)
    print(sep)
    for r in results:
        ate_s = "—" if r["ate_cm"] is None else f"{r['ate_cm']:.3f}"
        psnr_s = "—" if r["psnr"] is None else f"{r['psnr']:.3f}"
        ssim_s = "—" if r["ssim"] is None else f"{r['ssim']:.4f}"
        lpips_s = "—" if r["lpips"] is None else f"{r['lpips']:.4f}"
        print(
            f"| **{r['id']}** | {r['desc']} | {ate_s} | {r['acc']:.2f} | {r['comp']:.2f} | "
            f"{r['comp_ratio']:.2f}% | {r['fscore']:.2f}% | {psnr_s} | {ssim_s} | {lpips_s} |"
        )


if __name__ == "__main__":
    main()
