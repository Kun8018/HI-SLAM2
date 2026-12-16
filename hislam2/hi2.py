import os
import cv2
import torch
import numpy as np
from lietorch import SE3

from modules.droid_net import DroidNet
from depth_video import DepthVideo
from motion_filter import MotionFilter
from track_frontend import TrackFrontend
from track_backend import TrackBackend
from util.trajectory_filler import PoseTrajectoryFiller
from util.utils import load_config

from collections import OrderedDict
from torch.multiprocessing import Process, Queue
from gs_backend import GSBackEnd
from pgo_buffer import PGOBuffer


class Hi2:
    def __init__(self, args):
        super(Hi2, self).__init__()
        self.load_weights(args.weights)
        self.config = config = load_config(args.config)
        self.args = args
        self.images = {}

        # store images, depth, poses, intrinsics (shared between processes)
        self.video = DepthVideo(config, args.image_size, args.buffer)

        # filter incoming frames so that there is enough motion
        self.filterx = MotionFilter(self.net, self.video, config["Tracking"]["motion_filter"])

        # frontend process
        self.frontend = TrackFrontend(self.net, self.video, config["Tracking"]["frontend"])

        # backend process
        self.backend = TrackBackend(self.net, self.video, config["Tracking"]["backend"])

        # Phase 2 ablation: optional GT pose (and optional GT depth / scale-aligned SLAM depth)
        self.use_gt_pose = getattr(args, "gt_pose", None) is not None
        self.use_gt_depth = getattr(args, "use_gt_depth", False)
        self.gt_depth_scale = getattr(args, "gt_depth_scale", 6553.5)
        self.gt_poses_cw = None
        self.gt_depth_files = None
        self._warned_no_gt_depth = False
        if self.use_gt_pose:
            gt_traj = np.loadtxt(args.gt_pose)
            gt_wc = torch.as_tensor(gt_traj[:, 1:8], dtype=torch.float32)
            self.gt_poses_cw = SE3(gt_wc).inv().data
            config["Training"]["fix_pose"] = True
            if getattr(args, "gtdepthdir", None) is not None:
                self.gt_depth_files = sorted(os.listdir(args.gtdepthdir))

        # Phase 3 E5/E7: optional high-res aligned prior depth fusion & pose-conditioned DA3
        self.use_prior_depth_fusion = config["Training"].get("use_prior_depth_fusion", False)
        self.prior_fusion_weight = config["Training"].get("prior_fusion_weight", 0.5)
        self.prior_fusion_sigma = config["Training"].get("prior_fusion_sigma", 0.15)
        self.use_da3_pose_cond = config["Training"].get("use_da3_pose_cond", False)
        self.da3_pose_window = config["Training"].get("da3_pose_window", 4)

        # 3dgs
        self.gs = GSBackEnd(config, self.args.output, args.gsvis)

        # post processor - fill in poses for non-keyframes
        self.traj_filler = PoseTrajectoryFiller(self.net, self.video)

        # visualizer
        if args.droidvis:
            from util.droid_visualization import droid_visualization
            self.visualizer = Process(target=droid_visualization, args=(self.video,))
            self.visualizer.start()

        # global PGBA backend
        self.pgba = config["Tracking"]["pgba"]["active"]
        if self.pgba:
            self.video.pgobuf = PGOBuffer(self.net, self.video, self.frontend, config["Tracking"]["pgba"])
            self.LC_data_queue = Queue()
            self.video.pgobuf.set_LC_data_queue(self.LC_data_queue)
            self.mp_backend = Process(target=self.video.pgobuf.spin)
            self.mp_backend.start()

    def load_weights(self, weights):
        """ load trained model weights """
        self.net = DroidNet()
        state_dict = OrderedDict([
            (k.replace("module.", ""), v) for (k, v) in torch.load(weights).items()])
        state_dict["update.weight.2.weight"] = state_dict["update.weight.2.weight"][:2]
        state_dict["update.weight.2.bias"] = state_dict["update.weight.2.bias"][:2]
        state_dict["update.delta.2.weight"] = state_dict["update.delta.2.weight"][:2]
        state_dict["update.delta.2.bias"] = state_dict["update.delta.2.bias"][:2]
        self.net.load_state_dict(state_dict)
        self.net.to("cuda:0").eval()

    def _load_gt_depths(self, frame_ids, H, W):
        gt_depths = []
        for fid in frame_ids.tolist():
            depth_path = os.path.join(self.args.gtdepthdir, self.gt_depth_files[fid])
            d = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float32) / self.gt_depth_scale
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_depths.append(torch.from_numpy(d))
        return torch.stack(gt_depths, dim=0)

    def _fuse_slam_and_prior_depth(self, disps_slam, disps_prior, images):
        """
        Align full-resolution monocular prior inverse depth to DROID-SLAM scale per keyframe
        using robust inlier affine fitting, then fuse with texture- & agreement-guided weights.
        """
        fused_depths = []
        w_max = float(self.prior_fusion_weight)
        sigma = float(self.prior_fusion_sigma)

        for i in range(disps_slam.shape[0]):
            d_s = disps_slam[i].float()      # [H, W]
            d_p = disps_prior[i].float()     # [H, W]
            valid = (d_s > 0.01) & (d_p > 0.01)
            if valid.sum() < 100:
                fused_depths.append(1.0 / d_s.clamp(min=0.01))
                continue

            x = d_p[valid]
            y = d_s[valid]
            # Robust initial scale via median ratio
            s0 = torch.median(y / x)
            res0 = torch.abs(s0 * x - y)
            mad = torch.median(res0).clamp(min=1e-4)
            inliers = res0 < (2.5 * mad)
            if inliers.sum() >= 50:
                xi = x[inliers]
                yi = y[inliers]
                xm = xi.mean()
                ym = yi.mean()
                denom = ((xi - xm) ** 2).sum().clamp(min=1e-8)
                s = (((xi - xm) * (yi - ym)).sum() / denom).clamp(min=1e-4)
                b = ym - s * xm
            else:
                s = s0.clamp(min=1e-4)
                b = torch.tensor(0.0, dtype=torch.float32)

            d_p_aligned = (s * d_p + b).clamp(min=0.01)

            # Texture-aware weight: higher prior weight on textureless flats, lower on rich texture
            gray = images[i].float().mean(dim=0) / 255.0  # [H, W]
            gx = torch.zeros_like(gray)
            gy = torch.zeros_like(gray)
            gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
            gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
            grad_sq = gx ** 2 + gy ** 2
            w_flat = torch.exp(-15.0 * grad_sq)

            # Agreement safety gate: fall back to SLAM if prior strongly contradicts DROID-SLAM
            rel_diff = torch.abs(d_p_aligned - d_s) / torch.maximum(d_p_aligned, d_s).clamp(min=0.01)
            w_agree = torch.exp(-(rel_diff ** 2) / (2.0 * sigma ** 2))

            # Blend weight in [0, w_max]; emphasize prior on flat walls + clean boundaries
            w_prior = w_max * (0.4 + 0.6 * w_flat) * w_agree
            w_prior = torch.where(valid, w_prior, torch.zeros_like(w_prior))

            d_fused = ((1.0 - w_prior) * d_s + w_prior * d_p_aligned).clamp(min=0.01)
            fused_depths.append(1.0 / d_fused)

        return torch.stack(fused_depths, dim=0)

    def _update_da3_pose_conditioned_prior(self, viz_idx_cpu):
        """
        Re-infer multi-view DA3-Base depth for keyframes in viz_idx_cpu conditioned on
        DROID-SLAM's BA-optimized extrinsics (w2c) and intrinsics, storing results into
        self.video.disps_prior_up.
        """
        filterx = getattr(self, "filterx", None)
        if filterx is None or getattr(filterx, "da3_dep", None) is None:
            return

        import torch.nn.functional as F
        da3_h, da3_w = 280, 504
        H, W = self.video.ht, self.video.wd
        sx, sy = da3_w / float(W), da3_h / float(H)
        mean = filterx.MEAN.view(1, 3, 1, 1)
        stdv = filterx.STDV.view(1, 3, 1, 1)
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        with torch.no_grad():
            for kf_i in viz_idx_cpu.tolist():
                start_k = max(0, kf_i - self.da3_pose_window + 1)
                win_ids = list(range(start_k, kf_i + 1))
                N = len(win_ids)
                if N < 2:
                    continue

                win_t = torch.tensor(win_ids, dtype=torch.long)
                imgs = self.video.images[win_t].to("cuda:0", dtype=torch.float32) / 255.0
                imgs = (imgs - mean) / stdv
                imgs_da3 = F.interpolate(imgs, size=(da3_h, da3_w), mode="bilinear", align_corners=False)
                x_mv = imgs_da3.unsqueeze(0)  # [1, N, 3, da3_h, da3_w]

                # World-to-camera extrinsics [1, N, 4, 4] normalized to first view (same as DA3 API)
                ex_t = SE3(self.video.poses[win_t.cuda()]).matrix().float().unsqueeze(0)
                t0_inv = torch.linalg.inv(ex_t[:, :1])
                ex_norm = ex_t @ t0_inv
                c2ws = torch.linalg.inv(ex_norm)
                dists = c2ws[..., :3, 3].norm(dim=-1)
                med_dist = torch.clamp(torch.median(dists), min=1e-1)
                ex_norm[..., :3, 3] = ex_norm[..., :3, 3] / med_dist

                # Intrinsics [1, N, 3, 3] scaled to (da3_w, da3_h)
                intr = (self.video.intrinsics[win_t.cuda()].float() * 8.0)  # [N, 4]: fx, fy, cx, cy
                in_t = torch.zeros((1, N, 3, 3), dtype=torch.float32, device="cuda:0")
                in_t[0, :, 0, 0] = intr[:, 0] * sx
                in_t[0, :, 1, 1] = intr[:, 1] * sy
                in_t[0, :, 0, 2] = intr[:, 2] * sx
                in_t[0, :, 1, 2] = intr[:, 3] * sy
                in_t[0, :, 2, 2] = 1.0

                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    da3_out = filterx.da3_dep(x_mv, extrinsics=ex_norm, intrinsics=in_t)

                pred_depth = da3_out["depth"][0, -1].float().unsqueeze(0).unsqueeze(0)
                depth_full = F.interpolate(pred_depth, size=(H, W), mode="bicubic", align_corners=False)
                depth_full = depth_full.clamp(min=0.05).squeeze()
                self.video.disps_prior_up[kf_i] = (1.0 / depth_full).cpu()

    def call_gs(self, viz_idx, dposes=None, dscale=None):
        tstamps = self.video.tstamp[viz_idx].to(device='cpu')
        poses = self.video.poses[viz_idx].to(device='cpu')
        viz_idx_cpu = viz_idx.cpu()
        if self.use_da3_pose_cond and dposes is None:
            self._update_da3_pose_conditioned_prior(viz_idx_cpu)
        images = self.video.images[viz_idx_cpu]
        disps_slam = self.video.disps_up[viz_idx_cpu]
        if self.use_prior_depth_fusion and not (self.use_gt_pose and self.use_gt_depth):
            disps_prior = self.video.disps_prior_up[viz_idx_cpu]
            depths = self._fuse_slam_and_prior_depth(disps_slam, disps_prior, images)
        else:
            depths = 1. / disps_slam

        if self.use_gt_pose:
            start = getattr(self.args, "start", 0)
            frame_ids = tstamps.long() + start
            poses = self.gt_poses_cw[frame_ids]
            dposes = None
            dscale = None
            if self.gt_depth_files is not None:
                gt_depths = self._load_gt_depths(frame_ids, depths.shape[-2], depths.shape[-1])
                if self.use_gt_depth:
                    depths = gt_depths
                else:
                    aligned_depths = depths.clone()
                    for i in range(depths.shape[0]):
                        valid = (gt_depths[i] > 0.01) & (depths[i] > 0.01)
                        if valid.any():
                            scale = torch.median(gt_depths[i][valid] / depths[i][valid])
                            aligned_depths[i] = depths[i] * scale
                    depths = aligned_depths
            elif not self._warned_no_gt_depth:
                print("[Warning] --gt_pose is set without --gtdepthdir; SLAM depth scale is NOT aligned to GT pose scale.")
                self._warned_no_gt_depth = True

        data = {'viz_idx':  viz_idx.to(device='cpu'),
                'tstamp':   tstamps,
                'poses':    poses,
                'images':   self.video.images[viz_idx.cpu()],
                'normals':  self.video.normals[viz_idx.cpu()],
                'depths':   depths,
                'intrinsics':   self.video.intrinsics[viz_idx].to(device='cpu') * 8,
                'pose_updates':  dposes.to(device='cpu') if dposes is not None else None,
                'scale_updates': dscale.to(device='cpu') if dscale is not None else None}
        self.gs.process_track_data(data)

    def track(self, tstamp, image, intrinsics=None, is_last=False):
        """ main thread - update map """

        with torch.no_grad():
            self.images[tstamp] = image

            # check there is enough motion
            self.filterx.track(tstamp, image, intrinsics, is_last)

            # local bundle adjustment
            viz_idx = self.frontend(is_last=is_last)

        if len(viz_idx) and self.pgba:
            dposes, dscale = self.video.pgobuf.run_pgba(self.LC_data_queue)
            if dposes is not None:
                self.call_gs(torch.arange(0, self.video.counter.value-1, device='cuda'), dposes[:-1], dscale[:-1])

        if len(viz_idx):
            self.call_gs(viz_idx)

    def terminate(self):
        """ terminate the visualization process, return poses [t, q] """
        self.video.ready.value = 1
        if self.pgba:
            dposes, dscale = self.video.pgobuf.run_pgba(self.LC_data_queue)
            if dposes is not None:
                self.call_gs(torch.arange(0, self.video.counter.value, device='cuda'), dposes, dscale)
            self.mp_backend.terminate()
        del self.frontend

        # check if new keyframes need to be added
        deltas = np.add.accumulate(self.filterx.deltas)
        d_covis = self.video.distance_covis(torch.arange(1, self.video.counter.value-1, device='cuda'))
        new_kfs = []
        for i in torch.arange(1, self.video.counter.value-1, device='cuda'):
            if d_covis[i-1] > self.config['Tracking']['backend']['covis_thresh']:
                delta = deltas[int(self.video.tstamp[i-1])] + (deltas[int(self.video.tstamp[i])] - deltas[int(self.video.tstamp[i-1])]) / 2
                ind1 = np.where(deltas > delta)[0][0]
                if ind1 not in self.video.tstamp:
                    new_kfs.append(ind1)
                delta = deltas[int(self.video.tstamp[i])] + (deltas[int(self.video.tstamp[i+1])] - deltas[int(self.video.tstamp[i])]) / 2
                ind2 = np.where(deltas > delta)[0][0]
                if ind2 not in self.video.tstamp:
                    new_kfs.append(ind2)
                print(f' - add new keyframe {ind1} and {ind2} for {self.video.tstamp[i].item()}')
        new_kfs = sorted(list(set(new_kfs)))

        # fill in poses for new keyframes
        for i in range(0, len(new_kfs), 10):
            new_kf = new_kfs[i:i+10]
            images = [self.images[i] for i in new_kf]
            Gs, gmap = self.traj_filler.fill(new_kf, images, return_fmap=True)
            inputs = torch.stack(images).cuda() / 255.0
            inputs = inputs.sub_(self.filterx.MEAN).div_(self.filterx.STDV)
            net, inp = self.filterx.context_encoder(inputs[:,[0]])
            for i, ind in enumerate(new_kf):
                place = (self.video.tstamp > ind).nonzero()[0].item()
                self.video.shift(place)
                depth, normal = self.filterx.prior_extractor(inputs[i])
                self.video[place] = (ind, images[i], Gs.data[i], self.video.disps[place].mean(), depth.cpu(), normal.cpu(), None, gmap[i], net[i,0], inp[i,0])
        del self.filterx

        # global bundle adjustment
        poses_pre = self.video.poses[:self.video.counter.value].clone()
        self.backend(4)
        self.backend(8)
        del self.backend
        poses_pos = self.video.poses[:self.video.counter.value].clone()
        dposes = SE3(poses_pos).inv() * SE3(poses_pre)
        dscale = torch.ones(self.video.counter.value, 1)
        torch.cuda.empty_cache()

        # final refinement
        self.call_gs(torch.arange(0, self.video.counter.value, device='cuda'), dposes, dscale)
        updated_poses = self.gs.finalize()
        self.video.poses[:self.video.counter.value] = torch.tensor(updated_poses[:,1:])

        if self.use_gt_pose:
            start = getattr(self.args, "start", 0)
            traj_full = SE3(self.gt_poses_cw[start:start + len(self.images)].cuda())
        else:
            traj_full = self.traj_filler(self.images)
        self.gs.eval_rendering(self.images, self.args.gtdepthdir, traj_full.matrix().data, self.video.tstamp[:self.video.counter.value].to(device='cpu'))
        return traj_full.inv().data.cpu().numpy()
