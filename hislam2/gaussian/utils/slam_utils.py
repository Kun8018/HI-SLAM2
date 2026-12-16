import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


def to_se3_vec(pose_mat):
    quat = R.from_matrix(pose_mat[:3, :3]).as_quat()
    return np.hstack((pose_mat[:3, 3], quat))


def skew_sym_mat(x):
    device = x.device
    dtype = x.dtype
    ssm = torch.zeros(3, 3, device=device, dtype=dtype)
    ssm[0, 1] = -x[2]
    ssm[0, 2] = x[1]
    ssm[1, 0] = x[2]
    ssm[1, 2] = -x[0]
    ssm[2, 0] = -x[1]
    ssm[2, 1] = x[0]
    return ssm


def SO3_exp(theta):
    device = theta.device
    dtype = theta.dtype

    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    I = torch.eye(3, device=device, dtype=dtype)
    if angle < 1e-5:
        return I + W + 0.5 * W2
    else:
        return (
            I
            + (torch.sin(angle) / angle) * W
            + ((1 - torch.cos(angle)) / (angle**2)) * W2
        )


def V(theta):
    dtype = theta.dtype
    device = theta.device
    I = torch.eye(3, device=device, dtype=dtype)
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    if angle < 1e-5:
        V = I + 0.5 * W + (1.0 / 6.0) * W2
    else:
        V = (
            I
            + W * ((1.0 - torch.cos(angle)) / (angle**2))
            + W2 * ((angle - torch.sin(angle)) / (angle**3))
        )
    return V


def SE3_exp(tau):
    dtype = tau.dtype
    device = tau.device

    rho = tau[:3]
    theta = tau[3:]
    R = SO3_exp(theta)
    t = V(theta) @ rho

    T = torch.eye(4, device=device, dtype=dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def update_pose(camera):
    tau = torch.cat([camera.cam_trans_delta, camera.cam_rot_delta], axis=0)

    T_w2c = torch.eye(4, device=tau.device)
    T_w2c[0:3, 0:3] = camera.R
    T_w2c[0:3, 3] = camera.T

    new_w2c = SE3_exp(tau) @ T_w2c

    new_R = new_w2c[0:3, 0:3]
    new_T = new_w2c[0:3, 3]

    camera.update_RT(new_R, new_T)
    camera.cam_rot_delta.data.fill_(0)
    camera.cam_trans_delta.data.fill_(0)


def depths_to_points(view, depthmap, world_frame):
    W, H = view.image_width, view.image_height
    fx = W / (2 * math.tan(view.FoVx / 2.))
    fy = H / (2 * math.tan(view.FoVy / 2.))
    intrins = torch.tensor([[fx, 0., W/2.], [0., fy, H/2.], [0., 0., 1.0]]).float().cuda()
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float() + 0.5, torch.arange(H, device='cuda').float() + 0.5, indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    if world_frame:
        c2w = (view.world_view_transform.T).inverse()
        rays_d = points @ intrins.inverse().T @ c2w[:3,:3].T
        rays_o = c2w[:3,3]
        points = depthmap.reshape(-1, 1) * rays_d + rays_o
    else:
        rays_d = points @ intrins.inverse().T
        points = depthmap.reshape(-1, 1) * rays_d
    return points


def depth_to_normal(view, depth, world_frame=False):
    """
        view: view camera
        depth: depthmap 
    """
    points = depths_to_points(view, depth, world_frame).reshape(*depth.shape[1:], 3)
    normal_map = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map[1:-1, 1:-1, :] = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    return normal_map, points


def image_gradient(image):
    # Compute image gradient using Scharr Filter
    c = image.shape[0]
    conv_y = torch.tensor(
        [[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32, device="cuda"
    )
    conv_x = torch.tensor(
        [[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=torch.float32, device="cuda"
    )
    normalizer = 1.0 / torch.abs(conv_y).sum()
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    img_grad_v = normalizer * torch.nn.functional.conv2d(
        p_img, conv_x.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = normalizer * torch.nn.functional.conv2d(
        p_img, conv_y.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    return img_grad_v[0], img_grad_h[0]


def image_gradient_mask(image, eps=0.01):
    # Compute image gradient mask
    c = image.shape[0]
    conv_y = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    conv_x = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    p_img = torch.abs(p_img) > eps
    img_grad_v = torch.nn.functional.conv2d(
        p_img.float(), conv_x.repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = torch.nn.functional.conv2d(
        p_img.float(), conv_y.repeat(c, 1, 1, 1), groups=c
    )

    return img_grad_v[0] == torch.sum(conv_x), img_grad_h[0] == torch.sum(conv_y)


def depth_reg(depth, gt_image, huber_eps=0.1, mask=None):
    mask_v, mask_h = image_gradient_mask(depth)
    if not (mask_v.any() and mask_h.any()):
        return depth.sum() * 0.0
    gray_grad_v, gray_grad_h = image_gradient(gt_image.mean(dim=0, keepdim=True))
    depth_grad_v, depth_grad_h = image_gradient(depth)
    gray_grad_v, gray_grad_h = gray_grad_v[mask_v], gray_grad_h[mask_h]
    depth_grad_v, depth_grad_h = depth_grad_v[mask_v], depth_grad_h[mask_h]

    w_h = torch.exp(-10 * gray_grad_h**2)
    w_v = torch.exp(-10 * gray_grad_v**2)
    err = (w_h * torch.abs(depth_grad_h)).mean() + (
        w_v * torch.abs(depth_grad_v)
    ).mean()
    return err


def get_loss_tracking(config, image, depth, opacity, viewpoint, initialization=False):
    if config["Training"]["monocular"]:
        return get_loss_tracking_rgb(config, image, depth, opacity, viewpoint)
    return get_loss_tracking_rgbd(config, image, depth, opacity, viewpoint)


def get_loss_tracking_rgb(config, image, depth, opacity, viewpoint):
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)
    rgb_pixel_mask = rgb_pixel_mask * viewpoint.grad_mask
    l1 = opacity * torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    return l1.mean()


def get_loss_tracking_rgbd(
    config, image, depth, opacity, viewpoint, initialization=False
):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95

    gt_depth = torch.from_numpy(viewpoint.depth).to(
        dtype=torch.float32, device=image.device
    )[None]
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    opacity_mask = (opacity > 0.95).view(*depth.shape)

    l1_rgb = get_loss_tracking_rgb(config, image, depth, opacity, viewpoint)
    depth_mask = depth_pixel_mask * opacity_mask
    l1_depth = torch.abs(depth * depth_mask - gt_depth * depth_mask)
    return alpha * l1_rgb + (1 - alpha) * l1_depth.mean()


def get_loss_normal(depth_mean, viewpoint, config=None):
    prior_normal = viewpoint.normal.cuda()
    prior_normal = prior_normal.reshape(3, *depth_mean.shape[-2:]).permute(1, 2, 0)
    prior_normal_normalized = torch.nn.functional.normalize(prior_normal, dim=-1)

    normal_mean, _ = depth_to_normal(viewpoint, depth_mean, world_frame=False)
    normal_error = 1 - (prior_normal_normalized * normal_mean).sum(dim=-1)
    valid_mask = prior_normal.norm(dim=-1) >= 0.2

    use_normal_conf = (
        config is not None
        and config.get("Training", {}).get("use_normal_conf", False)
    )
    if use_normal_conf:
        train_cfg = config["Training"]
        beta_img = train_cfg.get("normal_conf_beta_img", 15.0)
        sigma_cons = train_cfg.get("normal_conf_sigma", 0.5)

        with torch.no_grad():
            gt_image = viewpoint.original_image.cuda()
            gray_grad_v, gray_grad_h = image_gradient(gt_image.mean(dim=0, keepdim=True))
            img_grad_sq = (gray_grad_v ** 2 + gray_grad_h ** 2).squeeze(0)
            w_img = torch.exp(-beta_img * img_grad_sq)

            # Downweight pixels across depth discontinuities where finite-diff normals are invalid
            inv_d = torch.where(depth_mean > 0.01, 1.0 / depth_mean.clamp(min=0.01), torch.zeros_like(depth_mean))
            d_grad_v, d_grad_h = image_gradient(inv_d)
            d_grad = torch.sqrt(d_grad_v ** 2 + d_grad_h ** 2 + 1e-8).squeeze(0)
            w_disc = torch.exp(-5.0 * d_grad)

            # Conflict gate: suppress monocular normal prior where it strongly contradicts multi-view geometry
            e_detach = normal_error.detach().clamp(min=0.0)
            w_cons = torch.exp(-(e_detach ** 2) / (2.0 * sigma_cons ** 2))

            conf_weight = w_img * w_disc * w_cons * valid_mask.float()
        return (conf_weight * normal_error).mean()

    normal_error[~valid_mask] = 0
    return normal_error.mean()


def get_loss_mapping_rgb(config, image, depth, viewpoint):
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]

    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)
    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)

    return l1_rgb.mean()


def compute_multiview_depth_confidence(target_view, ref_views, sigma_rel=0.03):
    """
    Compute scale-invariant per-pixel multi-view depth consistency confidence in [0, 1].
    For each pixel in target_view, backproject its SLAM depth to 3D and project into each
    reference view; use max consistency across covisible neighbors (robust to partial occlusion).
    Pixels not covisible in any reference view keep neutral confidence 1.0.
    """
    if len(ref_views) == 0 or target_view.depth is None:
        return None

    with torch.no_grad():
        device = "cuda"
        d_src = target_view.depth.to(device=device, dtype=torch.float32)  # [H, W]
        H, W = d_src.shape
        valid_src = d_src > 0.01
        if not valid_src.any():
            return torch.ones((1, H, W), dtype=torch.float32, device=device)

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # Camera coordinates of target_view
        x_cam = (xx - target_view.cx) * d_src / target_view.fx
        y_cam = (yy - target_view.cy) * d_src / target_view.fy
        pts_cam = torch.stack([x_cam, y_cam, d_src], dim=-1).reshape(-1, 3)  # [H*W, 3]

        # World coordinates: P_w = R_src^T (P_cam - t_src)
        R_src = target_view.R.to(device=device, dtype=torch.float32)
        t_src = target_view.T.to(device=device, dtype=torch.float32)
        pts_w = (pts_cam - t_src.unsqueeze(0)) @ R_src  # (P - t) @ R == (R^T @ (P - t)^T)^T

        best_conf = torch.zeros((H, W), dtype=torch.float32, device=device)
        observed_any = torch.zeros((H, W), dtype=torch.bool, device=device)

        for ref in ref_views:
            if ref.depth is None:
                continue
            d_ref = ref.depth.to(device=device, dtype=torch.float32)  # [H, W]
            R_ref = ref.R.to(device=device, dtype=torch.float32)
            t_ref = ref.T.to(device=device, dtype=torch.float32)

            pts_ref = pts_w @ R_ref.t() + t_ref.unsqueeze(0)  # [H*W, 3]
            z_proj = pts_ref[:, 2].reshape(H, W)
            u_proj = (ref.fx * pts_ref[:, 0] / pts_ref[:, 2].clamp(min=1e-4) + ref.cx).reshape(H, W)
            v_proj = (ref.fy * pts_ref[:, 1] / pts_ref[:, 2].clamp(min=1e-4) + ref.cy).reshape(H, W)

            in_bounds = (
                valid_src
                & (z_proj > 0.01)
                & (u_proj >= 0.0) & (u_proj <= W - 1.0)
                & (v_proj >= 0.0) & (v_proj <= H - 1.0)
            )
            if not in_bounds.any():
                continue

            # Normalize coordinates to [-1, 1] for grid_sample (align_corners=True)
            grid_x = 2.0 * (u_proj / max(W - 1.0, 1.0)) - 1.0
            grid_y = 2.0 * (v_proj / max(H - 1.0, 1.0)) - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # [1, H, W, 2]

            d_sampled = torch.nn.functional.grid_sample(
                d_ref.unsqueeze(0).unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0).squeeze(0)

            valid_pair = in_bounds & (d_sampled > 0.01)
            if not valid_pair.any():
                continue

            rel_err = torch.abs(z_proj - d_sampled) / torch.maximum(z_proj, d_sampled).clamp(min=0.01)
            conf_pair = torch.exp(-(rel_err ** 2) / (2.0 * sigma_rel ** 2))
            conf_pair = torch.where(valid_pair, conf_pair, torch.zeros_like(conf_pair))

            best_conf = torch.maximum(best_conf, conf_pair)
            observed_any = observed_any | valid_pair

        # Unobserved pixels (newly explored area) keep neutral confidence 1.0
        mv_conf = torch.where(observed_any, best_conf, torch.ones_like(best_conf))
        return mv_conf.unsqueeze(0)  # [1, H, W]


def get_loss_mapping_rgbd(config, image, depth, viewpoint):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]

    gt_image = viewpoint.original_image.cuda()
    gt_depth = viewpoint.depth.to(dtype=torch.float32, device=image.device)[None]

    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*depth.shape)
    depth_pixel_mask = torch.logical_and(gt_depth > 0.01, depth > 0.01).view(*depth.shape)

    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask).mean()

    inv_depth = torch.where(depth_pixel_mask, 1.0 / depth.clamp(min=0.01), torch.zeros_like(depth))
    inv_gt_depth = torch.where(depth_pixel_mask, 1.0 / gt_depth.clamp(min=0.01), torch.zeros_like(gt_depth))
    depth_residual = torch.abs(inv_depth - inv_gt_depth)

    use_depth_conf = config.get("Training", {}).get("use_depth_conf", False)
    if use_depth_conf and depth_pixel_mask.any():
        train_cfg = config["Training"]
        beta_disc = train_cfg.get("depth_conf_beta_disc", 5.0)
        mad_mult = train_cfg.get("depth_conf_mad_mult", 2.0)

        with torch.no_grad():
            # 1. Downweight SLAM depth discontinuities / 1/8-upsampling flying pixels
            d_grad_v, d_grad_h = image_gradient(inv_gt_depth)
            d_grad = torch.sqrt(d_grad_v ** 2 + d_grad_h ** 2 + 1e-8)
            w_disc = torch.exp(-beta_disc * d_grad)

            # 2. Scale-invariant IRLS Cauchy robust weighting against SLAM depth outliers
            r_valid = depth_residual.detach()[depth_pixel_mask]
            tau = torch.clamp(mad_mult * torch.median(r_valid), min=0.02)
            w_rob = 1.0 / (1.0 + (depth_residual.detach() / tau) ** 2)

            w_depth = w_disc * w_rob * depth_pixel_mask.float()
            mv_conf = getattr(viewpoint, "mv_depth_conf", None)
            if mv_conf is not None and train_cfg.get("use_mv_depth_conf", False):
                w_depth = w_depth * mv_conf.to(device=w_depth.device, dtype=w_depth.dtype)
        l1_depth = (w_depth * depth_residual).mean()
    else:
        l1_depth = (depth_residual * depth_pixel_mask).mean()

    return alpha * l1_rgb + (1 - alpha) * l1_depth * 5


def get_median_depth(depth, opacity=None, mask=None, return_std=False):
    depth = depth.detach().clone()
    opacity = opacity.detach()
    valid = depth > 0
    if opacity is not None:
        valid = torch.logical_and(valid, opacity > 0.95)
    if mask is not None:
        valid = torch.logical_and(valid, mask)
    valid_depth = depth[valid]
    if return_std:
        return valid_depth.median(), valid_depth.std(), valid
    return valid_depth.median()
