import cv2
import torch
import lietorch
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import torch.nn.functional as F
import geom.projective_ops as pops

from modules.corr import CorrBlock
from torchvision import transforms
from midas.omnidata import OmnidataModel


def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


class MotionFilter:
    """ This class is used to filter incoming frames and extract features """

    def __init__(self, net, video, config, device="cuda:0"):
        
        # split net modules
        self.cnet = net.cnet
        self.fnet = net.fnet
        self.update = net.update

        self.video = video
        self.thresh = config["thresh"]
        self.init_thresh = config["init_thresh"] if "init_thresh" in config else self.thresh
        self.device = device

        self.count = 0
        self.omni_dep = None
        self.omni_normal = None
        self.dav2_dep = None
        self.da3_dep = None
        self.da3_img_buf = []
        self.depth_prior_type = config.get("depth_prior", "omnidata")
        self.dav2_model_id = config.get(
            "dav2_model_id", "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
        )
        self.da3_model_name = config.get("da3_model_name", "da3-base")
        self.da3_repo_id = config.get("da3_repo_id", "depth-anything/DA3-BASE")
        self.da3_window = config.get("da3_window", 4)
        self.deltas = [0]

        self.skip_blur = config["skip_blur"]
        self.cache = [None]*5
        self.shapeness = [0]*5

        # mean, std for image normalization
        self.MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
        self.STDV = torch.as_tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]
        
    @torch.cuda.amp.autocast(enabled=True)
    def context_encoder(self, image):
        """ context features """
        net, inp = self.cnet(image).split([128,128], dim=2)
        return net.tanh().squeeze(0), inp.relu().squeeze(0)

    @torch.cuda.amp.autocast(enabled=True)
    def feature_encoder(self, image):
        """ features for correlation volume """
        return self.fnet(image).squeeze(0)

    @torch.cuda.amp.autocast(enabled=True)
    @torch.no_grad()
    def prior_extractor(self, im_tensor):
        input_size = im_tensor.shape[-2:]
        if im_tensor.ndim == 3:
            im_tensor = im_tensor.unsqueeze(0)
        im_tensor_cuda = im_tensor.cuda()

        if self.omni_normal is None:
            self.omni_normal = OmnidataModel('normal', 'pretrained_models/omnidata_dpt_normal_v2.ckpt', device="cuda:0")

        im_512 = F.interpolate(im_tensor_cuda, size=(512, 512), mode='bilinear', align_corners=False)

        if self.depth_prior_type == "dav2_metric_indoor":
            if self.dav2_dep is None:
                from transformers import AutoModelForDepthEstimation
                self.dav2_dep = AutoModelForDepthEstimation.from_pretrained(self.dav2_model_id).to("cuda:0").eval()
            im_518 = F.interpolate(im_tensor_cuda, size=(518, 518), mode='bilinear', align_corners=False)
            pred_depth = self.dav2_dep(pixel_values=im_518).predicted_depth
            if pred_depth.ndim == 3:
                pred_depth = pred_depth.unsqueeze(1)
            depth = F.interpolate(pred_depth.float(), size=input_size, mode='bicubic', align_corners=False)
            depth = depth.clamp(min=0.05).squeeze()
        elif self.depth_prior_type == "da3":
            if self.da3_dep is None:
                import os
                import sys
                da3_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thirdparty", "depth-anything-3", "src"))
                if da3_src not in sys.path:
                    sys.path.insert(0, da3_src)
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file
                from depth_anything_3.cfg import create_object, load_config as da3_load_config
                from depth_anything_3.registry import MODEL_REGISTRY

                self.da3_dep = create_object(da3_load_config(MODEL_REGISTRY[self.da3_model_name]))
                ckpt_path = hf_hub_download(self.da3_repo_id, "model.safetensors")
                sd = load_file(ckpt_path)
                sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
                self.da3_dep.load_state_dict(sd, strict=False)
                self.da3_dep = self.da3_dep.to("cuda:0").eval()

            # Resize preserving aspect ratio to multiples of 14 (280 x 504 for 336 x 640)
            im_da3 = F.interpolate(im_tensor_cuda, size=(280, 504), mode='bilinear', align_corners=False)
            self.da3_img_buf.append(im_da3.cpu())
            if len(self.da3_img_buf) > self.da3_window:
                self.da3_img_buf.pop(0)
            x_mv = torch.cat(self.da3_img_buf, dim=0).unsqueeze(0).to("cuda:0")  # [1, N, 3, 280, 504]
            autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                da3_out = self.da3_dep(x_mv)
            pred_depth = da3_out["depth"][0, -1].float().unsqueeze(0).unsqueeze(0)  # [1, 1, 280, 504]
            depth = F.interpolate(pred_depth, size=input_size, mode='bicubic', align_corners=False)
            depth = depth.clamp(min=0.05).squeeze()
        else:
            if self.omni_dep is None:
                self.omni_dep = OmnidataModel('depth', 'pretrained_models/omnidata_dpt_depth_v2.ckpt', device="cuda:0")
            depth = self.omni_dep(im_512)[None] * 50
            depth = F.interpolate(depth, input_size, mode='bicubic')
            depth = depth.float().squeeze()

        normal = self.omni_normal(im_512) * 2.0 - 1.0
        normal = F.interpolate(normal, input_size, mode='bicubic')
        normal = normal.float().squeeze()
        return depth, normal

    @torch.cuda.amp.autocast(enabled=True)
    @torch.no_grad()
    def track(self, tstamp, image, intrinsics=None, is_last=False):
        """ main update operation - run on every frame in video """

        Id = lietorch.SE3.Identity(1,).data.squeeze()
        ht = image.shape[-2] // 8
        wd = image.shape[-1] // 8
        intrinsics[:,:4] /= 8.0

        s = sharpness(image[0].permute(1,2,0).cpu().numpy())

        # normalize images
        inputs = image[None].to(self.device) / 255.0
        inputs = inputs.sub_(self.MEAN).div_(self.STDV)

        # extract features
        gmap = self.feature_encoder(inputs)

        ### always add first frame to the depth video ###
        if self.video.counter.value == 0:
            depth, normal = self.prior_extractor(inputs[0])
            net, inp = self.context_encoder(inputs[:,[0]])
            self.net, self.inp, self.fmap = net, inp, gmap
            self.video.append(tstamp, image[0], None, 1.0, depth, normal, intrinsics, gmap, net[0], inp[0])

        ### only add new frame if there is enough motion ###
        else:                
            # index correlation volume
            coords0 = pops.coords_grid(ht, wd, device=self.device)[None,None]
            corr = CorrBlock(self.fmap[None,[0]], gmap[None,[0]])(coords0)

            # approximate flow magnitude using 1 update iteration
            _, delta, weight = self.update(self.net[None], self.inp[None], corr)

            self.deltas.append(delta.norm(dim=-1).mean().item())
            # check motion magnitue / add new frame to video
            thresh = self.init_thresh if not self.video.is_initialized else self.thresh
            if delta.norm(dim=-1).mean().item() > thresh or is_last:
                index_min = np.argmax(self.shapeness)
                if self.skip_blur and self.shapeness[index_min] > s:
                    tstamp, image, intrinsics, gmap, inputs = self.cache[index_min]
                self.shapeness = [0]*5
                self.cache = [None]*5

                depth, normal = self.prior_extractor(inputs[0])
                self.count = 0
                net, inp = self.context_encoder(inputs[:,[0]])
                self.net, self.inp, self.fmap = net, inp, gmap
                self.video.append(tstamp, image[0], None, None, depth, normal, intrinsics, gmap, net[0], inp[0])

            else:
                self.shapeness[tstamp%5] = s
                self.cache[tstamp%5] = [tstamp, image, intrinsics, gmap, inputs]
                self.count += 1
