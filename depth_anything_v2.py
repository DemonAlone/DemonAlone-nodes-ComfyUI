import contextlib
import io
import logging
import math
import os
import re
import sys
import time
import uuid

import av
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest._input_impl.video_types import VideoFromFile
from transformers import (
    DepthAnythingConfig,
    DepthAnythingForDepthEstimation,
    Dinov2Config,
)

logger = logging.getLogger(__name__)

try:
    from comfy.utils import ProgressBar
except ImportError:
    logger.debug("comfy.utils.ProgressBar unavailable; progress bar disabled", exc_info=True)
    ProgressBar = None

try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    logger.debug("safetensors not installed; .safetensors loading disabled", exc_info=True)
    load_safetensors = None

def _fallback_torch_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fallback_soft_empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


try:
    from comfy.model_management import get_torch_device, soft_empty_cache
except ImportError:
    logger.debug("comfy.model_management unavailable; using plain torch helpers", exc_info=True)
    get_torch_device = _fallback_torch_device
    soft_empty_cache = _fallback_soft_empty_cache

_MODELS_DIR = os.path.join(folder_paths.models_dir, "geometry_estimation")
os.makedirs(_MODELS_DIR, exist_ok=True)
_WEIGHT_EXT = (".safetensors", ".pth", ".pt", ".bin")

# (hidden_size, num_hidden_layers, num_attention_heads, out_indices, neck_hidden_sizes, fusion_hidden_size)
_VIT_SPECS = {
    384: (12, 6, [3, 6, 9, 12], [48, 96, 192, 384], 64),     # ViT-S
    768: (12, 12, [3, 6, 9, 12], [96, 192, 384, 768], 128),  # ViT-B
    1024: (24, 16, [5, 12, 18, 24], [256, 512, 1024, 1024], 256),  # ViT-L
    1536: (40, 24, [10, 20, 30, 40], [1536, 1536, 1536, 1536], 384),  # ViT-G
}

def _calc_vit_size(orig_h: int, orig_w: int, max_res: int) -> tuple[int, int]:
    """Compute aspect-preserving (in_h, in_w) rounded to multiples of 14, bounded by max_res on the longest side."""
    target_long = max(224, (max_res // 14) * 14)
    scale = target_long / max(orig_h, orig_w)
    in_h = max(224, round((orig_h * scale) / 14) * 14)
    in_w = max(224, round((orig_w * scale) / 14) * 14)
    return in_h, in_w
def _list_local_models():
    items = []
    for root, _, files in os.walk(_MODELS_DIR):
        for fname in files:
            if fname.lower().endswith(_WEIGHT_EXT):
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, _MODELS_DIR)
                items.append(rel_path)
    return sorted(items) or ["(Please place .safetensors/.pth in models/geometry_estimation)"]


def _read_raw_state_dict(path):
    if path.lower().endswith(".safetensors"):
        if load_safetensors is None:
            raise RuntimeError("To load .safetensors, install the safetensors package.")
        sd = load_safetensors(path, device="cpu")
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("state_dict", "model", "module"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    return sd


def _convert_raw_da_v2_state_dict(raw_sd):
    converted = {}
    qkv_buf = {}

    for orig_k, v in raw_sd.items():
        k = orig_k
        k = k.removeprefix("module.")

        # DINOv2 Encoder (pretrained.* -> backbone.*)
        if k.startswith("pretrained."):
            sub = k[len("pretrained."):]
            if sub == "cls_token":
                converted["backbone.embeddings.cls_token"] = v
                continue
            if sub == "pos_embed":
                converted["backbone.embeddings.position_embeddings"] = v
                continue
            if sub == "mask_token":
                converted["backbone.embeddings.mask_token"] = v
                continue
            if sub.startswith("patch_embed.proj."):
                suffix = sub.split("patch_embed.proj.", 1)[1]
                converted[f"backbone.embeddings.patch_embeddings.projection.{suffix}"] = v
                continue
            if sub.startswith("norm."):
                suffix = sub.split("norm.", 1)[1]
                converted[f"backbone.layernorm.{suffix}"] = v
                continue

            m = re.match(r"^blocks\.(\d+)\.(.+)$", sub)
            if m:
                idx, rest = m.group(1), m.group(2)
                base = f"backbone.encoder.layer.{idx}"
                if rest.startswith("norm1."):
                    converted[f"{base}.norm1.{rest[6:]}"] = v
                elif rest.startswith("norm2."):
                    converted[f"{base}.norm2.{rest[6:]}"] = v
                elif rest == "ls1.gamma":
                    converted[f"{base}.layer_scale1.lambda1"] = v
                elif rest == "ls2.gamma":
                    converted[f"{base}.layer_scale2.lambda1"] = v
                elif rest.startswith("mlp.fc1."):
                    converted[f"{base}.mlp.fc1.{rest[8:]}"] = v
                elif rest.startswith("mlp.fc2."):
                    converted[f"{base}.mlp.fc2.{rest[8:]}"] = v
                elif rest.startswith("attn.proj."):
                    converted[f"{base}.attention.o_proj.{rest[10:]}"] = v
                elif rest in ("attn.qkv.weight", "attn.qkv.bias"):
                    kind = rest.split(".")[-1]
                    qkv_buf.setdefault(idx, {})[kind] = v
                continue

        # DPT Head (depth_head.* -> neck.* / head.*)
        if k.startswith("depth_head."):
            sub = k[len("depth_head."):]
            m = re.match(r"^projects\.(\d+)\.(weight|bias)$", sub)
            if m:
                converted[f"neck.reassemble_stage.layers.{m.group(1)}.projection.{m.group(2)}"] = v
                continue
            m = re.match(r"^resize_layers\.(\d+)\.(weight|bias)$", sub)
            if m:
                converted[f"neck.reassemble_stage.layers.{m.group(1)}.resize.{m.group(2)}"] = v
                continue
            m = re.match(r"^scratch\.layer(\d+)_rn\.weight$", sub)
            if m:
                idx = int(m.group(1)) - 1
                converted[f"neck.convs.{idx}.weight"] = v
                continue
            m = re.match(r"^scratch\.refinenet(\d+)\.(.+)$", sub)
            if m:
                # In DepthAnything (HF) refinenet4 -> fusion_stage.layers.0 ... refinenet1 -> layers.3
                stage_idx = 4 - int(m.group(1))
                rest = m.group(2)
                base = f"neck.fusion_stage.layers.{stage_idx}"
                rest = rest.replace("resConfUnit1.", "residual_layer1.")
                rest = rest.replace("resConfUnit2.", "residual_layer2.")
                rest = rest.replace("conv1.", "convolution1.")
                rest = rest.replace("conv2.", "convolution2.")
                rest = rest.replace("out_conv.", "projection.")
                converted[f"{base}.{rest}"] = v
                continue
            m = re.match(r"^scratch\.output_conv1\.(weight|bias)$", sub)
            if m:
                converted[f"head.conv1.{m.group(1)}"] = v
                continue
            m = re.match(r"^scratch\.output_conv2\.0\.(weight|bias)$", sub)
            if m:
                converted[f"head.conv2.{m.group(1)}"] = v
                continue
            m = re.match(r"^scratch\.output_conv2\.2\.(weight|bias)$", sub)
            if m:
                converted[f"head.conv3.{m.group(1)}"] = v
                continue

    for idx, pair in qkv_buf.items():
        base = f"backbone.encoder.layer.{idx}.attention"
        for kind, tensor in pair.items():
            q, k, v = tensor.chunk(3, dim=0)
            converted[f"{base}.q_proj.{kind}"] = q.contiguous()
            converted[f"{base}.k_proj.{kind}"] = k.contiguous()
            converted[f"{base}.v_proj.{kind}"] = v.contiguous()

    return converted


def _build_config_from_state_dict(sd):
    proj_w = sd.get("backbone.embeddings.patch_embeddings.projection.weight")
    if proj_w is None:
        raise ValueError("Could not determine embedding size (no patch_embed.proj.weight).")
    hidden_size = int(proj_w.shape[0])
    if hidden_size not in _VIT_SPECS:
        raise ValueError(f"Unsupported hidden_size={hidden_size} for Depth Anything V2.")

    num_layers, num_heads, out_indices, neck_sizes, fusion_size = _VIT_SPECS[hidden_size]
    out_features = [f"stage{i}" for i in out_indices]

    backbone_cfg = Dinov2Config(
        image_size=518,
        patch_size=14,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        out_features=out_features,
        reshape_hidden_states=False,
    )
    return DepthAnythingConfig(
        backbone_config=backbone_cfg,
        reassemble_hidden_size=hidden_size,
        reassemble_factors=[4, 2, 1, 0.5],
        neck_hidden_sizes=neck_sizes,
        fusion_hidden_size=fusion_size,
        head_in_index=-1,
        head_hidden_size=32,
        depth_estimation_type="relative",
    )


class DA_DepthAnythingV2Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (_list_local_models(),),
                "precision": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
            }
        }

    RETURN_TYPES = ("DA_V2_MODEL",)
    RETURN_NAMES = ("depth_model",)
    FUNCTION = "load"
    CATEGORY = "stereo_sbs/depth"
    DESCRIPTION = (
        "This node loads a Depth Anything V2 model from your local models/geometry_estimation directory, automatically detecting and converting standard checkpoint formats to match the ComfyUI architecture. "
        "It initializes the model on your GPU with the specified precision (FP16/BF16/FP32) and returns the ready-to-use depth estimation engine along with normalization statistics."
    )
    def load(self, model_name, precision):
        models_root = os.path.realpath(_MODELS_DIR)
        path = os.path.realpath(os.path.join(models_root, model_name))
        if os.path.commonpath([models_root, path]) != models_root:
            raise ValueError(f"Access denied: {model_name} is outside the models directory.")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Model file {path} not found. Please place .safetensors/.pth in {_MODELS_DIR}."
            )

        device = get_torch_device()
        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        dtype = dtype_map[precision] if device.type == "cuda" else torch.float32

        raw_sd = _read_raw_state_dict(path)
        sd = raw_sd if any(k.startswith("backbone.") for k in raw_sd) else _convert_raw_da_v2_state_dict(raw_sd)

        cfg = _build_config_from_state_dict(sd)
        model = DepthAnythingForDepthEstimation(cfg)

        model_keys = model.state_dict()
        if "backbone.encoder.layer.0.attention.attention.query.weight" in model_keys:
            # Environment with old version of transformers (< 4.46)
            sd = {
                k.replace(".attention.q_proj.", ".attention.attention.query.")
                .replace(".attention.k_proj.", ".attention.attention.key.")
                .replace(".attention.v_proj.", ".attention.attention.value.")
                .replace(".attention.o_proj.", ".attention.output.dense."): v
                for k, v in sd.items()
            }
        elif "backbone.encoder.layer.0.attention.q_proj.weight" in model_keys:
            # Environment with old version of transformers (< 4.46)
            sd = {
                k.replace(".attention.attention.query.", ".attention.q_proj.")
                .replace(".attention.attention.key.", ".attention.k_proj.")
                .replace(".attention.attention.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj."): v
                for k, v in sd.items()
            }

        missing, _ = model.load_state_dict(sd, strict=False)

        if missing:
            raise RuntimeError(f"Keys did not match when loading {model_name}: {missing[:8]}")

        model = model.to(device=device, dtype=dtype).train(False)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        return ({"model": model, "mean": mean, "std": std, "device": device, "dtype": dtype},)


class DA_DepthAnythingV2Preprocess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth_model": ("DA_V2_MODEL",),
                "image": ("IMAGE",),
                "resolution": (
                    "INT",
                    {
                        "default": 518,
                        "min": 224,
                        "max": 1400,
                        "step": 14,
                        "tooltip": (
                            "Max longest-side size for internal ViT inference (preserves aspect ratio, "
                            "rounded to a multiple of 14). Output depth map always matches original (H, W)."
                        ),
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 64,
                        "tooltip": "How many frames to process through GPU in one step (saves VRAM).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth_image",)
    FUNCTION = "run"
    CATEGORY = "stereo_sbs/depth"
    DESCRIPTION = (
        "This node estimates depth maps using the loaded Depth Anything V2 model, scaling the longest side to the specified internal ViT resolution while preserving aspect ratio and returning the original output dimensions. "
        "It processes frames in configurable batches to optimize VRAM usage and outputs a normalized 0–1 grayscale depth image for subsequent stereo or rendering workflows."
    )

    def run(self, depth_model, image, resolution, batch_size):
        model = depth_model["model"]
        device = depth_model["device"]
        dtype = depth_model["dtype"]
        n, orig_h, orig_w, _ = image.shape
        # Calculate the actual internal ViT size
        in_h, in_w = _calc_vit_size(orig_h, orig_w, resolution)
        mean = torch.tensor(depth_model["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(depth_model["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        out = torch.empty((n, orig_h, orig_w, 3), dtype=torch.float32, device="cpu")

        with torch.inference_mode():
            for i in range(0, n, batch_size):
                chunk = image[i : i + batch_size, ..., :3].to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
                x = chunk.permute(0, 3, 1, 2)
                # Interpolate to the calculated ViT size
                x = F.interpolate(x, size=(in_h, in_w), mode="bicubic", align_corners=False)
                x = ((x - mean) / std).to(dtype=dtype)

                pred = model(pixel_values=x).predicted_depth
                # Interpolate back to original resolution
                pred = F.interpolate(
                    pred.unsqueeze(1).float(),
                    size=(orig_h, orig_w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)

                # Normalization (0-1)
                flat = pred.flatten(1)
                d_min = flat.min(dim=1).values.view(-1, 1, 1)
                d_max = flat.max(dim=1).values.view(-1, 1, 1)
                norm = (pred - d_min) / (d_max - d_min).clamp_min(1e-6)

                out[i : i + batch_size] = norm.unsqueeze(-1).expand(-1, -1, -1, 3).cpu()

        soft_empty_cache()
        return (out,)

_PREV_DEPTH_TMP = {}

def _is_safe_comfy_path(path: str) -> bool:
    if not isinstance(path, str) or not path:
        return False
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        return False
    allowed_roots = [
        os.path.realpath(folder_paths.get_input_directory()),
        os.path.realpath(folder_paths.get_output_directory()),
        os.path.realpath(folder_paths.get_temp_directory()),
    ]
    return any(os.path.commonpath([root, real]) == root for root in allowed_roots)

def _open_safe_av(source):
    if isinstance(source, io.BytesIO):
        source.seek(0)
        return av.open(source, mode="r")
    if not _is_safe_comfy_path(source):
        raise ValueError(f"Access denied or unsafe media path: {source}")
    return av.open(os.path.realpath(source), mode="r")

def _resolve_video_source(video, tmp_dir, tag):
    if hasattr(video, "get_stream_source"):
        src = video.get_stream_source()
        if isinstance(src, io.BytesIO):
            src.seek(0)
            return src, None
        if isinstance(src, str):
            if not _is_safe_comfy_path(src):
                raise ValueError(f"Access denied or invalid stream source: {src}")
            return os.path.realpath(src), None

    fallback = os.path.join(tmp_dir, f"src_{tag}.mp4")
    video.save_to(fallback)
    return fallback, fallback


class DA_DepthAnythingV2VideoPreprocess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth_model": ("DA_V2_MODEL",),
                "video": ("VIDEO",),
                "resolution": (
                    "INT",
                    {
                        "default": 518,
                        "min": 224,
                        "max": 1400,
                        "step": 14,
                        "tooltip": (
                            "Max longest-side size for internal ViT inference (preserves aspect ratio, "
                            "rounded to a multiple of 14). Output video always retains original resolution."
                        ),
                    },
                ),
                "chunk_size": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 64,
                        "tooltip": "How many frames are decoded and processed through GPU in one step.",
                    },
                ),
                "crf": ("INT", {"default": 16, "min": 0, "max": 30}),
                "x264_preset": (["fast", "medium", "slow"], {"default": "fast"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("depth_video",)
    FUNCTION = "run"
    CATEGORY = "stereo_sbs/depth"
    DESCRIPTION = (
        "Designed for temporal sequences, this node decodes an entire video file frame-by-frame and applies the Depth Anything V2 model (scaling the longest side while preserving aspect ratio) to generate a consistent depth map for every scene. "
        "It encodes the resulting depth sequence back into a high-quality MP4 video at the original resolution using optimized x264 settings."
    )

    def run(self, depth_model, video, resolution, chunk_size, crf, x264_preset, unique_id=None):
        model = depth_model["model"]
        device = depth_model["device"]
        dtype = depth_model["dtype"]
        res = max(224, (resolution // 14) * 14)

        mean = torch.tensor(depth_model["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(depth_model["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)

        tmp_dir = os.path.join(folder_paths.get_temp_directory(), "da_v2_video")
        os.makedirs(tmp_dir, exist_ok=True)
        prev = _PREV_DEPTH_TMP.get(unique_id)
        if prev and os.path.exists(prev):
            with contextlib.suppress(OSError):
                os.remove(prev)

        tag = uuid.uuid4().hex
        tmp_out = os.path.join(tmp_dir, f"depth_{tag}.mp4")
        _PREV_DEPTH_TMP[unique_id] = tmp_out

        src, cleanup_src = _resolve_video_source(video, tmp_dir, tag)
        buf = []
        count = 0
        chunk_idx = 0
        t0 = time.perf_counter()

        try:
            with _open_safe_av(src) as inp, av.open(tmp_out, mode="w") as out:
                vin = inp.streams.video[0]
                vin.thread_type = "AUTO"
                fps = vin.average_rate or vin.guessed_rate or 30
                orig_w, orig_h = vin.width, vin.height
                enc_w = orig_w - (orig_w % 2)
                enc_h = orig_h - (orig_h % 2)

                # Calculate ViT input size
                in_h, in_w = _calc_vit_size(orig_h, orig_w, resolution)
                total_frames = vin.frames or 0
                if not total_frames and vin.duration and vin.time_base:
                    total_frames = int(float(vin.duration * vin.time_base) * float(fps))
                total_chunks = math.ceil(total_frames / chunk_size) if total_frames > 0 else None
                pbar = ProgressBar(total_chunks) if (ProgressBar and total_chunks) else None

                vout = out.add_stream("libx264", rate=fps)
                vout.width = enc_w
                vout.height = enc_h
                vout.pix_fmt = "yuv420p"
                vout.options = {"crf": str(crf), "preset": x264_preset}

                def flush():
                    nonlocal count, chunk_idx
                    if not buf:
                        return
                    chunk_idx += 1
                    arr = np.stack(buf, axis=0)
                    buf.clear()

                    x = torch.from_numpy(arr).to(device=device, non_blocking=True)
                    x = x.permute(0, 3, 1, 2).float().div_(255.0)
                    x = F.interpolate(x, size=(in_h, in_w), mode="bicubic", align_corners=False)
                    x = ((x - mean) / std).to(dtype=dtype)

                    pred = model(pixel_values=x).predicted_depth
                    pred = F.interpolate(
                        pred.unsqueeze(1).float(),
                        size=(enc_h, enc_w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(1)

                    flat = pred.flatten(1)
                    d_min = flat.min(dim=1).values.view(-1, 1, 1)
                    d_max = flat.max(dim=1).values.view(-1, 1, 1)
                    norm = (pred - d_min) / (d_max - d_min).clamp_min(1e-6)

                    gray_u8 = norm.mul_(255.0).clamp_(0.0, 255.0).byte().cpu().numpy()
                    for g in gray_u8:
                        frame = av.VideoFrame.from_ndarray(g, format="gray").reformat(format="yuv420p")
                        for pkt in vout.encode(frame):
                            out.mux(pkt)
                        count += 1

                    elapsed = time.perf_counter() - t0
                    rate = count / max(elapsed, 1e-6)
                    if total_chunks:
                        denom = max(total_chunks, chunk_idx)
                        eta = (denom - chunk_idx) * (elapsed / chunk_idx)
                        sys.stdout.write(
                            f"\r[DAv2 Video] chunk {chunk_idx}/{denom} | "
                            f"{count}f | {rate:.1f} fps | ETA {eta:.0f}s   "
                        )
                        sys.stdout.flush()
                        if pbar is not None:
                            pbar.update_absolute(chunk_idx, denom)
                    else:
                        sys.stdout.write(
                            f"\r[DAv2 Video] chunk {chunk_idx}/? | "
                            f"{count}f | {rate:.1f} fps   "
                        )
                        sys.stdout.flush()

                with torch.inference_mode():
                    for frame in inp.decode(video=0):
                        buf.append(frame.to_ndarray(format="rgb24"))
                        if len(buf) >= chunk_size:
                            flush()
                    flush()

                for pkt in vout.encode():
                    out.mux(pkt)
                if chunk_idx:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
        finally:
            if cleanup_src and os.path.exists(cleanup_src):
                with contextlib.suppress(OSError):
                    os.remove(cleanup_src)

        if count == 0:
            raise RuntimeError("Depth Anything V2 Video: failed to decode any frames.")

        soft_empty_cache()
        return (VideoFromFile(tmp_out),)
