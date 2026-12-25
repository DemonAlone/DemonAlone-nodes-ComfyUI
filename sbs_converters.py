import contextlib
import io
import logging
import math
import os
import sys
import time
import traceback
import uuid
from fractions import Fraction

import av
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest._input_impl.video_types import VideoFromFile

try:
    from comfy.model_management import get_torch_device

    _DEV = get_torch_device()
except (ImportError, RuntimeError):
    _DEV = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from comfy.utils import ProgressBar
except ImportError:
    ProgressBar = None

logger = logging.getLogger("stereo_sbs")
_PREV_TMP = {}
_CONV = 0.45

_WARP_TIP = (
    "monotonic: 1D monotonic forward-map inversion (no double contours/ghosting, clean edges; recommended). "
    "backward: direct reverse sampling (fast, soft edges, may ghost at high strength). "
    "splat: forward pixel projection with z-buffer and horizontal hole filling."
)

_EDGE_TIP = (
    "none: untouched edges. "
    "soft: smooth black vignette on the center seam to prevent VR texture bleed across the center seam. "
    "hard: solid black border crop matching max parallax shift."
)


def _fill_holes(img, valid, z):
    N, C, H, W = img.shape
    idx = torch.arange(W, device=img.device)[None, None, None, :].expand(N, 1, H, W)
    left_idx = torch.where(valid, idx, torch.full_like(idx, -1)).cummax(3).values
    right_idx = torch.where(valid, idx, torch.full_like(idx, W)).flip(3).cummin(3).values.flip(3)
    has_l, has_r = left_idx >= 0, right_idx < W
    left_idx_c, right_idx_c = left_idx.clamp(0, W - 1), right_idx.clamp(0, W - 1)
    L = torch.gather(img, 3, left_idx_c.expand(-1, C, -1, -1))
    R = torch.gather(img, 3, right_idx_c.expand(-1, C, -1, -1))
    zl = torch.gather(z, 3, left_idx_c)
    zr = torch.gather(z, 3, right_idx_c)
    use_l = has_l & (~has_r | (zl <= zr))
    fill = torch.where(use_l, L, R)
    return torch.where(valid, img, torch.where(has_l | has_r, fill, img))


def _splat_eye(img, d, shift, sign, W, H, P):
    N = img.shape[0]
    dev = img.device
    xs = torch.arange(W, device=dev).float().view(1, 1, 1, W)
    ys = torch.arange(H, device=dev).long().view(1, 1, H, 1)
    xf = xs + sign * shift * 0.5
    x0 = xf.floor().long()
    w1 = (xf - x0.float()).clamp(0, 1)
    x0c, x1c = x0.clamp(0, W - 1), (x0 + 1).clamp(0, W - 1)

    df, imf = d.reshape(N, 1, P), img.reshape(N, 3, P)
    flat0 = (ys * W + x0c).reshape(N, 1, P)
    flat1 = (ys * W + x1c).reshape(N, 1, P)
    w0f = (1.0 - w1).reshape(N, 1, P)
    w1f = w1.reshape(N, 1, P)

    zbuf = torch.full((N, 1, P), -1.0, device=dev)
    zbuf.scatter_reduce_(2, flat0, df, "amax", include_self=True)
    zbuf.scatter_reduce_(2, flat1, df, "amax", include_self=True)

    acc_c = torch.zeros((N, 3, P + 1), device=dev)
    acc_w = torch.zeros((N, 1, P + 1), device=dev)
    trash = torch.full_like(flat0, P)
    for flat, wf in ((flat0, w0f), (flat1, w1f)):
        keep = zbuf.gather(2, flat) == df
        wgt = wf * keep
        safe = torch.where(keep, flat, trash)
        acc_w.scatter_add_(2, safe, wgt)
        acc_c.scatter_add_(2, safe.expand(-1, 3, -1), imf * wgt)

    aw = acc_w[:, :, :P]
    eye = (acc_c[:, :, :P] / aw.clamp_min(1e-4)).reshape(N, 3, H, W)
    valid = (aw > 1e-4).reshape(N, 1, H, W)
    return _fill_holes(eye, valid, zbuf.reshape(N, 1, H, W))


def _backward_eye(img, shift, sign, W, H):
    N = img.shape[0]
    ys = torch.linspace(-1, 1, H, device=img.device)
    xs = torch.linspace(-1, 1, W, device=img.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    off = shift[:, 0] * (2.0 / (W - 1)) * 0.5
    g = torch.stack((gx, gy), -1)[None].expand(N, -1, -1, -1).clone()
    g[..., 0] += -sign * off
    return F.grid_sample(img, g, align_corners=True, padding_mode="border")

# Monotonic 1D warp inversion and center edge masking based on comfyui_stereoscopic
# Copyright (c) 2025 FortunaCournot, Iablunoshka, SamSeen, LobeHub, ivo (MIT License)

def _monotonic_eye(img, shift, sign, W, H):
    N = img.shape[0]
    dev = img.device
    xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, W)
    u = xs + sign * shift[:, 0] * 0.5
    u_mono = torch.cummax(u, dim=-1).values
    t = xs.expand(N, H, W).contiguous()

    idx_hi = torch.searchsorted(u_mono, t, right=False).clamp(0, W - 1)
    idx_lo = (idx_hi - 1).clamp(0, W - 1)

    u_lo = torch.gather(u_mono, -1, idx_lo)
    u_hi = torch.gather(u_mono, -1, idx_hi)
    denom = u_hi - u_lo
    alpha = torch.where(denom > 1e-5, (t - u_lo) / denom.clamp_min(1e-5), torch.zeros_like(t))
    alpha = alpha.clamp(0.0, 1.0)

    src_x = idx_lo.float() + alpha * (idx_hi - idx_lo).float()
    src_x = torch.where(t <= u_mono[..., :1], torch.zeros_like(src_x), src_x)
    src_x = torch.where(t >= u_mono[..., -1:], torch.full_like(src_x, float(W - 1)), src_x)

    gx = src_x * (2.0 / max(W - 1, 1)) - 1.0
    gy = torch.linspace(-1, 1, H, device=dev).view(1, H, 1).expand(N, H, W)
    g = torch.stack((gx, gy), dim=-1)
    return F.grid_sample(img, g, align_corners=True, padding_mode="border")


def _smooth_depth(d, smooth, W):
    if smooth <= 0:
        return d
    r = max(1, round(smooth * W / 1920.0))
    if r == 1:
        return F.avg_pool2d(d, 3, stride=1, padding=1)
    r1 = (r + 1) // 2
    r2 = r - r1
    k1 = 2 * r1 + 1
    d = F.avg_pool2d(d, k1, stride=1, padding=r1)
    if r2 > 0:
        k2 = 2 * r2 + 1
        d = F.avg_pool2d(d, k2, stride=1, padding=r2)
    return d


def _apply_edge_mask(eye, sign, pct, edge_mask):
    if edge_mask == "none" or pct <= 0:
        return eye
    W = eye.shape[-1]
    pad = max(2, round(W * (pct / 100.0) * 0.5))
    pad = min(pad, W // 8)
    if pad <= 0:
        return eye

    dev = eye.device
    mask = torch.ones(W, device=dev, dtype=eye.dtype)
    if edge_mask == "hard":
        if sign > 0:  # left eye -> right edge (center SBS)
            mask[-pad:] = 0.0
        else:  # right eye -> left edge (center SBS)
            mask[:pad] = 0.0
    else:  # soft
        ramp = torch.linspace(0.0, 1.0, pad, device=dev, dtype=eye.dtype)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep
        if sign > 0:
            mask[-pad:] = ramp.flip(0)
        else:
            mask[:pad] = ramp
    return eye * mask.view(1, 1, 1, W)


def _render_sbs_tensors(img, d, pct, smooth=10, squeeze=False, mode="monotonic", edge_mask="none"):
    _, _, H, W = img.shape
    P, out_h = H * W, H - H % 2
    d = _smooth_depth(d, smooth, W)
    shift = (d - _CONV) * (W * pct / 100.0)
    eyes = []
    for sign in (+1, -1):
        if mode == "monotonic":
            e = _monotonic_eye(img, shift, sign, W, H)
        elif mode == "splat":
            e = _splat_eye(img, d, shift, sign, W, H, P)
        else:
            e = _backward_eye(img, shift, sign, W, H)
        e = e[:, :, :out_h, :]
        e = _apply_edge_mask(e, sign, pct, edge_mask)
        if squeeze:
            e = F.interpolate(e, size=(out_h, W // 2), mode="bilinear", align_corners=False)
        eyes.append(e)
    return torch.cat(eyes, 3)


def render_sbs(rgb, depth, pct, smooth=10, squeeze=False, mode="monotonic", edge_mask="none"):
    img = torch.from_numpy(rgb).to(_DEV).float().permute(0, 3, 1, 2)
    d = torch.from_numpy(depth).to(_DEV).float().div_(255)[:, None]
    out = _render_sbs_tensors(
        img, d, pct, smooth=smooth, squeeze=squeeze, mode=mode, edge_mask=edge_mask
    )
    return out.permute(0, 2, 3, 1).clamp_(0, 255).byte().cpu().numpy()


def _tmp_dir():
    d = os.path.join(folder_paths.get_temp_directory(), "stereo_sbs")
    os.makedirs(d, exist_ok=True)
    return d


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


def _open_safe_av(path: str):
    if not _is_safe_comfy_path(path):
        raise ValueError(f"Access denied or unsafe media path: {path}")
    return av.open(os.path.realpath(path), mode="r")


def _resolve_video_path(video, prefix):
    if isinstance(video, str):
        if not _is_safe_comfy_path(video):
            raise ValueError(f"Access denied or invalid video path: {video}")
        return os.path.realpath(video), False

    if hasattr(video, "get_stream_source"):
        src = video.get_stream_source()
        if isinstance(src, str):
            if not _is_safe_comfy_path(src):
                raise ValueError(f"Access denied or invalid stream source: {src}")
            return os.path.realpath(src), False
        if isinstance(src, io.BytesIO):
            src.seek(0)
            dst = os.path.join(_tmp_dir(), f"{prefix}_{uuid.uuid4().hex}.mp4")
            with open(dst, "wb") as f:
                f.write(src.read())
            return dst, True

    dst = os.path.join(_tmp_dir(), f"{prefix}_{uuid.uuid4().hex}.mp4")
    video.save_to(dst)
    return dst, True


def _probe(path):
    with _open_safe_av(path) as c:
        s = c.streams.video[0]
        fps = s.average_rate or s.guessed_rate or Fraction(30, 1)
        n = s.frames or int(float((s.duration or 0) * s.time_base) * float(fps))
        return s.width, s.height, fps, n, bool(c.streams.audio)


class DA_StereoSBS_video:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_video": ("VIDEO",),
                "depth_video": ("VIDEO",),
                "strength_percent": (
                    "FLOAT",
                    {
                        "default": 1.6,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.05,
                        "tooltip": (
                            "3D parallax in % of eye width. Typical range: 1.2-2.5%. "
                            "With 'monotonic' warp mode, higher values stay free of double contours."
                        ),
                    },
                ),
                "depth_smooth": (
                    "INT",
                    {
                        "default": 10,
                        "min": 0,
                        "max": 32,
                        "tooltip": (
                            "Resolution-scaled soft depth smoothing (normalized to 1080p width). "
                            "0 = off, 8-14 = smooth natural transitions (similar to blur_radius ~45)."
                        ),
                    },
                ),
                "sbs_mode": (
                    ["full", "half"],
                    {
                        "tooltip": "full: each eye at full width (3840x1080, for VR). half: anamorphic compression (1920x1080, for 3D TV).",
                    },
                ),
                "warp_mode": (["monotonic", "backward", "splat"], {"tooltip": _WARP_TIP}),
                "edge_mask": (["none", "soft", "hard"], {"tooltip": _EDGE_TIP}),
                "chunk_size": (
                    "INT",
                    {
                        "default": 8,
                        "min": 1,
                        "max": 64,
                        "tooltip": "How many frames are processed in one chunk (more = higher GPU load, but higher RAM/VRAM consumption).",
                    },
                ),
                "start_frame": ("INT", {"default": 0, "min": 0}),
                "end_frame": ("INT", {"default": 0, "min": 0, "tooltip": "0 = until the end."}),
                "crf": ("INT", {"default": 18, "min": 10, "max": 30}),
                "x264_preset": (["medium", "fast", "slow"],),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "summary")
    FUNCTION = "run"
    CATEGORY = "stereo_sbs"
    DESCRIPTION = (
        "This node converts 2D video and corresponding depth maps into Side-by-Side (SBS) stereoscopic format using advanced warping techniques like backward sampling or splat projection. "
        "It supports customizable parallax strength, depth smoothing, and audio preservation to generate high-quality 3D content optimized for VR headsets or 3D displays."
    )

    def run(
        self,
        source_video,
        depth_video,
        strength_percent,
        depth_smooth,
        sbs_mode,
        warp_mode,
        edge_mask,
        chunk_size,
        start_frame,
        end_frame,
        crf,
        x264_preset,
        unique_id=None,
    ):
        src, clean_src = _resolve_video_path(source_video, "src")
        dep, clean_dep = _resolve_video_path(depth_video, "dep")
        cleanup_paths = tuple(p for p, flag in ((src, clean_src), (dep, clean_dep)) if flag)

        tmp_dir = _tmp_dir()
        prev = _PREV_TMP.get(unique_id)
        if prev and os.path.exists(prev):
            with contextlib.suppress(OSError):
                os.remove(prev)
        tmp = os.path.join(tmp_dir, f"sbs_{uuid.uuid4().hex}.mp4")
        _PREV_TMP[unique_id] = tmp

        count = 0
        chunk_idx = 0
        buf_c, buf_d = [], []
        audio_note = ""
        dur_warn = ""
        t0 = time.perf_counter()

        try:
            w, h, fps, n_src, has_audio = _probe(src)
            _, _, d_fps, n_dep, _ = _probe(dep)
            d_fps = d_fps or fps
            n_dep = n_dep or n_src

            logger.info(
                "Render: %dx%d pct=%.2f smooth=%d mode=%s/%s edge=%s chunk=%d",
                w,
                h,
                strength_percent,
                depth_smooth,
                sbs_mode,
                warp_mode,
                edge_mask,
                chunk_size,
            )

            end_idx = min(end_frame if end_frame else n_src, n_src) if n_src else (end_frame or 0)
            est_frames = max(end_idx - start_frame, 0) if end_idx > 0 else 0
            total_chunks = math.ceil(est_frames / chunk_size) if est_frames > 0 else None
            pbar = ProgressBar(total_chunks) if (ProgressBar and total_chunks) else None

            sd = est_frames / float(fps) if est_frames > 0 else 0.0
            dd = n_dep / float(d_fps) if n_dep > 0 else 0.0
            if sd > 0 and dd > 0 and abs(sd - dd) > 0.2 * sd:
                dur_warn = f" [WARN: trim src {sd:.1f}s vs depth {dd:.1f}s]"

            a_ctx = _open_safe_av(src) if has_audio else None
            try:
                with _open_safe_av(src) as s, _open_safe_av(dep) as d, av.open(tmp, "w") as o:
                    s.streams.video[0].thread_type = "AUTO"
                    st = o.add_stream("libx264", rate=fps)
                    st.width = (w // 2) * 2 if sbs_mode == "half" else w * 2
                    st.height = h - h % 2
                    st.pix_fmt = "yuv420p"
                    st.options = {"crf": str(crf), "preset": x264_preset}

                    ain = None
                    ast = None
                    if a_ctx is not None and a_ctx.streams.audio:
                        try:
                            ain = a_ctx.streams.audio[0]
                            ast = o.add_stream_from_template(ain)
                        except (av.FFmpegError, ValueError, RuntimeError) as ae:
                            logger.warning("Audio stream init skipped: %s", ae)
                            audio_note = f" [WARN: audio skipped: {ae}]"
                            ain = None
                            ast = None

                    def flush():
                        nonlocal count, chunk_idx
                        if not buf_c:
                            return
                        chunk_idx += 1
                        sbs = render_sbs(
                            np.stack(buf_c),
                            np.stack(buf_d),
                            strength_percent,
                            smooth=depth_smooth,
                            squeeze=(sbs_mode == "half"),
                            mode=warp_mode,
                            edge_mask=edge_mask,
                        )
                        for arr in sbs:
                            for p in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                                o.mux(p)
                        count += len(buf_c)
                        buf_c.clear()
                        buf_d.clear()
                        elapsed = time.perf_counter() - t0
                        rate = count / max(elapsed, 1e-6)
                        if total_chunks:
                            denom = max(total_chunks, chunk_idx)
                            eta = (denom - chunk_idx) * (elapsed / chunk_idx)
                            sys.stdout.write(
                                f"\r[Stereo SBS] chunk {chunk_idx}/{denom} | "
                                f"{count}f | {rate:.1f} fps | ETA {eta:.0f}s   "
                            )
                            sys.stdout.flush()
                            if pbar is not None:
                                pbar.update_absolute(chunk_idx, denom)
                        else:
                            sys.stdout.write(
                                f"\r[Stereo SBS] chunk {chunk_idx}/? | "
                                f"{count}f | {rate:.1f} fps   "
                            )
                            sys.stdout.flush()


                    dit = d.decode(video=0)
                    dep_frame = None
                    d_idx = -1
                    d_time = -1.0
                    d_fps_f = float(d_fps)
                    for i, cf in enumerate(s.decode(video=0)):
                        if i < start_frame:
                            continue
                        if end_frame and i >= end_frame:
                            break
                        t = i / float(fps)
                        while d_time < t:
                            nxt = next(dit, None)
                            if nxt is None:
                                break
                            dep_frame = nxt
                            d_idx += 1
                            d_time = d_idx / d_fps_f

                        if dep_frame is None:
                            continue

                        buf_c.append(cf.to_ndarray(format="rgb24"))
                        dm = dep_frame.reformat(width=w, height=h, format="gray").to_ndarray()
                        buf_d.append(dm[..., 0] if dm.ndim == 3 else dm)
                        if len(buf_c) >= chunk_size:
                            flush()

                    flush()
                    for p in st.encode():
                        o.mux(p)

                    if chunk_idx:
                        sys.stdout.write("\n")
                        sys.stdout.flush()

                    if ain is not None and ast is not None:
                        try:
                            t0_sec = start_frame / float(fps)
                            t1_sec = end_frame / float(fps) if end_frame else None
                            shift = int(t0_sec / ain.time_base)
                            for p in a_ctx.demux(ain):
                                if p.dts is None or p.pts is None:
                                    continue
                                ts = float(p.pts * ain.time_base)
                                if ts < t0_sec:
                                    continue
                                if t1_sec is not None and ts >= t1_sec:
                                    break
                                p.pts -= shift
                                p.dts -= shift
                                p.stream = ast
                                o.mux(p)
                        except (av.FFmpegError, ValueError, RuntimeError, OSError) as ae:
                            logger.warning("Audio mux skipped: %s", ae)
                            audio_note = f" [WARN: audio skipped: {ae}]"
            finally:
                if a_ctx is not None:
                    a_ctx.close()

            if count == 0:
                raise RuntimeError(
                    "0 frames rendered. Check depth (fps/length), start/end_frame."
                )
        except Exception as e:
            if os.path.exists(tmp):
                with contextlib.suppress(OSError):
                    os.remove(tmp)
            logger.error("Render failed:\n%s", traceback.format_exc())
            raise RuntimeError(f"Stereo SBS: {e}") from e
        finally:
            for p in cleanup_paths:
                if os.path.exists(p):
                    with contextlib.suppress(OSError):
                        os.remove(p)
            if count == 0:
                raise RuntimeError(
                    "Stereo SBS: 0 frames. Check depth (fps/length), start/end_frame."
                )
        return (
            VideoFromFile(tmp),
            f"{count}f {sbs_mode}/{warp_mode} -> {st.width}x{st.height}{dur_warn}{audio_note}",
        )

class DA_StereoSBSImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE",),
                "depth_image": ("IMAGE",),
                "strength_percent": (
                    "FLOAT",
                    {
                        "default": 1.6,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.05,
                        "tooltip": (
                            "3D parallax in % of eye width. Typical range: 1.2-2.5%. "
                            "With 'monotonic' warp mode, higher values stay free of double contours."
                        ),
                    },
                ),
                "depth_smooth": (
                    "INT",
                    {
                        "default": 10,
                        "min": 0,
                        "max": 32,
                        "tooltip": (
                            "Resolution-scaled soft depth smoothing (normalized to 1080p width). "
                            "0 = off, 8-14 = smooth natural transitions (similar to blur_radius ~45)."
                        ),
                    },
                ),
                "sbs_mode": (
                    ["full", "half"],
                    {
                        "tooltip": "full: each eye at full width (for VR). half: anamorphic compression (for 3D TV).",
                    },
                ),
                "warp_mode": (["monotonic", "backward", "splat"], {"tooltip": _WARP_TIP}),
                "edge_mask": (["none", "soft", "hard"], {"tooltip": _EDGE_TIP}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "stereo_sbs"
    DESCRIPTION = "Converts a 2D image and its depth map into a Side-by-Side (SBS) stereoscopic image using monotonic, backward, or splat warping."

    def run(
        self,
        source_image,
        depth_image,
        strength_percent,
        depth_smooth,
        sbs_mode,
        warp_mode,
        edge_mask,
    ):
        # ComfyUI IMAGE: [B, H, W, C] float32 in [0, 1]
        img = source_image[..., :3].to(_DEV).float().permute(0, 3, 1, 2)
        d = depth_image[..., :3].mean(dim=-1, keepdim=True).to(_DEV).float().permute(0, 3, 1, 2)

        B, _, H, W = img.shape
        if d.shape[0] != B:
            if d.shape[0] == 1:
                d = d.expand(B, -1, -1, -1)
            else:
                n = min(B, d.shape[0])
                img, d = img[:n], d[:n]

        if d.shape[2:] != (H, W):
            d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)

        out = _render_sbs_tensors(
            img,
            d,
            strength_percent,
            smooth=depth_smooth,
            squeeze=(sbs_mode == "half"),
            mode=warp_mode,
            edge_mask=edge_mask,
        )
        return (out.permute(0, 2, 3, 1).clamp_(0.0, 1.0).cpu(),)
