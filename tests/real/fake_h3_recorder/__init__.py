"""TEST-ONLY ComfyUI custom node pack for Phase 3 local CPU workflow routing verification.

Loaded ONLY into an isolated throwaway `--base-directory` under `.pp/tmp/p3-video-cpu/`
alongside the real `colab_routers`. Wraps heavy model/sampling/VAE-decode nodes so the real
unified `h3_auto_api.json` executes on a CPU machine without 68.6 GiB weights, while keeping:
  - REAL `H3AutoRouter` (real PIL / PyAV / torch media decoding & routing)
  - REAL `ComfySwitchNode` (real ComfyUI lazy branch pruning)
  - REAL `KSamplerSelect` (real `euler` vs `res_multistep` sampler objects)
  - REAL `SolidMask` (real zero noise mask tensor)
  - REAL `CreateVideo` and REAL `SaveVideo` (real PyAV H.264 + AAC `.mp4` output)

Also registers a recorder for `MiniMaxH3LatentUpscaleWithModel` ONLY when missing from
`nodes.NODE_CLASS_MAPPINGS` (bridging local `~/ComfyUI@0b05cd8a` lacking PR #17412 without
touching `~/ComfyUI`). Never bundle or install this module on a production VM.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

import nodes
from comfy_api.latest import ComfyExtension, io

_LOG_ENV = "H3_FAKE_LOG"


def _log_path() -> str:
    path = os.environ.get(_LOG_ENV, "").strip()
    if not path:
        raise RuntimeError(f"{_LOG_ENV} environment variable must be set for fake_h3_recorder")
    return path


def _sampler_name(sampler_obj: Any) -> str:
    fn = getattr(sampler_obj, "sampler_function", None)
    if fn is not None and getattr(fn, "__name__", None):
        return str(fn.__name__)
    return str(sampler_obj)


def _describe(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return f"tensor{list(val.shape)}"
    if isinstance(val, dict) and "waveform" in val:
        return f"audio{list(val['waveform'].shape)}@{val['sample_rate']}"
    if hasattr(val, "sampler_function"):
        return _sampler_name(val)
    if isinstance(val, dict):
        return {k: _describe(v) for k, v in val.items()}
    return val


def _record(name: str, kw: dict[str, Any]) -> None:
    line = json.dumps(
        {"node": name, "inputs": {k: _describe(v) for k, v in kw.items()}},
        default=str,
    )
    with open(_log_path(), "a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def _count_refs(kw: dict[str, Any]) -> dict[str, int]:
    groups: dict[str, int] = {}
    for key in ("ref_images", "ref_videos", "ref_video_audios", "ref_audios"):
        val = kw.get(key) or {}
        groups[key] = sum(1 for v in val.values() if v is not None) if isinstance(val, dict) else 0
    return groups


def _fmt_sparse(kw: dict[str, Any]) -> tuple[str]:
    sel = kw.get("selection")
    if isinstance(sel, dict):
        method = sel.get("selection")
        tau = sel.get("tau")
    else:
        method = sel
        tau = kw.get("selection.tau")
    return (f"SPARSE({method},tau={tau})<-{kw['model']}",)


def _fake_decode_frames(kw: dict[str, Any]) -> tuple[torch.Tensor]:
    del kw
    # Return a real tiny 4-frame 64x48 RGB tensor so REAL CreateVideo + REAL SaveVideo mux a real MP4.
    return (torch.zeros((4, 48, 64, 3), dtype=torch.float32),)


def _fake_decode_audio(kw: dict[str, Any]) -> tuple[dict[str, Any]]:
    del kw
    return ({"waveform": torch.zeros((1, 2, 4800), dtype=torch.float32), "sample_rate": 24000},)


OUTPUTS: dict[str, Any] = {
    "CLIPLoader": lambda kw: ("CLIP",),
    "VAELoader": lambda kw: (f"VAE({kw['vae_name']})",),
    "UNETLoader": lambda kw: (f"UNET({kw['unet_name']})",),
    "LoraLoaderModelOnly": lambda kw: (
        f"LORA({kw['lora_name']},{kw['strength_model']})<-{kw['model']}",
    ),
    "MiniMaxH3SigmaShift": lambda kw: (f"SHIFT({kw['shift_video']})<-{kw['model']}",),
    "BlockSparseAttention": _fmt_sparse,
    "LoadDA3Model": lambda kw: ("DA3MODEL",),
    "DA3Inference": lambda kw: ({"depth_of": _describe(kw["image"])},),
    "DA3Render": lambda kw: (f"DEPTHVIDEO({kw['da3_geometry']['depth_of']})",),
    "ModelPatchLoader": lambda kw: (f"CNPATCH({kw['name']})",),
    "MiniMaxH3FunControlNetApply": lambda kw: (
        f"CN[{_describe(kw.get('control_video'))}]<-{kw['model']}",
    ),
    "MiniMaxH3ImageToVideo": lambda kw: (
        f"COND_I2V(first={_describe(kw.get('first_frame'))},last={_describe(kw.get('last_frame'))},@{kw['width']}x{kw['height']},vae={kw['vae']})",
        f"LATENT_I2V({kw['width']}x{kw['height']}x{kw['length']})",
    ),
    "MiniMaxH3ReferenceToVideo": lambda kw: (
        f"COND_R2V({json.dumps(_count_refs(kw), sort_keys=True)},vae={kw['vae']})",
        f"LATENT_R2V({kw['width']}x{kw['height']}x{kw['length']})",
    ),
    "RandomNoise": lambda kw: (f"NOISE({kw['noise_seed']})",),
    "LatentUpscaleModelLoader": lambda kw: (f"UPMODEL({kw['model_name']})",),
    "MiniMaxH3LatentUpscaleWithModel": lambda kw: (
        f"UP({kw['width']}x{kw['height']})<-{kw['samples']}",
    ),
    "ManualSigmas": lambda kw: (f"MSIGMAS({kw['sigmas']})",),
    "LTXVSeparateAVLatent": lambda kw: (
        f"VIDEO_OF({kw['av_latent']})",
        f"AUDIO_OF({kw['av_latent']})",
    ),
    "SetLatentNoiseMask": lambda kw: (
        f"MASKED({kw['samples']},mask={float(kw['mask'].max())})",
    ),
    "LTXVConcatAVLatent": lambda kw: (
        f"AV[{kw['video_latent']} | {kw['audio_latent']}]",
    ),
    "BasicScheduler": lambda kw: (f"SIGMAS({kw['steps']})",),
    "BasicGuider": lambda kw: (f"GUIDER[{kw['model']} | {kw['conditioning']}]",),
    "SamplerCustomAdvanced": lambda kw: (
        f"SAMPLE[{_sampler_name(kw['sampler'])} | {kw['guider']} | {kw['sigmas']} | {kw['latent_image']}]",
        None,
    ),
    "VAEDecode": _fake_decode_frames,
    "VAEDecodeAudio": _fake_decode_audio,
}


def _wrap_existing(name: str) -> Any:
    real = nodes.NODE_CLASS_MAPPINGS[name]
    make = OUTPUTS[name]
    if isinstance(real, type) and issubclass(real, io.ComfyNode):

        def execute(cls, **kw):
            _record(name, kw)
            return io.NodeOutput(*make(kw))

        return type("Fake" + name, (real,), {"execute": classmethod(execute)})

    def run(self, **kw):
        _record(name, kw)
        return make(kw)

    return type("Fake" + name, (real,), {real.FUNCTION: run})


class _MissingMiniMaxH3LatentUpscaleWithModel(io.ComfyNode):
    """Exact PR #17412 schema shim registered ONLY when local ComfyUI lacks the node."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LatentUpscaleWithModel",
            display_name="MiniMax H3 Latent Upscale (Test Recorder)",
            category="latent/upscale",
            inputs=[
                io.LatentUpscaleModel.Input("model"),
                io.Latent.Input("samples"),
                io.Int.Input("width", default=1920, min=32, max=16384, step=32),
                io.Int.Input("height", default=1088, min=32, max=16384, step=32),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, samples, width, height) -> io.NodeOutput:
        kw = {"model": model, "samples": samples, "width": width, "height": height}
        _record("MiniMaxH3LatentUpscaleWithModel", kw)
        return io.NodeOutput(*OUTPUTS["MiniMaxH3LatentUpscaleWithModel"](kw))


_NEED_UPSCALER_SHIM = "MiniMaxH3LatentUpscaleWithModel" not in nodes.NODE_CLASS_MAPPINGS

for _node_name in OUTPUTS:
    if _node_name in nodes.NODE_CLASS_MAPPINGS:
        nodes.NODE_CLASS_MAPPINGS[_node_name] = _wrap_existing(_node_name)


class _FakeH3RecorderExtension(ComfyExtension):
    async def get_node_list(self):
        return [_MissingMiniMaxH3LatentUpscaleWithModel] if _NEED_UPSCALER_SHIM else []


async def comfy_entrypoint() -> _FakeH3RecorderExtension:
    return _FakeH3RecorderExtension()
