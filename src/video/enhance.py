"""Make low-resolution game footage look HD.

Real-ESRGAN's small "general" model (realesr-general-x4v3, SRVGGNetCompact) is
trained on real-world degraded video: compression blocks, blur and noise. It
upscales 4x; we then shrink to the output size with Lanczos, which supersamples
and hides most of the model's artifacts. Runs on CPU (about 1 s a frame for
640x360), so results are cached per clip.

Falls back to Lanczos + a light unsharp mask if the weights aren't downloaded.
"""
from pathlib import Path
import urllib.request

import cv2
import numpy as np

WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
WEIGHTS = Path("data/models/realesr-general-x4v3.pth")


def _build_model():
    import torch
    from torch import nn

    class SRVGGNetCompact(nn.Module):
        def __init__(self, feat=64, convs=32, scale=4):
            super().__init__()
            self.scale = scale
            layers = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(feat)]
            for _ in range(convs):
                layers += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(feat)]
            layers += [nn.Conv2d(feat, 3 * scale * scale, 3, 1, 1)]
            self.body = nn.Sequential(*layers)
            self.up = nn.PixelShuffle(scale)

        def forward(self, x):
            base = nn.functional.interpolate(x, scale_factor=self.scale, mode="nearest")
            return self.up(self.body(x)) + base

    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading Real-ESRGAN weights (5 MB)...")
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS)
    model = SRVGGNetCompact()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["params"])
    return model.eval()


def unsharp(img, amount=0.5, sigma=1.6):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def lanczos_upscale(frame, size):
    return unsharp(cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4), 0.6)


class Upscaler:
    """upscaler(frame_bgr) -> frame_bgr at `size` (w, h)."""

    def __init__(self, size, use_model=True, texture=0.2):
        self.size, self.texture = size, texture
        self.model = None
        if use_model:
            try:
                import torch
                self.torch = torch
                self.model = _build_model()
            except Exception as e:  # no torch / no internet: still render, just softer
                print(f"Super-resolution unavailable ({e}); using Lanczos.")

    def __call__(self, frame):
        if self.model is None:
            return lanczos_upscale(frame, self.size)
        torch = self.torch
        x = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
        with torch.inference_mode():
            y = self.model(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        y = (y[:, :, ::-1] * 255 + 0.5).astype(np.uint8)
        sr = cv2.resize(y, self.size, interpolation=cv2.INTER_AREA)
        # Blend a little of the plain upscale back in: keeps turf texture the model smooths away
        return cv2.addWeighted(sr, 1 - self.texture, lanczos_upscale(frame, self.size), self.texture, 0)


def upscale_frames(frames, idx, size, cache_path=None, use_model=True):
    """Upscale frames[i] for every i in idx. Returns {i: frame}.

    With cache_path (.npz), frames already upscaled are reused and new ones are added to the cache,
    so a preview and the full render share the work.
    """
    idx = sorted(set(int(i) for i in idx))
    have = {}
    if cache_path and Path(cache_path).exists():
        z = np.load(cache_path)
        have = {int(i): f for i, f in zip(z["idx"], z["frames"])}
    todo = [i for i in idx if i not in have]
    if todo:
        up = Upscaler(size, use_model)
        for n, i in enumerate(todo):
            have[i] = up(frames[i])
            if n % 20 == 0 or n == len(todo) - 1:
                print(f"  upscaled {n + 1}/{len(todo)} frames")
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            keys = sorted(have)
            np.savez(cache_path, idx=np.array(keys), frames=np.stack([have[i] for i in keys]))
    return {i: have[i] for i in idx}
