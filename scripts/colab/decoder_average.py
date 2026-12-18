BACKUP = "/content/drive/MyDrive/PulseVessel_BACKUP/2026-12-16_17-17-37"
V8_PATH = ""
FT_PATH = "/content/drive/MyDrive/PulseVessel_FT/cache_v1/finetune_best.pt"
RVD_PATH = ""
RVD_DRIVE_ID = "1wJb42R3WqYkY9HcF2xVzQkZ_x_Ypagcn"
TILE = 640
SAVE_TO_DRIVE = True
DOWNLOAD = True

def launch_blend():
    import os,sys,tempfile,hashlib,zipfile,shutil,subprocess,importlib.util,json
    from pathlib import Path
    from datetime import datetime, timezone
    colab='google.colab' in sys.modules
    home=Path('/content') if Path('/content').is_dir() else Path.cwd()
    if colab and not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    backup=Path(BACKUP).expanduser().resolve()
    project=Path(tempfile.mkdtemp(prefix="pv-blend-",dir=home))
    out=project/'results'
    drive_root=backup.parent.parent/'PulseVessel_Blend'
    cache=(drive_root if SAVE_TO_DRIVE and drive_root.parent.is_dir() else home/'PulseVessel_Blend')/'cache_v1'
    if TILE<96:raise ValueError("Use TILE >= 96")

    (project/'reference.py').write_text(r'''import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F


def bn(c):
    return nn.BatchNorm2d(c)


class ResBlock(nn.Module):
    def __init__(self, ci, co, d=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=d, dilation=d, bias=False),
            bn(co),
            nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            bn(co),
        )
        self.short = (
            nn.Sequential(nn.Conv2d(ci, co, 1, bias=False), bn(co))
            if ci != co
            else nn.Identity()
        )

    def forward(self, x):
        return F.relu(self.body(x) + self.short(x))


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, c // 4, 3, padding=d, dilation=d, bias=False),
                    bn(c // 4),
                    nn.ReLU(inplace=True),
                )
                for d in (1, 2, 4, 8)
            ]
        )
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), bn(c))

    def forward(self, x):
        return F.relu(x + self.proj(torch.cat([b(x) for b in self.b], 1)))


class SkipGate(nn.Module):
    def __init__(self, cd, cs):
        super().__init__()
        self.g = nn.Sequential(
            nn.Conv2d(cd + cs, cs // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cs // 2, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, d, s):
        return s * self.g(torch.cat([d, s], 1))


class DCGNet(nn.Module):
    def __init__(self, width=32, in_channels=5, p_drop=0.0):
        super().__init__()
        self.p_drop = float(p_drop)
        c = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.enc = nn.ModuleList(
            [ResBlock(in_channels, c[0])]
            + [ResBlock(c[i - 1], c[i]) for i in range(1, 5)]
        )
        self.ctx = Context(c[4])
        self.gates = nn.ModuleList([SkipGate(c[i + 1], c[i]) for i in range(4)])
        self.dec = nn.ModuleList([ResBlock(c[i + 1] + c[i], c[i]) for i in range(4)])
        self.head = nn.Conv2d(c[0], 1, 1)
        self.aux = nn.ModuleList([nn.Conv2d(c[i], 1, 1) for i in (1, 2, 3)])
        self.drop = nn.ModuleList(
            [
                nn.Dropout2d(self.p_drop) if self.p_drop > 0 else nn.Identity()
                for _ in range(5)
            ]
        )

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 16, (-W) % 16
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        s = [self.enc[0](x)]
        for i in range(1, 5):
            s.append(self.enc[i](F.max_pool2d(s[-1], 2)))
        d = self.drop[4](self.ctx(s[4]))
        outs = {}
        for i in (3, 2, 1, 0):
            d = F.interpolate(
                d, size=s[i].shape[-2:], mode="bilinear", align_corners=False
            )
            d = self.dec[i](torch.cat([d, self.gates[i](d, s[i])], 1))
            if i > 0:
                d = self.drop[i](d)
            if i in (1, 2, 3) and self.training:
                outs[f"aux{i}"] = F.interpolate(
                    self.aux[i - 1](d),
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
        outs["decoder"] = d
        outs["logits"] = self.head(d)
        return {k: v[..., :H, :W] for k, v in outs.items()}


def features(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green = clahe.apply(image[..., 1])
    grey = (
        clahe.apply(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 255.0
    )
    grey = np.power(grey, 1.0 / 1.2)
    x = np.concatenate(
        [
            image.astype(np.float32) / 255.0,
            green[..., None].astype(np.float32) / 255.0,
            grey[..., None],
        ],
        2,
    )
    return x * 2.0 - 1.0


def fov_from_image(image):
    m = image[..., 0] > 15
    m = ndi.binary_fill_holes(ndi.binary_opening(m, np.ones((5, 5))))
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_erosion(m, np.ones((3, 3)), iterations=2)


def soft_erode(x):
    return torch.minimum(
        -F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    )


def soft_skeleton(x, iterations=6):
    x1 = F.max_pool2d(soft_erode(x), 3, 1, 1)
    sk = F.relu(x - x1)
    for _ in range(iterations):
        x = soft_erode(x)
        x1 = F.max_pool2d(soft_erode(x), 3, 1, 1)
        delta = F.relu(x - x1)
        sk = sk + F.relu(delta - sk * delta)
    return sk


def cldice_loss(p, y, y_skeleton, m):
    ps = soft_skeleton(p) * m
    d = (1, 2, 3)
    tprec = ((ps * y).sum(d) + 1) / (ps.sum(d) + 1)
    tsens = ((y_skeleton * m * p).sum(d) + 1) / ((y_skeleton * m).sum(d) + 1)
    return 1 - (2 * tprec * tsens / (tprec + tsens)).mean()
''',encoding='utf-8')

    (project/'pvdrive.py').write_text(r'''FOLDER_ID = "1wJb42R3WqYkY9HcF2xVzQkZ_x_Ypagcn"
import hashlib
import shutil
import zipfile
from collections import deque


def find_archive(api, folder_id):
    directory = "application/vnd.google-apps.folder"
    try:
        folder = api.get(
            fileId=folder_id,
            fields="id,name,mimeType,shortcutDetails",
            supportsAllDrives=True,
        ).execute()
    except Exception as exc:
        if getattr(getattr(exc, "resp", None), "status", None) in (403, 404):
            raise PermissionError(
                "Colab cannot read the RVD folder. Use the same Google account that opens the folder link. Check the link and account before retrying."
            ) from exc
        raise
    print("Opened Drive folder", folder["name"])
    queue = deque([folder.get("shortcutDetails", {}).get("targetId", folder_id)])
    visited = set()
    candidates = {}
    while queue:
        key = queue.popleft()
        if key in visited:
            continue
        visited.add(key)
        page = None
        while True:
            rows = api.list(
                q=f"'{key}' in parents and trashed=false",
                fields="nextPageToken,files(id,name,mimeType,shortcutDetails)",
                pageSize=1000,
                pageToken=page,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ).execute()
            for item in rows.get("files", []):
                name = item["name"].lower()
                if item["mimeType"] == directory:
                    queue.append(item["id"])
                elif "label" in name and (
                    name.endswith(".zip")
                    or item["mimeType"] == "application/zip"
                    or "shortcutDetails" in item
                ):
                    target = item.get("shortcutDetails", {}).get("targetId", item["id"])
                    candidates[target] = item["name"]
            page = rows.get("nextPageToken")
            if not page:
                break
        if any(n.lower() == "labels.zip" for n in candidates.values()):
            break
    exact = [i for i, n in candidates.items() if n.lower() == "labels.zip"]
    ids = exact or list(candidates)
    if not ids:
        raise FileNotFoundError(
            "No Labels.zip was visible inside the linked Drive folder or its subfolders. Check whether it is already extracted."
        )
    if len(ids) > 1:
        raise ValueError(
            f"Several matching archives found. Set FOLDER_ID to the specific subfolder. Matches: {candidates}"
        )
    return api.get(
        fileId=ids[0], fields="id,name,size,md5Checksum", supportsAllDrives=True
    ).execute()


def fetch_archive(api, reader, folder_id, dest):
    item = find_archive(api, folder_id)
    expected = int(item["size"])
    print(f"Found {item['name']} ({expected / 1e9:.2f} GB)")

    def verified(p):
        if not p.is_file() or p.stat().st_size != expected or not zipfile.is_zipfile(p):
            return False
        if item.get("md5Checksum"):
            digest = hashlib.md5()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != item["md5Checksum"]:
                return False
        with zipfile.ZipFile(p) as z:
            return any(
                n.endswith("Spatial/metadata/training.json") for n in z.namelist()
            )

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / ("RVD-" + item["id"] + ".zip")
    if verified(path):
        print("Reusing verified archive", path)
        return path
    if shutil.disk_usage(dest).free < expected:
        raise OSError("Insufficient Colab disk space for Labels.zip.")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as output:
        download = reader(
            output,
            api.get_media(fileId=item["id"], supportsAllDrives=True),
            chunksize=64 * 1024 * 1024,
        )
        done = False
        while not done:
            status, done = download.next_chunk(num_retries=4)
            if status:
                print(f"Copying to Colab {status.progress():.0%}", end="\r", flush=True)
    if not verified(tmp):
        raise ValueError(
            "The copy failed the size, checksum or RVD metadata check. Training has not started."
        )
    tmp.replace(path)
    print("Verified RVD archive", path)
    return path
''',encoding='utf-8')

    (project/'data9.py').write_text(r'''import json
from pathlib import Path
from dataclasses import dataclass
import cv2
import torch
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from torch.utils.data import Dataset
from reference import fov_from_image

cv2.setNumThreads(1)


@dataclass(frozen=True)
class Pair:
    video: str
    frame: int
    image: Path
    mask: Path


def pairs(root, split, demo=False):
    root = Path(root)
    spatial = (
        root
        if (root / "metadata/validation.json").is_file()
        else root / "Labels/Spatial"
    )
    if not (spatial / "metadata/validation.json").is_file():
        paths = list(root.rglob("Spatial/metadata/validation.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected a single RVD extraction under {root}")
        spatial = paths[0].parents[1]
    meta = json.loads((spatial / "metadata" / f"{split}.json").read_text())
    rows = []
    for clip, frames in meta.items():
        video = Path(clip).stem
        if not video.isalnum():
            raise ValueError(f"Unexpected video ID {video}")
        for name, ann in frames.items():
            im = spatial / "images" / Path(name).name
            mask = spatial / "masks/Binary" / Path(ann["binary_mask"]).name
            if not im.is_file() or not mask.is_file():
                raise FileNotFoundError((im, mask))
            rows.append(Pair(video, int(im.stem.split("_")[1]), im, mask))
    if len(set((k.video, k.frame) for k in rows)) != len(rows):
        raise ValueError("Duplicate frames")
    n = {"training": 485, "validation": 32, "testing": 118}[split]
    if not demo and (len(meta) != n or len(rows) != 2 * n):
        raise ValueError(f"Unexpected {split} size")
    if len({k.image for k in rows}) != len(rows) or len({k.mask for k in rows}) != len(
        rows
    ):
        raise ValueError("Repeated image or mask path in split")
    if not demo and any(
        sum(k.video == v for k in rows) != 2 for v in {k.video for k in rows}
    ):
        raise ValueError("Expected two frames per video")
    return sorted(rows, key=lambda k: (k.video, k.frame))


def separated(*splits):
    for i, a in enumerate(splits):
        for b in splits[:i]:
            for key in ["video", "image", "mask"]:
                if {getattr(k, key) for k in a} & {getattr(k, key) for k in b}:
                    raise ValueError("Split overlap in " + key)


def read_rgb(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def truth(k):
    with Image.open(k.mask) as f:
        a = np.asarray(f.convert("L"))
    v = a > a.max() / 2
    if v.all() or not v.any():
        raise ValueError(f"Check mask {k.mask}, empty or constant.")
    return v


def resize(im, side):
    h, w = im.shape[:2]
    s = min(side / max(h, w), 1.0)
    if s == 1:
        return im
    return cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def skeleton(v):
    sk = skeletonize(np.ascontiguousarray(v))
    return sk, sk & (distance_transform_edt(v) <= 2)


def unpack(archive, root, splits):
    from zipfile import ZipFile
    import shutil

    root = Path(root)
    with ZipFile(archive) as f:
        candidates = [
            n
            for n in f.namelist()
            if n.endswith("Spatial/metadata/validation.json") and "__MACOSX" not in n
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Expected one Spatial/metadata/validation.json in Labels.zip"
            )
        prefix = candidates[0][: -len("metadata/validation.json")]
        for split in splits:
            meta = "metadata/" + split + ".json"
            rows = json.loads(f.read(prefix + meta))
            selected = []
            for clip in rows.values():
                for im, mask in clip.items():
                    selected.extend(
                        [
                            "images/" + Path(im).name,
                            "masks/Binary/" + Path(mask["binary_mask"]).name,
                        ]
                    )
            for item in selected + [meta]:
                dst = root / "Labels/Spatial" / item
                dst.parent.mkdir(exist_ok=True, parents=True)
                if (
                    dst.exists()
                    and dst.stat().st_size == f.getinfo(prefix + item).file_size
                ):
                    continue
                tmp = dst.with_suffix(".part")
                with f.open(prefix + item) as source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                tmp.replace(dst)
            print("Extracted", split, len(selected) // 2, "pairs", flush=True)
''',encoding='utf-8')

    (project/'model8.py').write_text(r'''import torch
from torch import nn
import torch.nn.functional as F
from reference import DCGNet, cldice_loss


def grid(box, h, w):
    top, left, H, W = box.float().unbind(1)
    ix = torch.arange(w, device=box.device, dtype=torch.float32)
    iy = torch.arange(h, device=box.device, dtype=torch.float32)
    x = 2 * (left[:, None] + 0.5 + ix[None]) / W[:, None] - 1
    y = 2 * (top[:, None] + 0.5 + iy[None]) / H[:, None] - 1
    return torch.stack(
        [x[:, None, :].expand(-1, h, w), y[:, :, None].expand(-1, h, w)], -1
    )


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c),
            nn.SiLU(),
            nn.Conv2d(c, c, 1),
            nn.SiLU(),
        )

    def forward(self, x):
        return x + self.fn(x)


class Vessel8(nn.Module):
    def __init__(self, init=None):
        super().__init__()
        self.trunk = DCGNet()
        if init is not None:
            self.trunk.load_state_dict(init)
        self.reduce = nn.Conv2d(32, 12, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(19, 24, 3, padding=1),
            nn.SiLU(),
            Block(24, 1),
            Block(24, 2),
            Block(24, 4),
            Block(24, 8),
            Block(24, 1),
        )
        self.output = nn.Conv2d(24, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def train(self, mode=True):
        super().train(mode)
        for m in self.trunk.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def encode(self, full):
        out = self.trunk(full)
        return torch.cat([out["logits"], self.reduce(out["decoder"])], 1), out

    def decode(self, ctx, fine, box):
        h, w = fine.shape[-2:]
        z = F.grid_sample(
            ctx.float(),
            grid(box, h, w),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        features = self.detail(torch.cat([z, fine], 1))
        head = self.output(features).float()
        return z[:, :1] + head[:, :1], head[:, 1:2], head[:, 2:3]

    def forward(self, full, fine, box):
        z, out = self.encode(full)
        return self.decode(z, fine, box), out
''',encoding='utf-8')

    (project/'eight.py').write_text(r'''import cv2, numpy as np, torch
from scipy.special import expit
from reference import features
from data9 import resize


def fine_features(im):
    g = im[:, :, 1].astype(np.float32)
    details = [(cv2.GaussianBlur(g, (0, 0), k) - g) for k in (1.5, 4.0, 9.0)]
    return np.dstack(
        [im.astype("float32") / 127.5 - 1] + [np.tanh(z / 10.0) for z in details]
    )


def ch(x):
    if x.ndim == 2:
        x = x[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()


@torch.inference_mode()
def native_logits(net, full, fine, tile):
    device = full.device
    h, w = fine.shape[:2]
    result = np.empty((h, w), dtype=np.float32)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        ctx, _ = net.encode(full)
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                top, left = max(0, y - 24), max(0, x - 24)
                bottom, right = min(h, y + tile + 24), min(w, x + tile + 24)
                box = torch.tensor(
                    [[top, left, h, w]], dtype=torch.float32, device=device
                )
                z = net.decode(
                    ctx, ch(fine[top:bottom, left:right])[None].to(device), box
                )[0]
                nh, nw = min(h - y, tile), min(w - x, tile)
                result[y : y + nh, x : x + nw] = (
                    z[0, 0, y - top : y - top + nh, x - left : x - left + nw]
                    .float()
                    .cpu()
                    .numpy()
                )
    return result


@torch.inference_mode()
def learned_maps(im, net, tile, tta):
    net.eval()
    full = ch(features(resize(im, 512)))[None].to(next(net.parameters()).device)
    fine = fine_features(im)
    probs = []
    for axes in [(), (1,), (0,), (0, 1)] if tta else [()]:
        inp = np.ascontiguousarray(np.flip(fine, axes))
        z = native_logits(net, full.flip(tuple(i + 2 for i in axes)), inp, tile)
        probs.append(expit(np.flip(z, axes)))
    out = {"v8": probs[0]}
    if tta:
        out["v8_4"] = np.mean(probs, 0)
    return out
''',encoding='utf-8')

    (project/'metrics.py').write_text(r'''import numpy as np, cv2

grid = np.arange(1, 1000) / 1000


def counts(p, y, line, small, wide):
    if not np.isfinite(p).all():
        raise ValueError("Invalid probability")
    a = np.searchsorted(grid, p, "right").astype(np.int32)
    b = np.searchsorted(
        grid, cv2.resize(p, small.shape[::-1], interpolation=cv2.INTER_AREA), "right"
    ).astype(np.int32)

    def h(v):
        return np.bincount(v, minlength=1000)[:0:-1].cumsum()[::-1]

    return np.stack(
        np.broadcast_arrays(
            h(a[y]),
            h(a[~y]),
            y.sum(),
            (~y).sum(),
            h(a[line]),
            line.sum(),
            h(b[small]),
            small.sum(),
            h(b[wide]),
            wide.sum(),
        )
    )


def metrics(v):
    t, f, n, b, h, l, r, s, w, j = map(int, v)
    return dict(
        mAcc=50 * (t / max(n, 1) + 1 - f / max(b, 1)),
        thinCL=100 * h / max(l, 1),
        thin512=100 * r / max(s, 1),
        wide512=100 * w / max(j, 1),
        precision=100 * t / max(1, t + f),
        sensitivity=100 * t / max(1, n),
        specificity=100 * (1 - f / max(1, b)),
        pixelAccuracy=100 * (t + b - f) / (n + b),
        FP=f,
        TP=t,
        FN=n - t,
        TN=b - f,
    )
''',encoding='utf-8')

    (project/'gap.py').write_text(r'''import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize

from data9 import resize, skeleton
from eight import learned_maps
from reference import fov_from_image

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def probability(im, field, net, tile):
    p = learned_maps(im, net, tile, True)["v8_4"].astype(np.float32)
    p[~field] = 0
    return p


def fov_median_green(im, field):
    return float(np.median(im[..., 1][field]))


def gamma_normalise(im, field, target):
    med = float(np.clip(fov_median_green(im, field), 1.0, 254.0))
    g = float(np.clip(np.log(target / 255.0) / np.log(med / 255.0), 0.5, 2.0))
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(im, lut), g


def image_stats(im, field):
    g = im[..., 1].astype(np.float32)
    core = cv2.erode(field.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    v = g[core]
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F)[core]
    return dict(
        green_median=float(np.median(v)),
        green_p10=float(np.percentile(v, 10)),
        green_p90=float(np.percentile(v, 90)),
        contrast=float(v.std() / max(v.mean(), 1.0)),
        sharpness=float(lap.var()),
        fov_fraction=float(field.mean()),
    )


def targets(im, y):
    thin = skeleton(y)[1]
    sm = resize(im, 512)
    fov = fov_from_image(sm)
    ys = (
        cv2.resize(y.astype("uint8") * 255, sm.shape[1::-1], interpolation=cv2.INTER_AREA)
        > 127
    )
    sk = skeletonize(ys & fov)
    if sk.any():
        ix = edt(~sk, return_distances=False, return_indices=True)
        small = ys & fov & (edt(ys)[tuple(ix)] <= 1)
    else:
        small = np.zeros_like(ys)
    wide = ys & fov & ~small
    return thin, small, wide


def _small(x, s, interp=cv2.INTER_AREA):
    return cv2.resize(x, None, fx=s, fy=s, interpolation=interp)


def _sift_pairs(a, ma, b, mb):
    sift = cv2.SIFT_create(nfeatures=5000)
    k1, d1 = sift.detectAndCompute(a, ma)
    k2, d2 = sift.detectAndCompute(b, mb)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None
    return (
        np.float32([k1[m.queryIdx].pt for m in good]),
        np.float32([k2[m.trainIdx].pt for m in good]),
    )


def register(src, dst, s=0.5):
    erode = np.ones((25, 25), np.uint8)
    ma = _small(cv2.erode(src["field"].astype(np.uint8), erode), s, cv2.INTER_NEAREST)
    mb = _small(cv2.erode(dst["field"].astype(np.uint8), erode), s, cv2.INTER_NEAREST)
    views = {
        "green": (
            _small(CLAHE.apply(src["im"][..., 1]), s),
            _small(CLAHE.apply(dst["im"][..., 1]), s),
        ),
        "vessel": (
            _small((src["p"] * 255).astype(np.uint8), s),
            _small((dst["p"] * 255).astype(np.uint8), s),
        ),
    }
    best = None
    for kind, (a, b) in views.items():
        pr = _sift_pairs(a, ma, b, mb)
        if pr is None:
            continue
        M, inl = cv2.estimateAffinePartial2D(
            pr[0], pr[1], method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=10000, confidence=0.999,
        )
        if M is None:
            continue
        n_in = int(inl.sum())
        if best is None or n_in > best["inliers"]:
            best = dict(M=M, inliers=n_in, matches=len(pr[0]), kind=kind)
    if best is None:
        return None
    W = cv2.invertAffineTransform(best["M"]).astype(np.float32)
    tmpl = cv2.GaussianBlur(_small(dst["p"], s), (0, 0), 1.5)
    inp = cv2.GaussianBlur(_small(src["p"], s), (0, 0), 1.5)
    ecc = float("nan")
    try:
        cc, W2 = cv2.findTransformECC(
            tmpl, inp, W.copy(), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), ma, 5,
        )
        if np.abs(W2[:, :2] - W[:, :2]).max() < 0.05 and np.abs(W2[:, 2] - W[:, 2]).max() < 10:
            W, ecc = W2, float(cc)
    except cv2.error:
        pass
    Wn = W.astype(np.float64).copy()
    Wn[:, 2] /= s
    A = Wn[:, :2]
    return dict(
        W=Wn,
        inliers=best["inliers"],
        matches=best["matches"],
        kind=best["kind"],
        ecc=ecc,
        scale=float(np.sqrt(abs(np.linalg.det(A)))),
        rotation=float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
    )


def warp_map(m, W, shape):
    h, w = shape
    return cv2.warpAffine(
        m.astype(np.float32), W, (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0,
    )


def valid_overlap(src_field, dst_field, W):
    h, w = dst_field.shape
    v = cv2.warpAffine(
        src_field.astype(np.uint8), W, (w, h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0,
    )
    return (v > 0) & dst_field


def accept(reg, valid, dst_field):
    if reg is None:
        return False, 0.0
    ov = float(valid.sum() / max(dst_field.sum(), 1))
    ok = (
        reg["inliers"] >= 30
        and reg["inliers"] / max(reg["matches"], 1) >= 0.2
        and 0.8 <= reg["scale"] <= 1.25
        and abs(reg["rotation"]) <= 30
        and ov >= 0.2
    )
    return bool(ok), ov


def agreement(p, pw, valid):
    if valid.sum() < 1000:
        return float("nan")
    return float(np.corrcoef(p[valid], pw[valid])[0, 1])


def fuse(p, pw, valid, w):
    q = p.copy()
    q[valid] = (1 - w) * p[valid] + w * pw[valid]
    return q


def tolerance(pred, y, radii=(1, 2, 3)):
    out = {}
    yi, pi = y.astype(np.uint8), pred.astype(np.uint8)
    out["recall_tol0"] = 100 * (y & pred).sum() / max(y.sum(), 1)
    out["precision_tol0"] = 100 * (y & pred).sum() / max(pred.sum(), 1)
    for r in radii:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        pd_ = cv2.dilate(pi, k) > 0
        yd = cv2.dilate(yi, k) > 0
        out[f"recall_tol{r}"] = 100 * (y & pd_).sum() / max(y.sum(), 1)
        out[f"precision_tol{r}"] = 100 * (pred & yd).sum() / max(pred.sum(), 1)
    return {k: float(v) for k, v in out.items()}


def best_shift(pred, y, R=12):
    a, b = pred.astype(np.float32), y.astype(np.float32)
    cc = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    d = np.arange(-R, R + 1)
    win = cc[np.ix_(d % a.shape[0], d % a.shape[1])]
    i, j = np.unravel_index(int(np.argmax(win)), win.shape)
    total = float(a.sum() + b.sum())
    return dict(
        shift_y=int(d[i]),
        shift_x=int(d[j]),
        shift_px=float(np.hypot(d[i], d[j])),
        dice_shift0=200 * float(cc[0, 0]) / max(total, 1),
        dice_best_shift=200 * float(win[i, j]) / max(total, 1),
    )
''',encoding='utf-8')

    (project/'blend.py').write_text(r'''import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import gap
from data9 import pairs, read_rgb, truth, unpack
from metrics import counts, grid, metrics
from model8 import Vessel8
from reference import fov_from_image

WEIGHTS = (0.0, 0.3, 0.5, 0.7, 1.0)


def ix(t):
    return int(np.searchsorted(grid, t))


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(path, dev):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    m = Vessel8()
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to(dev), ck.get("step")


def full(v):
    r = metrics(v)
    tp, fp, fn, tn = r["TP"], r["FP"], r["FN"], r["TN"]
    r["dice"] = 200 * tp / max(2 * tp + fp + fn, 1)
    return r


def matched(S, budget):
    ok = np.where(S[1] <= budget)[0]
    return int(ok[np.argmax(S[4, ok])]) if len(ok) else int(np.argmin(S[1]))


def summarize(table, vids, order, out):
    base = table[0.0]
    rows = []
    print("\nValidation | thin recall and Dice at the same false positives as V8 (blend weight = share of the fine-tuned map)")
    print(f"{'weight':>6} | {'budget':>6} | cutoff | thin   | gain   | Dice   | change | wide512 change | earlier gain | later gain")
    for w, A in table.items():
        for t in (0.336, 0.243, 0.130):
            S0, S = base.sum(0), A.sum(0)
            j = matched(S, S0[1, ix(t)])
            r, r0 = full(S[:, j]), full(S0[:, ix(t)])
            wide = 100 * (S[8, j] / S[9, 0] - S0[8, ix(t)] / S0[9, 0])
            sub = {}
            for o in ("earlier", "later"):
                Eo, E0 = A[order == o].sum(0), base[order == o].sum(0)
                jo = matched(Eo, E0[1, ix(t)])
                sub[o] = 100 * (Eo[4, jo] / Eo[5, 0] - E0[4, ix(t)] / E0[5, 0])
            rows.append(dict(weight=w, budget=t, cutoff=float(grid[j]), thin=r["thinCL"], gain=r["thinCL"] - r0["thinCL"],
                             dice=r["dice"], dice_change=r["dice"] - r0["dice"], wide512_change=wide,
                             gain_earlier=sub["earlier"], gain_later=sub["later"]))
            print(f"{w:6.1f} | {t:6.3f} | {grid[j]:.3f}  | {r['thinCL']:6.2f} | {r['thinCL'] - r0['thinCL']:+6.2f} | {r['dice']:6.2f} | "
                  f"{r['dice'] - r0['dice']:+6.2f} | {wide:+14.2f} | {sub['earlier']:+12.2f} | {sub['later']:+10.2f}")
    write(out / "blend_validation.csv", rows)
    uv = np.unique(vids)
    W = np.stack([np.bincount(k, minlength=len(uv)) for k in np.random.default_rng(7).integers(0, len(uv), (5000, len(uv)))]).astype(float)
    p0 = np.stack([base[vids == v].sum(0) for v in uv]).astype(float)
    tot = W @ p0[:, 5, 0]
    bud = W @ p0[:, 1, ix(0.336)]
    b_thin = 100 * (W @ p0[:, 4, ix(0.336)]) / tot
    tp0, fp0, n0 = W @ p0[:, 0, ix(0.336)], bud, W @ p0[:, 2, 0]
    d0 = 200 * tp0 / (tp0 + fp0 + n0)
    best, boot = None, []
    print("\nPaired video bootstrap at V8's 0.336 budget, cutoff re-chosen in every resample")
    for w, A in table.items():
        if w == 0.0:
            continue
        pv = np.stack([A[vids == v].sum(0) for v in uv]).astype(float)
        fp = W @ pv[:, 1, :]
        th = 100 * (W @ pv[:, 4, :]) / tot[:, None]
        j = np.where(fp <= bud[:, None], th, -np.inf).argmax(1)
        k = np.arange(len(W))
        g = th[k, j] - b_thin
        tp = (W @ pv[:, 0, :])[k, j]
        dd = 200 * tp / (tp + fp[k, j] + W @ pv[:, 2, 0]) - d0
        row = dict(weight=w, thin_gain=float(np.median(g)), thin_low=float(np.percentile(g, 2.5)), thin_high=float(np.percentile(g, 97.5)),
                   dice_change=float(np.median(dd)), dice_low=float(np.percentile(dd, 2.5)), dice_high=float(np.percentile(dd, 97.5)))
        boot.append(row)
        ok = row["thin_gain"] >= 1.0 and row["thin_low"] > 0 and row["dice_change"] >= -0.5
        print(f"  weight {w:.1f}: thin {row['thin_gain']:+.2f} [{row['thin_low']:+.2f}, {row['thin_high']:+.2f}] | "
              f"Dice {row['dice_change']:+.2f} [{row['dice_low']:+.2f}, {row['dice_high']:+.2f}] | {'qualifies' if ok else 'does not qualify'}")
        if ok and (best is None or row["thin_gain"] > best["thin_gain"]):
            best = row
    write(out / "blend_bootstrap.csv", boot)
    if best:
        print(f"\nRule (thin gain >= 1.0, interval above zero, Dice not lower by > 0.5): ADOPT blend weight {best['weight']:.1f}, then run the frozen test cell")
    else:
        print("\nRule (thin gain >= 1.0, interval above zero, Dice not lower by > 0.5): no blend qualifies. Keep V8 step 500.")
    (out / "blend_decision.json").write_text(json.dumps(dict(adopt=best is not None, weight=best["weight"] if best else None), indent=2))


@torch.inference_mode()
def run(c):
    out = Path(c["out"])
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(c["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v8, s8 = load(c["ck"], dev)
    ft, sf = load(c["ft"], dev)
    print(f"V8 step {s8} and fine-tuned step {sf} | four views each | {dev} | no training")
    root = Path(c["root"])
    if c.get("archive"):
        unpack(c["archive"], root, ["validation"])
    keys = pairs(root, "validation", demo=bool(c.get("demo")))
    print(f"Validation {len(keys)} keyframes | test not used")
    tic = time.monotonic()
    for n, k in enumerate(keys, 1):
        f = cache / f"{k.video}_{k.frame}.npy"
        if f.exists():
            continue
        im = read_rgb(k.image)
        field = fov_from_image(im)
        y = truth(k)
        thin, small, wide = gap.targets(im, y)
        p8 = gap.probability(im, field, v8, c["tile"])
        pf = gap.probability(im, field, ft, c["tile"])
        C = np.stack([counts((1 - w) * p8 + w * pf, y, thin, small, wide) for w in WEIGHTS])
        np.save(f, C)
        if n % 8 == 0:
            el = time.monotonic() - tic
            print(f"Scored {n}/{len(keys)} | about {el / n * (len(keys) - n) / 60:.1f} min left", flush=True)
    A = np.stack([np.load(cache / f"{k.video}_{k.frame}.npy") for k in keys]).astype(np.int64)
    table = {w: A[:, i] for i, w in enumerate(WEIGHTS)}
    vids = np.array([k.video for k in keys])
    order = np.array(["earlier" if i % 2 == 0 else "later" for i in range(len(keys))])
    S = table[0.0].sum(0)
    print(f"V8 check at 0.336: thin {100 * S[4, ix(0.336)] / S[5, 0]:.2f}% (archived 31.47%)")
    np.savez_compressed(out / "blend_counts.npz", grid=grid, video=vids, **{f"w{w}": v for w, v in table.items()})
    summarize(table, vids, order, out)
    print("\nDone. Validation only; the test set was not touched.")


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
''',encoding='utf-8')

    def first_file(paths):
        return next((Path(p).expanduser().resolve() for p in paths if p and Path(p).expanduser().is_file()),None)
    paths=[backup/'V8_best8.pt',backup/'best8.pt',backup/'PulseVessel-V8-results.zip',
        home/'PulseVessel-V8/rvd-v8-01/best8.pt',home/'V8_best8.pt',home/'best8.pt',home/'PulseVessel-V8-results.zip']
    weight=first_file([V8_PATH] if V8_PATH else paths)
    if not weight:raise FileNotFoundError("Set V8_PATH to V8_best8.pt or PulseVessel-V8-results.zip. Check your mounted Drive account.")
    local=project/'checkpoint.pt'
    if weight.suffix.lower()=='.zip':
        with zipfile.ZipFile(weight) as z:
            item=next((n for n in z.namelist() if Path(n).name in ('V8_best8.pt','best8.pt')),None)
            if not item or z.getinfo(item).file_size>50000000:raise ValueError('Expected best8.pt in V8 results ZIP')
            with z.open(item) as src,local.open('wb') as dst:shutil.copyfileobj(src,dst)
    else:shutil.copyfile(weight,local)
    sha=hashlib.sha256(local.read_bytes()).hexdigest()
    if sha!='491efa33601e9450994624a449af5adcb7afb8bb487db133017dbe4789d55606':
        raise ValueError('This differs from the verified V8 step 500 weights. Set V8_PATH to the original PulseVessel-V8-results.zip or V8_best8.pt.')
    print('Verified V8 checkpoint',weight,flush=True)
    if not Path(FT_PATH).is_file():raise FileNotFoundError('Set FT_PATH to finetune_best.pt from the fine-tune run')
    print('Fine-tuned checkpoint',FT_PATH,flush=True)
    root=project/'data'
    archive=None
    def extracted(d):
        if not d:return
        d=Path(d).expanduser().resolve()
        for s in [d/'Labels/Spatial',d/'Spatial',d]:
            if (s/'metadata/validation.json').is_file() and (s/'images').is_dir() and (s/'masks/Binary').is_dir():return s
    dirs=[RVD_PATH] if RVD_PATH else [home/'rvd-pv5-f97b82c3',home/'rvd-data',home,*sorted(home.glob('rvd-*')),*sorted(home.glob('pv-*/data')),backup.parent.parent/'RVD',backup.parent.parent]
    found=next((r for r in map(extracted,dirs) if r),None)
    if found:root=found
    else:
        zs=[RVD_PATH] if RVD_PATH else [home/'RVD Labels.zip',home/'Labels.zip',*(home/'rvd-archives').glob('*.zip'),backup.parent.parent/'RVD Labels.zip',backup.parent.parent/'Labels.zip']
        archive=first_file(zs)
        if RVD_PATH and not archive:raise FileNotFoundError('Check RVD_PATH. Expected RVD Labels.zip or the extracted Labels/Spatial folder.')
        if not archive:
            if not colab or not RVD_DRIVE_ID:raise FileNotFoundError('Set RVD_PATH to RVD Labels.zip')
            print('Looking in your linked RVD Drive folder. Authorize the account with access to the labels.',flush=True)
            from google.colab import auth
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaIoBaseDownload
            import google.auth
            auth.authenticate_user()
            api=build("drive","v3",credentials=google.auth.default()[0],cache_discovery=False).files()
            spec=importlib.util.spec_from_file_location('gap_drive',project/'pvdrive.py')
            mod=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            archive=mod.fetch_archive(api,MediaIoBaseDownload,RVD_DRIVE_ID,home/'rvd-archives')
    print('RVD',archive or root,flush=True)
    print('Resume cache',cache,flush=True)
    cfg=dict(out=str(out),cache=str(cache),root=str(root),archive=str(archive) if archive else None,ck=str(local),ft=str(FT_PATH),tile=TILE)
    (project/'settings.json').write_text(json.dumps(cfg))
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    req={'skimage':'scikit-image','scipy':'scipy','cv2':'opencv-python-headless','PIL':'Pillow'}
    missing=[name for module,name in req.items() if importlib.util.find_spec(module) is None]
    if missing:subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True,env=env)
    with subprocess.Popen([sys.executable,'-u','blend.py','settings.json'],cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
        try:
            for line in proc.stdout:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('Check the error above. Finished videos are kept in the resume cache, so running the cell again continues from there.')
        except KeyboardInterrupt:
            proc.terminate()
            raise
    (out/'run.json').write_text(json.dumps({'checkpoint_sha256':sha,'step':500,'tile':TILE,'views':4,'training':False,'split':'validation'},indent=2))
    pack=project/'PulseVessel-blend_v1.0.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file():z.write(f,str(f.relative_to(out)))
        for f in project.iterdir():
            if f.suffix=='.py':z.write(f,'code/'+f.name)
    with zipfile.ZipFile(pack) as z:
        if z.testzip() is not None:raise IOError('Result ZIP integrity error')
    print('Local ZIP',pack)
    if SAVE_TO_DRIVE:
        dest=drive_root/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+project.name[-6:])
        try:
            dest.mkdir(exist_ok=False,parents=True)
            shutil.copyfile(pack,dest/pack.name)
            print('Saved to Drive',dest/pack.name)
        except Exception as exc:print('Drive save failed. Keep the local download.',exc)
    if DOWNLOAD and colab:
        from google.colab import files
        files.download(str(pack))
    return project,out,pack
BLEND_PROJECT,BLEND_RESULTS,BLEND_ZIP=launch_blend()
