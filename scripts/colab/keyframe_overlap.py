BACKUP = "/content/drive/MyDrive/PulseVessel_BACKUP/2026-12-16_17-17-37"
V8_PATH = ""
HIRES_PATHS = []
CONVNEXT_PATH = ""
SIDE = 1024
FT_PATH = "/content/drive/MyDrive/PulseVessel_FT/cache_v1/finetune_best.pt"
RVD_PATH = ""
RVD_DRIVE_ID = "1wJb42R3WqYkY9HcF2xVzQkZ_x_Ypagcn"
TILE = 640
SAVE_TO_DRIVE = True
DOWNLOAD = True

def launch_iou():
    import os,sys,tempfile,hashlib,zipfile,shutil,subprocess,importlib.util,json
    from pathlib import Path
    from datetime import datetime, timezone
    colab='google.colab' in sys.modules
    home=Path('/content') if Path('/content').is_dir() else Path.cwd()
    if colab and not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    backup=Path(BACKUP).expanduser().resolve()
    project=Path(tempfile.mkdtemp(prefix="pv-iou-",dir=home))
    out=project/'results'
    drive_root=backup.parent.parent/'PulseVessel_IoU'
    cache=(drive_root if SAVE_TO_DRIVE and drive_root.parent.is_dir() else home/'PulseVessel_IoU')/'cache_v1'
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

    (project/'iou.py').write_text(r'''import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import gap
from data9 import pairs, read_rgb, separated, skeleton, truth, unpack
from model8 import Vessel8
from reference import DCGNet, features, fov_from_image

SIZES = (0, 50, 100, 200, 400, 800, 1600)
STEPS = (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)
FAMILY_NAMES = {"NRA": "PulseVessel-Net-NRA", "H": "PulseVessel-Net, 1,024 px, three runs", "C": "ConvNeXt-Small U-Net",
                "compact": "Compact ensemble (PulseVessel-Net networks only)", "mixed": "Mixed ensemble (with ConvNeXt U-Net)"}


class PretrainedSeg(nn.Module):
    def __init__(self, arch, in_channels=5):
        super().__init__()
        import segmentation_models_pytorch as smp
        decoder, encoder = arch.split(":", 1)
        self.net = getattr(smp, decoder)(encoder_name=encoder, encoder_weights=None, in_channels=in_channels, classes=1)
        self.net.segmentation_head = nn.Sequential(nn.Identity(), self.net.segmentation_head)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 32, (-W) % 32
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return {"logits": self.net(x)[..., :H, :W]}


def load_v8(path, dev):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    m = Vessel8()
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to(dev)


def load_repo(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {}) or {}
    arch = cfg.get("arch") or "dcgnet"
    m = DCGNet(cfg.get("width", 32)) if arch == "dcgnet" else PretrainedSeg(arch)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to(dev), arch


def shrink(im, side):
    s = side / max(im.shape[:2])
    if s >= 1:
        return im
    return cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def lowres_prob(im, model, dev, side):
    x = torch.from_numpy(features(shrink(im, side)).astype(np.float16).transpose(2, 0, 1)).float()[None].to(dev)
    acc = None
    for dims in ((), (-1,), (-2,), (-2, -1)):
        xv = torch.flip(x, dims) if dims else x
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(xv)["logits"].float())
        p = torch.flip(p, dims) if dims else p
        acc = p if acc is None else acc + p
    p = (acc / 4)[0, 0].float().cpu().numpy()
    return cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)


def q8(p, field):
    q = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
    q[~field] = 0
    return q


def members(im, field, nets, dev, tile, side):
    out = {}
    for name, (kind, net) in nets.items():
        p = gap.probability(im, field, net, tile) if kind == "native" else lowres_prob(im, net, dev, side)
        out[name] = q8(p, field)
    return out


def combine(maps, weights):
    p = np.zeros(next(iter(maps.values())).shape, np.float32)
    for k, w in weights.items():
        p += np.float32(w) * maps[k]
    return p / 255.0


def candidates(present):
    H = [m for m in ("H1", "H2", "H3") if m in present]
    out = {"NRA": {"NR": 0.5, "FT": 0.5}}
    if H:
        out["H"] = {h: 1 / len(H) for h in H}
        for w in (0.25, 0.5, 0.75):
            out[f"NRA+H {w:.2f}"] = {"NR": w / 2, "FT": w / 2, **{h: (1 - w) / len(H) for h in H}}
    if "C" in present:
        out["C"] = {"C": 1.0}
        g = (0.0, 0.25, 0.5, 0.75)
        for a in g:
            for b in g:
                c = round(1 - a - b, 2)
                if c < 0.25 or a + b == 0 or (b > 0 and not H):
                    continue
                w = {"NR": a / 2, "FT": a / 2, "C": c}
                if b:
                    w.update({h: b / len(H) for h in H})
                out[f"mix {a:.2f}/{b:.2f}/{c:.2f}"] = w
    return out


def family(name):
    if name in ("NRA", "H", "C"):
        return name
    return "compact" if name.startswith("NRA+H") else "mixed"


def hists(p, y, thin):
    k = np.minimum((p * 1000).astype(np.int32), 999)
    return np.stack([np.bincount(k[y], minlength=1000), np.bincount(k[~y], minlength=1000), np.bincount(k[thin], minlength=1000)])


def from_top(h):
    return h[..., ::-1].cumsum(-1)[..., ::-1]


def scores(tp, fp, n, b, th=None, tn_=None):
    tp, fp, n, b = (np.asarray(v, np.float64) for v in (tp, fp, n, b))
    tn, fn = b - fp, n - tp
    d = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    db = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    r = dict(mIoU=50 * (tp / np.maximum(tp + fp + fn, 1) + tn / np.maximum(tn + fp + fn, 1)), mF1=50 * (d + db),
             mAcc=50 * (tp / np.maximum(n, 1) + tn / np.maximum(b, 1)), dice=100 * d,
             precision=100 * tp / np.maximum(tp + fp, 1), sensitivity=100 * tp / np.maximum(n, 1))
    if th is not None:
        r["thinCL"] = 100 * np.asarray(th, np.float64) / max(float(tn_), 1)
    return r


def clean(binary, size):
    if size <= 0:
        return binary
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.view(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= size
    keep[0] = False
    return keep[lab]


def fragment_counts(b0, yf, tf):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b0.view(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    lab = lab.ravel()
    hit = np.bincount(lab, weights=yf, minlength=n)
    thn = np.bincount(lab, weights=tf, minlength=n)
    rows = []
    for size in SIZES:
        keep = area >= size
        keep[0] = False
        tp = hit[keep].sum()
        rows.append([tp, area[keep].sum() - tp, thn[keep].sum()])
    return np.array(rows)


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def frame_targets(k):
    im = read_rgb(k.image)
    field = fov_from_image(im)
    y = truth(k)
    thin = skeleton(y)[1]
    if y.shape != im.shape[:2]:
        raise ValueError("Image and mask dimensions differ")
    return im, field, y, thin


def validation_maps(keys, nets, dev, c, cache):
    cache.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    for n, k in enumerate(keys, 1):
        f = cache / f"{k.video}_{k.frame}.npz"
        if f.exists():
            continue
        im, field, y, thin = frame_targets(k)
        maps = members(im, field, nets, dev, c["tile"], c["side"])
        tmp = cache / f"{k.video}_{k.frame}.part"
        with tmp.open("wb") as h:
            np.savez_compressed(h, **maps)
        tmp.replace(f)
        if n % 8 == 0:
            el = time.monotonic() - tic
            print(f"Validation keyframe {n}/{len(keys)} | about {el / n * (len(keys) - n) / 60:.1f} min left", flush=True)


def select(keys, cands, cache, out):
    names = list(cands)
    H = {m: np.zeros((3, 1000), np.int64) for m in names}
    N = B = T = 0
    loaded = []
    for k in keys:
        im, field, y, thin = frame_targets(k)
        z = np.load(cache / f"{k.video}_{k.frame}.npz")
        maps = {m: z[m] for m in z.files}
        for m in names:
            H[m] += hists(combine(maps, cands[m]), y, thin)
        N, B, T = N + int(y.sum()), B + int((~y).sum()), T + int(thin.sum())
        loaded.append(k)
    grid = np.arange(1000) / 1000
    lo, hi = 50, 950
    rows, best = [], {}
    for m in names:
        cum = from_top(H[m])
        s = scores(cum[0], cum[1], N, B, cum[2], T)
        i = lo + int(np.argmax(s["mIoU"][lo:hi]))
        r = dict(candidate=m, family=family(m), cutoff=float(grid[i]), **{q: float(s[q][i]) for q in s})
        rows.append(r)
        f = family(m)
        if f not in best or r["mIoU"] > best[f]["mIoU"]:
            best[f] = r
    write(out / "validation_candidates.csv", rows)
    print("\nValidation | every candidate at its own best cutoff (mIoU)")
    for r in rows:
        print(f"  {r['candidate']:22} cutoff {r['cutoff']:.3f} | mIoU {r['mIoU']:.2f} | mF1 {r['mF1']:.2f} | thin {r['thinCL']:.2f}")
    print("\nValidation | small-fragment removal for the best weights of each family")
    chosen = {}
    for f, r in best.items():
        w = cands[r["candidate"]]
        cuts = [round(r["cutoff"] + d, 3) for d in STEPS]
        acc = np.zeros((len(cuts), len(SIZES), 3), np.float64)
        for k in loaded:
            im, field, y, thin = frame_targets(k)
            z = np.load(cache / f"{k.video}_{k.frame}.npz")
            p = combine({m: z[m] for m in z.files}, w)
            yf, tf = y.ravel().astype(np.float32), thin.ravel().astype(np.float32)
            for i, cut in enumerate(cuts):
                acc[i] += fragment_counts(p >= cut, yf, tf)
        s = scores(acc[..., 0], acc[..., 1], N, B, acc[..., 2], T)
        i, j = np.unravel_index(int(np.argmax(s["mIoU"])), s["mIoU"].shape)
        chosen[f] = dict(family=f, candidate=r["candidate"], weights=w, raw_cutoff=r["cutoff"], cutoff=cuts[i], min_fragment=SIZES[j],
                         val_mIoU_raw=r["mIoU"], val_mF1_raw=r["mF1"], val_mIoU=float(s["mIoU"][i, j]), val_mF1=float(s["mF1"][i, j]),
                         val_thin=float(s["thinCL"][i, j]))
        print(f"  {FAMILY_NAMES[f]:48} weights {r['candidate']:20} | cutoff {cuts[i]:.3f} | smallest kept fragment {SIZES[j]:4d} px |"
              f" mIoU {r['mIoU']:.2f} -> {s['mIoU'][i, j]:.2f} | mF1 {r['mF1']:.2f} -> {s['mF1'][i, j]:.2f}")
    return chosen


def test_counts(keys, nets, dev, c, chosen, cache):
    videos = sorted({k.video for k in keys})
    fams = list(chosen)
    tic = time.monotonic()
    for n, v in enumerate(videos, 1):
        done = cache / f"{v}.npz"
        if done.exists():
            continue
        R = []
        for k in sorted([k for k in keys if k.video == v], key=lambda k: k.frame):
            im, field, y, thin = frame_targets(k)
            maps = members(im, field, nets, dev, c["tile"], c["side"])
            row = [int(y.sum()), int((~y).sum()), int(thin.sum())]
            for f in fams:
                p = combine(maps, chosen[f]["weights"])
                for cut, size in ((chosen[f]["raw_cutoff"], 0), (chosen[f]["cutoff"], chosen[f]["min_fragment"])):
                    b = clean(p >= cut, size)
                    row += [int((b & y).sum()), int((b & ~y).sum()), int((b & thin).sum())]
            R.append(row)
        tmp = cache / f"{v}.part"
        with tmp.open("wb") as h:
            np.savez_compressed(h, rows=np.array(R, np.int64), frames=np.array(sorted(k.frame for k in keys if k.video == v)))
        tmp.replace(done)
        el = time.monotonic() - tic
        print(f"Test video {n}/{len(videos)} done | about {el / n * (len(videos) - n) / 60:.1f} min left", flush=True)
    return videos


def summarize(videos, cache, chosen, out):
    fams = list(chosen)
    rows, vid = [], []
    for v in videos:
        z = np.load(cache / f"{v}.npz")
        for r in z["rows"]:
            rows.append(r)
            vid.append(v)
    A = np.array(rows, np.float64)
    vid = np.array(vid)
    n, b, t = A[:, 0], A[:, 1], A[:, 2]

    def col(f, clean_):
        i = 3 + 6 * fams.index(f) + (3 if clean_ else 0)
        return A[:, i], A[:, i + 1], A[:, i + 2]

    print(f"\nRVD TEST SET | {len(A)} keyframes, {len(videos)} videos | every setting fixed on validation beforehand")
    print(f"{'model':48} | {'fragments':14} | mIoU  | mF1   | mAcc  | Dice  | Prec. | Sens. | Thin")
    table = []
    for f in fams:
        for clean_ in (False, True):
            tp, fp, th = col(f, clean_)
            s = scores(tp.sum(), fp.sum(), n.sum(), b.sum(), th.sum(), t.sum())
            s_ = chosen[f]["min_fragment"]
            lab = (f"drop < {s_} px" if s_ else "none dropped") if clean_ else "all kept"
            table.append(dict(model=FAMILY_NAMES[f], fragments=lab,
                              cutoff=chosen[f]["cutoff"] if clean_ else chosen[f]["raw_cutoff"], weights=json.dumps(chosen[f]["weights"]),
                              **{q: round(float(s[q]), 3) for q in s}))
            print(f"{FAMILY_NAMES[f]:48} | {lab:14} | {s['mIoU']:5.2f} | {s['mF1']:5.2f} | {s['mAcc']:5.2f} | {s['dice']:5.2f} | "
                  f"{s['precision']:5.2f} | {s['sensitivity']:5.2f} | {s['thinCL']:5.2f}")
    write(out / "test_overlap.csv", table)
    print("Checks against earlier runs (all kept): NRA about 69.5 mIoU, 1,024-px runs about 70.0, ConvNeXt U-Net about 70.2")
    print("Published on RVD (mean of three splits): Mask2Former Swin-B-1k mIoU 71.20, mF1 80.38; Swin-L mIoU 74.09, mF1 80.63")

    uv = np.unique(vid)
    per = lambda a: np.stack([a[vid == v].sum(0) for v in uv])
    idx = np.random.default_rng(2028).integers(0, len(uv), (10000, len(uv)))
    W = np.stack([np.bincount(k, minlength=len(uv)) for k in idx]).astype(np.float64)
    pn, pb = per(n), per(b)

    def boot(f, clean_):
        tp, fp, _ = col(f, clean_)
        ptp, pfp = per(tp), per(fp)
        one = scores(ptp.sum(), pfp.sum(), pn.sum(), pb.sum())
        many = scores(W @ ptp, W @ pfp, W @ pn, W @ pb)
        return one, many

    pairs_ = [((f, True), ("NRA", True)) for f in fams if f != "NRA"]
    if "compact" in fams and "H" in fams:
        pairs_.append((("compact", True), ("H", True)))
    if "mixed" in fams and "C" in fams:
        pairs_.append((("mixed", True), ("C", True)))
    print(f"\nPaired differences, video bootstrap (10,000 resamples of {len(uv)} videos)")
    out_rows = []
    for (f1, c1), (f2, c2) in pairs_:
        a1, m1 = boot(f1, c1)
        a2, m2 = boot(f2, c2)
        r = dict(first=FAMILY_NAMES[f1] + (" cleaned" if c1 else ""), second=FAMILY_NAMES[f2] + (" cleaned" if c2 else ""))
        for q in ("mIoU", "mF1"):
            d = m1[q] - m2[q]
            r[f"{q}_change"] = float(a1[q] - a2[q])
            r[f"{q}_low"], r[f"{q}_high"] = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        out_rows.append(r)
        print(f"{r['first']} vs {r['second']}: mIoU {r['mIoU_change']:+.2f} [{r['mIoU_low']:+.2f}, {r['mIoU_high']:+.2f}] |"
              f" mF1 {r['mF1_change']:+.2f} [{r['mF1_low']:+.2f}, {r['mF1_high']:+.2f}]")
    if out_rows:
        write(out / "test_overlap_pairs.csv", out_rows)


def run(c):
    out = Path(c["out"])
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {"NR": ("native", load_v8(c["ck"], dev)), "FT": ("native", load_v8(c["ft"], dev))}
    for i, p in enumerate(c.get("hires") or [], 1):
        m, arch = load_repo(p, dev)
        if arch != "dcgnet":
            raise ValueError(f"{p} is not a PulseVessel-Net checkpoint")
        nets[f"H{i}"] = ("low", m)
    if c.get("convnext"):
        m, arch = load_repo(c["convnext"], dev)
        nets["C"] = ("low", m)
        print("ConvNeXt U-Net:", arch, flush=True)
    print("Networks:", ", ".join(nets), "|", dev, "| no training", flush=True)
    root = Path(c["root"])
    if c.get("archive"):
        unpack(c["archive"], root, ["validation", "testing"])
    val = pairs(root, "validation", demo=bool(c.get("demo")))
    test = pairs(root, "testing", demo=bool(c.get("demo")))
    separated(val, test)
    print(f"Validation {len(val)} keyframes | test {len(test)} keyframes | no overlap", flush=True)
    cache = Path(c["cache"])
    tag = "_".join(sorted(nets))
    validation_maps(val, nets, dev, c, cache / f"val_{tag}")
    cands = candidates(set(nets))
    sel_file = out / "selection.json"
    chosen = select(val, cands, cache / f"val_{tag}", out)
    sel_file.write_text(json.dumps(dict(networks=list(nets), chosen=chosen, sizes=SIZES), indent=2))
    (cache / f"selection_{tag}.json").write_text(sel_file.read_text())
    print("\nSelection written before the test set was opened:", sel_file, flush=True)
    tcache = cache / f"test_{tag}"
    tcache.mkdir(parents=True, exist_ok=True)
    old = cache / f"selection_{tag}_used.json"
    if old.exists() and json.loads(old.read_text())["chosen"] != json.loads(sel_file.read_text())["chosen"]:
        raise RuntimeError("The validation selection changed since the test cache was started. Delete the test cache folder to restart.")
    old.write_text(sel_file.read_text())
    with torch.inference_mode():
        videos = test_counts(test, nets, dev, c, chosen, tcache)
    summarize(videos, tcache, chosen, out)
    print("\nDone. Weights, cutoffs and fragment sizes were fixed on validation; do not tune anything on these numbers.")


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
    md=Path('/content/drive/MyDrive')
    roots=[md/'pulsevessel_runs',backup.parent.parent/'pulsevessel_runs',*sorted(md.glob('*/pulsevessel_runs')),*sorted(md.glob('*/*/pulsevessel_runs'))]
    if HIRES_PATHS:hires=[str(Path(p).expanduser().resolve()) for p in HIRES_PATHS if Path(p).expanduser().is_file()]
    else:
        hires=[]
        for r in roots:
            hires=[str(p) for p in sorted(r.glob('hires_seed*/model.pt'))]
            if hires:break
    big=first_file([CONVNEXT_PATH] if CONVNEXT_PATH else [p for r in roots for p in sorted(r.glob('big_seed*/model.pt'))])
    print('1,024-px PulseVessel-Net runs found:',len(hires),flush=True)
    for h_ in hires:print('  ',h_,flush=True)
    print('ConvNeXt U-Net:',big if big else 'not found',flush=True)
    if not hires and not big:raise FileNotFoundError('Neither the 1,024-px runs nor the ConvNeXt U-Net were found. Set HIRES_PATHS and CONVNEXT_PATH (folder pulsevessel_runs in your Drive).')
    if not Path(FT_PATH).is_file():raise FileNotFoundError('Set FT_PATH to finetune_best.pt')
    print('Fine-tuned checkpoint',FT_PATH,'sha256',hashlib.sha256(Path(FT_PATH).read_bytes()).hexdigest()[:16],flush=True)
    root=project/'data'
    archive=None
    def extracted(d):
        if not d:return
        d=Path(d).expanduser().resolve()
        for s in [d/'Labels/Spatial',d/'Spatial',d]:
            if (s/'metadata/testing.json').is_file() and (s/'masks/Binary').is_dir() and len(list((s/'images').glob('*')))>=300:return s
    zs=[RVD_PATH] if RVD_PATH and Path(RVD_PATH).suffix.lower()=='.zip' else [*(home/'rvd-archives').glob('*.zip'),home/'RVD Labels.zip',home/'Labels.zip',backup.parent.parent/'RVD Labels.zip',backup.parent.parent/'Labels.zip']
    archive=first_file(zs)
    if not archive:
        dirs=[RVD_PATH] if RVD_PATH else [home/'rvd-data',*sorted(home.glob('rvd-*')),backup.parent.parent/'RVD',backup.parent.parent]
        found=next((r for r in map(extracted,dirs) if r),None)
        if found:root=found
        else:
            if not colab or not RVD_DRIVE_ID:raise FileNotFoundError('Set RVD_PATH to RVD Labels.zip')
            print('Looking in your linked RVD Drive folder. Authorize the account with access to the labels.',flush=True)
            from google.colab import auth
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaIoBaseDownload
            import google.auth
            auth.authenticate_user()
            api=build("drive","v3",credentials=google.auth.default()[0],cache_discovery=False).files()
            spec=importlib.util.spec_from_file_location('test_drive',project/'pvdrive.py')
            mod=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            archive=mod.fetch_archive(api,MediaIoBaseDownload,RVD_DRIVE_ID,home/'rvd-archives')
    print('RVD',archive or root,flush=True)
    print('Resume cache',cache,flush=True)
    cfg=dict(out=str(out),cache=str(cache),root=str(root),archive=str(archive) if archive else None,ck=str(local),ft=str(FT_PATH),hires=hires,convnext=str(big) if big else None,side=SIDE,tile=TILE)
    (project/'settings.json').write_text(json.dumps(cfg))
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    req={'skimage':'scikit-image','scipy':'scipy','cv2':'opencv-python-headless','PIL':'Pillow'}
    missing=[name for module,name in req.items() if importlib.util.find_spec(module) is None]
    if big and importlib.util.find_spec('segmentation_models_pytorch') is None:missing.append('segmentation-models-pytorch>=0.5')
    if big and importlib.util.find_spec('timm') is None:missing.append('timm')
    if missing:subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True,env=env)
    with subprocess.Popen([sys.executable,'-u','iou.py','settings.json'],cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
        try:
            for line in proc.stdout:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('Check the error above. Finished videos are kept in the resume cache, so running the cell again continues from there.')
        except KeyboardInterrupt:
            proc.terminate()
            raise
    (out/'run.json').write_text(json.dumps({'v8_sha256':sha,'hires':hires,'convnext':str(big) if big else None,'side':SIDE,'tile':TILE,'views':4,'training':False,'selection':'validation only'},indent=2))
    pack=project/'PulseVessel-iou_v1.0.zip'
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
IOU_PROJECT,IOU_RESULTS,IOU_ZIP=launch_iou()
