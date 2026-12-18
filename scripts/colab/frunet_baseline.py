BACKUP = "/content/drive/MyDrive/PulseVessel_BACKUP/2026-12-16_17-17-37"
RVD_PATH = ""
RVD_DRIVE_ID = "1wJb42R3WqYkY9HcF2xVzQkZ_x_Ypagcn"
NRA_COUNTS = ""
EPOCHS = 40
EPOCH_ITERS = 305
BATCH = 512
SAVE_TO_DRIVE = True
DOWNLOAD = True

def launch_frunet():
    import os,sys,tempfile,zipfile,shutil,subprocess,importlib.util,json
    from pathlib import Path
    from datetime import datetime, timezone
    colab='google.colab' in sys.modules
    home=Path('/content') if Path('/content').is_dir() else Path.cwd()
    if colab and not Path('/content/drive/MyDrive').is_dir():
        from google.colab import drive
        drive.mount('/content/drive')
    backup=Path(BACKUP).expanduser().resolve()
    md=backup.parent.parent
    project=Path(tempfile.mkdtemp(prefix="pv-frunet-",dir=home))
    out=project/'results'
    drive_root=md/'PulseVessel_FRUNet'
    run=(drive_root if SAVE_TO_DRIVE and md.is_dir() else home/'PulseVessel_FRUNet')/'run_v1'
    run.mkdir(parents=True,exist_ok=True)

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

    (project/'frunet.py').write_text(r'''import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

import gap
from data9 import pairs, read_rgb, separated, truth, unpack
from metrics import counts, grid
from reference import fov_from_image

cv2.setNumThreads(2)

PATCH = 48
LR, WD = 1e-4, 1e-5
SEED = 42
THRESH, THRESH_LOW = 0.5, 0.3
DTI_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
NRA_POINTS = (0.561, 0.490, 0.375, 0.260)
NRA_VAL = dict(n=8207990, b=199152010, thin=219073,
               points={0.561: dict(TP=5540619, FP=4232684, hits=73072),
                       0.490: dict(TP=5752496, FP=4870031, hits=82289),
                       0.375: dict(TP=6077622, FP=6104997, hits=96930),
                       0.260: dict(TP=6370368, FP=7522391, hits=109592)})
OVERLAY = ("0293", "1214", "0029")
BOOT = 10000


def init_he(module, neg_slope=1e-2):
    if isinstance(module, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        module.weight = nn.init.kaiming_normal_(module.weight, a=neg_slope)
        if module.bias is not None:
            module.bias = nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=neg_slope)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)


class conv(nn.Module):
    def __init__(self, in_c, out_c, dp=0):
        super(conv, self).__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.conv = nn.Sequential(
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.Dropout2d(dp),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.Dropout2d(dp),
            nn.LeakyReLU(0.1, inplace=True))

    def forward(self, x):
        return self.conv(x)


class feature_fuse(nn.Module):
    def __init__(self, in_c, out_c):
        super(feature_fuse, self).__init__()
        self.conv11 = nn.Conv2d(in_c, out_c, kernel_size=1, padding=0, bias=False)
        self.conv33 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False)
        self.conv33_di = nn.Conv2d(in_c, out_c, kernel_size=3, padding=2, bias=False, dilation=2)
        self.norm = nn.BatchNorm2d(out_c)

    def forward(self, x):
        x1 = self.conv11(x)
        x2 = self.conv33(x)
        x3 = self.conv33_di(x)
        out = self.norm(x1 + x2 + x3)
        return out


class up(nn.Module):
    def __init__(self, in_c, out_c, dp=0):
        super(up, self).__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=2, padding=0, stride=2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=False))

    def forward(self, x):
        x = self.up(x)
        return x


class down(nn.Module):
    def __init__(self, in_c, out_c, dp=0):
        super(down, self).__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=2, padding=0, stride=2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=True))

    def forward(self, x):
        x = self.down(x)
        return x


class block(nn.Module):
    def __init__(self, in_c, out_c, dp=0, is_up=False, is_down=False, fuse=False):
        super(block, self).__init__()
        self.in_c = in_c
        self.out_c = out_c
        if fuse == True:
            self.fuse = feature_fuse(in_c, out_c)
        else:
            self.fuse = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1)
        self.is_up = is_up
        self.is_down = is_down
        self.conv = conv(out_c, out_c, dp=dp)
        if self.is_up == True:
            self.up = up(out_c, out_c // 2)
        if self.is_down == True:
            self.down = down(out_c, out_c * 2)

    def forward(self, x):
        if self.in_c != self.out_c:
            x = self.fuse(x)
        x = self.conv(x)
        if self.is_up == False and self.is_down == False:
            return x
        elif self.is_up == True and self.is_down == False:
            x_up = self.up(x)
            return x, x_up
        elif self.is_up == False and self.is_down == True:
            x_down = self.down(x)
            return x, x_down
        else:
            x_up = self.up(x)
            x_down = self.down(x)
            return x, x_up, x_down


class FR_UNet(nn.Module):
    def __init__(self, num_classes=1, num_channels=1, feature_scale=2, dropout=0.2, fuse=True, out_ave=True):
        super(FR_UNet, self).__init__()
        self.out_ave = out_ave
        filters = [64, 128, 256, 512, 1024]
        filters = [int(x / feature_scale) for x in filters]
        self.block1_3 = block(num_channels, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block1_2 = block(filters[0], filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block1_1 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block10 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block11 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block12 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=False, fuse=fuse)
        self.block13 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=False, fuse=fuse)
        self.block2_2 = block(filters[1], filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block2_1 = block(filters[1] * 2, filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block20 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block21 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block22 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block3_1 = block(filters[2], filters[2], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block30 = block(filters[2] * 2, filters[2], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block31 = block(filters[2] * 3, filters[2], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block40 = block(filters[3], filters[3], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.final1 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final2 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final3 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final4 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final5 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.fuse = nn.Conv2d(5, num_classes, kernel_size=1, padding=0, bias=True)
        self.apply(init_he)

    def forward(self, x):
        x1_3, x_down1_3 = self.block1_3(x)
        x1_2, x_down1_2 = self.block1_2(x1_3)
        x2_2, x_up2_2, x_down2_2 = self.block2_2(x_down1_3)
        x1_1, x_down1_1 = self.block1_1(torch.cat([x1_2, x_up2_2], dim=1))
        x2_1, x_up2_1, x_down2_1 = self.block2_1(torch.cat([x_down1_2, x2_2], dim=1))
        x3_1, x_up3_1, x_down3_1 = self.block3_1(x_down2_2)
        x10, x_down10 = self.block10(torch.cat([x1_1, x_up2_1], dim=1))
        x20, x_up20, x_down20 = self.block20(torch.cat([x_down1_1, x2_1, x_up3_1], dim=1))
        x30, x_up30 = self.block30(torch.cat([x_down2_1, x3_1], dim=1))
        _, x_up40 = self.block40(x_down3_1)
        x11, x_down11 = self.block11(torch.cat([x10, x_up20], dim=1))
        x21, x_up21 = self.block21(torch.cat([x_down10, x20, x_up30], dim=1))
        _, x_up31 = self.block31(torch.cat([x_down20, x30, x_up40], dim=1))
        x12 = self.block12(torch.cat([x11, x_up21], dim=1))
        _, x_up22 = self.block22(torch.cat([x_down11, x21, x_up31], dim=1))
        x13 = self.block13(torch.cat([x12, x_up22], dim=1))
        if self.out_ave == True:
            output = (self.final1(x1_1) + self.final2(x10) + self.final3(x11) + self.final4(x12) + self.final5(x13)) / 5
        else:
            output = self.final5(x13)
        return output


def grey(im):
    return np.asarray(Image.fromarray(im).convert("L"))


def unit(g):
    g = g.astype(np.float32)
    lo, hi = float(g.min()), float(g.max())
    return (g - lo) / max(hi - lo, 1.0)


def load_split(keys, workers=8):
    def one(k):
        g = grey(read_rgb(k.image))
        y = truth(k)
        if g.shape != y.shape or min(g.shape) < PATCH:
            raise ValueError(f"Check {k.image}")
        return g, y, float(g.min()), float(g.max())

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, keys))
    G, M, lo, hi = zip(*out)
    return list(G), list(M), np.array(lo, np.float32), np.array(hi, np.float32)


class Patches:

    def __init__(self, G, M, lo, hi):
        self.G, self.M, self.lo, self.hi = G, M, lo, hi
        self.H = np.array([g.shape[0] for g in G])
        self.W = np.array([g.shape[1] for g in G])

    def draw(self, rng, n):
        i = rng.integers(0, len(self.G), n)
        y0 = (rng.random(n) * (self.H[i] - PATCH + 1)).astype(np.int64)
        x0 = (rng.random(n) * (self.W[i] - PATCH + 1)).astype(np.int64)
        xs = np.empty((n, PATCH, PATCH), np.uint8)
        ms = np.empty((n, PATCH, PATCH), np.uint8)
        for j in range(n):
            a, b, c = i[j], y0[j], x0[j]
            xs[j] = self.G[a][b:b + PATCH, c:c + PATCH]
            ms[j] = self.M[a][b:b + PATCH, c:c + PATCH]
        aug = rng.random((n, 3))
        return xs, ms, self.lo[i], self.hi[i], aug


def to_device(xs, ms, lo, hi, dev):
    x = torch.from_numpy(xs).to(dev, non_blocking=True).float()[:, None]
    lo = torch.from_numpy(lo).to(dev)[:, None, None, None]
    hi = torch.from_numpy(hi).to(dev)[:, None, None, None]
    x = (x - lo) / torch.clamp(hi - lo, min=1.0)
    y = torch.from_numpy(ms).to(dev, non_blocking=True).float()[:, None]
    return x, y


def augment(x, y, aug):
    a = torch.from_numpy(aug).to(x.device)
    z = torch.cat([x, y], 1)
    z = torch.where((a[:, 0] < 0.5)[:, None, None, None], z.flip(-1), z)
    z = torch.where((a[:, 1] < 0.5)[:, None, None, None], z.flip(-2), z)
    k = torch.bucketize(a[:, 2].contiguous(), torch.tensor([0.25, 0.5, 0.75], device=x.device, dtype=a.dtype), right=True)
    turns = torch.tensor([2, 3, 1, 0], device=x.device)[k]
    out = z.clone()
    for r in (1, 2, 3):
        s = turns == r
        if bool(s.any()):
            out[s] = torch.rot90(z[s], r, (-2, -1))
    return out[:, :1].contiguous(memory_format=torch.channels_last), out[:, 1:]


def recipe_of(c):
    return dict(model="FR-UNet feature_scale 2 dropout 0.2 fuse out_ave", input="grey, per-image min-max", patch=PATCH,
                sampling="uniform random positions", batch=int(c["batch"]), epochs=int(c["epochs"]),
                epoch_iters=int(c["epoch_iters"]), optimiser="Adam", lr=LR, weight_decay=WD,
                schedule=f"cosine, T_max {int(c['epochs'])}, stepped per epoch", loss="BCE with logits",
                augmentation="hflip, vflip, rotation in {-180,-90,90,0}", amp=True, seed=SEED)


def save_atomic(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def val_patches(val, n, dev):
    G, M, lo, hi = load_split(val)
    P = Patches(G, M, lo, hi)
    xs, ms, l_, h_, _ = P.draw(np.random.default_rng(7), n)
    del G, M
    return to_device(xs, ms, l_, h_, dev)


@torch.inference_mode()
def monitor(model, vx, vy, dev):
    model.eval()
    tot, tp, fp, fn = 0.0, 0.0, 0.0, 0.0
    for s in range(0, len(vx), 512):
        x, y = vx[s:s + 512].contiguous(memory_format=torch.channels_last), vy[s:s + 512]
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            z = model(x)
        z = z.float()
        tot += float(nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum"))
        b = z >= 0
        tp += float((b & (y > 0)).sum())
        fp += float((b & (y == 0)).sum())
        fn += float((~b & (y > 0)).sum())
    model.train()
    return tot / vy.numel(), 200 * tp / max(2 * tp + fp + fn, 1)


def train(c, train_keys, val_keys, dev, run):
    recipe = recipe_of(c)
    final = run / "frunet_final.pt"
    if final.exists():
        ck = load_state(final)
        if ck["recipe"] != recipe:
            raise RuntimeError(f"{final} was trained with different settings. Move it away or restore the settings.")
        print(f"Training already finished: {final}", flush=True)
        return final, ck.get("log", [])
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = FR_UNet().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(c["epochs"]))
    cuda = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    start, log = 0, []
    state = run / "frunet_state.pt"
    if state.exists():
        ck = load_state(state)
        if ck["recipe"] != recipe:
            raise RuntimeError(f"{state} was started with different settings. Move it away or restore the settings.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = json.loads(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        if cuda and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        start, log = int(ck["epoch"]), list(ck["log"])
        print(f"Resuming FR-UNet training after epoch {start} of {c['epochs']} from {state}", flush=True)
    else:
        print("Starting FR-UNet training from scratch", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"FR-UNet {n_par / 1e6:.2f} M parameters | batch {c['batch']} | {c['epoch_iters']} batches per epoch | "
          f"{c['epochs']} epochs | {c['epochs'] * c['epoch_iters']:,} updates in total", flush=True)
    tic = time.monotonic()
    G, M, lo, hi = load_split(train_keys)
    src = Patches(G, M, lo, hi)
    print(f"Training keyframes in memory: {len(G)} ({time.monotonic() - tic:.0f} s)", flush=True)
    vx, vy = val_patches(val_keys, int(c["val_patches"]), dev)
    print(f"Validation monitor: {len(vx):,} fixed random patches from {len(val_keys)} validation keyframes "
          f"(progress only; the epoch-{c['epochs']} weights are kept, as in the original)", flush=True)
    E, I, B = int(c["epochs"]), int(c["epoch_iters"]), int(c["batch"])
    session_tic, session_iters = time.monotonic(), 0
    for epoch in range(start, E):
        model.train()
        lr_now = opt.param_groups[0]["lr"]
        tot = torch.zeros((), device=dev)
        t0 = time.monotonic()
        for it in range(I):
            xs, ms, l_, h_, aug = src.draw(rng, B)
            x, y = to_device(xs, ms, l_, h_, dev)
            x, y = augment(x, y, aug)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=cuda):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.detach().float()
            session_iters += 1
            if session_iters == 30:
                if cuda:
                    torch.cuda.synchronize()
                spd = (time.monotonic() - session_tic) / 30
                left = (E - epoch) * I - it - 1
                print(f"Speed after 30 updates: {spd:.2f} s per update | training about {left * spd / 60:.0f} min left, "
                      "then about 25 min to score validation and test", flush=True)
        sched.step()
        train_loss = float(tot) / I
        vloss, vdice = monitor(model, vx, vy, dev)
        dt = time.monotonic() - t0
        spd = (time.monotonic() - session_tic) / max(session_iters, 1)
        left = (E - epoch - 1) * I * spd
        row = dict(epoch=epoch + 1, lr=lr_now, train_bce=train_loss, val_patch_bce=vloss, val_patch_dice=vdice,
                   seconds=dt, sec_per_update=dt / I)
        log.append(row)
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                         rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if cuda else None, epoch=epoch + 1, log=log, recipe=recipe), state)
        print(f"Epoch {epoch + 1:2d}/{E} | lr {lr_now:.2e} | train BCE {train_loss:.4f} | validation patches BCE {vloss:.4f}, "
              f"Dice {vdice:.2f} | {dt / 60:.1f} min | training about {left / 60:.0f} min left | saved", flush=True)
    save_atomic(dict(model=model.state_dict(), recipe=recipe, log=log), final)
    print(f"Training finished. Epoch-{E} weights: {final}", flush=True)
    return final, log


def load_model(path, dev):
    ck = load_state(path)
    m = FR_UNet()
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to(dev).to(memory_format=torch.channels_last)


@torch.inference_mode()
def tiled(model, t, core=896, margin=128):
    H, W = t.shape[-2:]
    out = torch.empty((1, 1, H, W), dtype=torch.float32, device=t.device)
    for y in range(0, H, core):
        for x in range(0, W, core):
            y0, x0 = max(y - margin, 0), max(x - margin, 0)
            y1, x1 = min(y + core + margin, H), min(x + core + margin, W)
            z = model(t[..., y0:y1, x0:x1].contiguous(memory_format=torch.channels_last)).float()
            out[..., y:min(y + core, H), x:min(x + core, W)] = z[..., y - y0:y - y0 + min(core, H - y), x - x0:x - x0 + min(core, W - x)]
    return out


MODE = {"whole": 0, "tiled": 0}


@torch.inference_mode()
def predict(model, im, dev):
    x = unit(grey(im))
    H, W = x.shape
    x = np.pad(x, ((0, (-H) % 16), (0, (-W) % 16)))
    t = torch.from_numpy(x)[None, None].to(dev).contiguous(memory_format=torch.channels_last)
    z = None
    if not MODE["tiled"]:
        try:
            z = model(t).float()
            MODE["whole"] += 1
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    if z is None:
        z = tiled(model, t)
        MODE["tiled"] += 1
    return torch.sigmoid(z)[0, 0, :H, :W].cpu().numpy().astype(np.float32)


def dti(p, h, l):
    n, lab = cv2.connectedComponents((p >= l).astype(np.uint8), connectivity=8)
    keep = np.bincount(lab[p >= h], minlength=n) > 0
    keep[0] = False
    return keep[lab]


def dti_grid(p, y, thin):
    L = len(DTI_GRID)
    D = np.full((L, L, 3), -1, np.int64)
    pr, yf, tf = p.ravel(), y.ravel().astype(np.float64), thin.ravel().astype(np.float64)
    for a, l in enumerate(DTI_GRID):
        n, lab = cv2.connectedComponents((p >= l).astype(np.uint8), connectivity=8)
        lab = lab.ravel()
        area = np.bincount(lab, minlength=n).astype(np.float64)
        tp = np.bincount(lab, weights=yf, minlength=n)
        th = np.bincount(lab, weights=tf, minlength=n)
        for b, h in enumerate(DTI_GRID):
            if h <= l:
                continue
            keep = np.bincount(lab[pr >= h], minlength=n) > 0
            keep[0] = False
            t_ = tp[keep].sum()
            D[a, b] = [round(t_), round(area[keep].sum() - t_), round(th[keep].sum())]
    return D


def frame(k, model, dev):
    im = read_rgb(k.image)
    field = fov_from_image(im)
    y = truth(k)
    p = predict(model, im, dev)
    if p.shape != y.shape:
        raise ValueError("Image and mask dimensions differ")
    p[~field] = 0
    thin, small, wide = gap.targets(im, y)
    return p, y, thin, counts(p, y, thin, small, wide)


def save_map(p, path):
    cv2.imwrite(str(path), np.clip(np.rint(p * 255), 0, 255).astype(np.uint8))


def validation(keys, model, dev, cache):
    cache.mkdir(parents=True, exist_ok=True)
    tic, done = time.monotonic(), 0
    for n, k in enumerate(keys, 1):
        f = cache / f"{k.video}_{k.frame}.npz"
        if f.exists():
            continue
        p, y, thin, C = frame(k, model, dev)
        D = dti_grid(p, y, thin)
        if k.video in OVERLAY:
            save_map(p, cache / f"frunet_prob_{k.video}_{k.frame}.png")
        tmp = cache / f"{k.video}_{k.frame}.part"
        with tmp.open("wb") as h:
            np.savez_compressed(h, counts=C, dti=D)
        tmp.replace(f)
        done += 1
        if done % 8 == 0 or n == len(keys):
            el = time.monotonic() - tic
            print(f"Validation keyframe {n}/{len(keys)} | about {el / done * (len(keys) - n) / 60:.1f} min left", flush=True)
    C = np.stack([np.load(cache / f"{k.video}_{k.frame}.npz")["counts"] for k in keys]).astype(np.int64)
    D = np.stack([np.load(cache / f"{k.video}_{k.frame}.npz")["dti"] for k in keys]).astype(np.int64)
    return C, D


def ix(t):
    return int(np.searchsorted(grid, t))


def score(tp, fp, n, b, h, l):
    tp, fp, n, b, h, l = (np.asarray(v, np.float64) for v in (tp, fp, n, b, h, l))
    tn, fn = b - fp, n - tp
    d = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    db = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    return dict(mAcc=50 * (tp / np.maximum(n, 1) + tn / np.maximum(b, 1)), thin=100 * h / np.maximum(l, 1),
                precision=100 * tp / np.maximum(tp + fp, 1), dice=100 * d, FPR=100 * fp / np.maximum(b, 1),
                mIoU=50 * (tp / np.maximum(tp + fp + fn, 1) + tn / np.maximum(tn + fp + fn, 1)), mF1=50 * (d + db),
                sensitivity=100 * tp / np.maximum(n, 1), FP=fp)


def select(C, D, demo, out):
    S = C.sum(0)
    n, b, l = int(S[2, 0]), int(S[3, 0]), int(S[5, 0])
    if not demo and (n, b, l) != (NRA_VAL["n"], NRA_VAL["b"], NRA_VAL["thin"]):
        print(f"WARNING: validation totals differ from the NRA run (vessel {n} vs {NRA_VAL['n']}, background {b} vs "
              f"{NRA_VAL['b']}, thin {l} vs {NRA_VAL['thin']}). Budgets are matched as false-positive rates.", flush=True)
    s = score(S[0], S[1], n, b, S[4], l)
    plain = {"paper threshold 0.5": ix(THRESH), "best validation Dice": int(np.argmax(s["dice"]))}
    for t in NRA_POINTS:
        target = NRA_VAL["points"][t]["FP"] / NRA_VAL["b"] * b
        ok = np.nonzero(S[1] <= target)[0]
        plain[f"NRA budget {t:.3f}"] = int(ok.min()) if len(ok) else None
    reach = np.nonzero(s["thin"] >= 50.0)[0]
    plain["own thin-50"] = int(reach.max()) if len(reach) else None
    Ds = D.sum(0).astype(np.float64)
    valid = D[0, :, :, 0] >= 0
    sd = score(Ds[..., 0], Ds[..., 1], n, b, Ds[..., 2], l)
    a, bb = DTI_GRID.index(THRESH_LOW), DTI_GRID.index(THRESH)
    dual = {"paper 0.5 / 0.3": (a, bb)}
    dice = np.where(valid, sd["dice"], -1)
    dual["best validation Dice"] = tuple(int(v) for v in np.unravel_index(int(np.argmax(dice)), dice.shape))
    for t in NRA_POINTS:
        target = 100 * NRA_VAL["points"][t]["FP"] / NRA_VAL["b"]
        ok = valid & (sd["FPR"] <= target)
        if not ok.any():
            dual[f"NRA budget {t:.3f}"] = None
            continue
        key = np.where(ok, sd["thin"] * 1e4 + sd["dice"], -np.inf)
        dual[f"NRA budget {t:.3f}"] = tuple(int(v) for v in np.unravel_index(int(np.argmax(key)), key.shape))
    sel = dict(plain={k: (None if i is None else float(grid[i])) for k, i in plain.items()},
               dual={k: (None if v is None else dict(low=DTI_GRID[v[0]], high=DTI_GRID[v[1]])) for k, v in dual.items()})
    vrows = []
    print(f"\nValidation ({len(C)} keyframes) | FR-UNet settings fixed here, before the test set is read")
    print(f"{'setting':34} | {'cutoff':13} | mAcc  | Thin  | Prec. | Dice  | FPR   | NRA FPR | NRA thin")
    for k, i in plain.items():
        if i is None:
            print(f"  plain  {k:27} | not reachable")
            continue
        nra = ""
        if k.startswith("NRA budget"):
            t = float(k.split()[-1])
            q = NRA_VAL["points"][t]
            nra = f" | {100 * q['FP'] / NRA_VAL['b']:7.2f} | {100 * q['hits'] / NRA_VAL['thin']:7.2f}"
        vrows.append(dict(kind="plain", setting=k, cutoff=f"{grid[i]:.3f}", **{m: round(float(s[m][i]), 4) for m in s}))
        print(f"  plain  {k:27} | {grid[i]:13.3f} | {s['mAcc'][i]:5.2f} | {s['thin'][i]:5.2f} | {s['precision'][i]:5.2f} | "
              f"{s['dice'][i]:5.2f} | {s['FPR'][i]:5.2f}{nra}")
    for k, v in dual.items():
        if v is None:
            print(f"  DTI    {k:27} | not reachable")
            continue
        q = {m: float(sd[m][v]) for m in sd}
        nra = ""
        if k.startswith("NRA budget"):
            t = float(k.split()[-1])
            r = NRA_VAL["points"][t]
            nra = f" | {100 * r['FP'] / NRA_VAL['b']:7.2f} | {100 * r['hits'] / NRA_VAL['thin']:7.2f}"
        vrows.append(dict(kind="DTI", setting=k, cutoff=f"{DTI_GRID[v[1]]:.2f}/{DTI_GRID[v[0]]:.2f}", **{m: round(q[m], 4) for m in q}))
        print(f"  DTI    {k:27} | {DTI_GRID[v[1]]:.2f} / {DTI_GRID[v[0]]:.2f}   | {q['mAcc']:5.2f} | {q['thin']:5.2f} | "
              f"{q['precision']:5.2f} | {q['dice']:5.2f} | {q['FPR']:5.2f}{nra}")
    write(out / "validation_rows.csv", vrows)
    return sel


def dual_list(sel):
    return [(k, v["high"], v["low"]) for k, v in sel["dual"].items() if v is not None]


def test(keys, model, dev, sel, cache, out):
    videos = sorted({k.video for k in keys})
    duals = dual_list(sel)
    tic, done = time.monotonic(), 0
    for n, v in enumerate(videos, 1):
        f = cache / f"{v}.npz"
        if f.exists():
            continue
        C, Dd, fr = [], [], []
        for k in sorted([k for k in keys if k.video == v], key=lambda k: k.frame):
            p, y, thin, c_ = frame(k, model, dev)
            C.append(c_)
            fr.append(k.frame)
            Dd.append([[int((m & y).sum()), int((m & ~y).sum()), int((m & thin).sum())]
                       for m in (dti(p, h, l) for _, h, l in duals)])
            if v in OVERLAY:
                save_map(p, cache / f"frunet_prob_{v}_{k.frame}.png")
        tmp = cache / f"{v}.part"
        with tmp.open("wb") as h:
            np.savez_compressed(h, counts=np.stack(C), dti=np.array(Dd, np.int64).reshape(len(C), len(duals), 3), frames=np.array(fr))
        tmp.replace(f)
        done += 1
        el = time.monotonic() - tic
        if done % 5 == 0 or n == len(videos):
            print(f"Test video {n}/{len(videos)} | about {el / done * (len(videos) - n) / 60:.1f} min left", flush=True)
    C, Dd, vid, fr = [], [], [], []
    for v in videos:
        z = np.load(cache / f"{v}.npz")
        C.append(z["counts"])
        Dd.append(z["dti"])
        vid += [v] * len(z["frames"])
        fr += [int(x) for x in z["frames"]]
    return np.concatenate(C).astype(np.int64), np.concatenate(Dd).astype(np.int64), np.array(vid), np.array(fr)


def read_nra(sources, vid, fr):
    for s in sources:
        if not s:
            continue
        s = Path(s)
        try:
            if s.is_dir():
                parts = {}
                for v in sorted(set(vid)):
                    f = s / f"{v}.npz"
                    if not f.exists():
                        raise FileNotFoundError(f)
                    z = np.load(f, allow_pickle=False)
                    rows = json.loads(str(z["rows"]))
                    for r, c_ in zip(rows, z["counts"]):
                        parts[(r["video"], int(r["frame"]))] = c_[2]
                A = np.stack([parts[(v, int(f_))] for v, f_ in zip(vid, fr)])
            else:
                if s.suffix.lower() == ".zip":
                    with zipfile.ZipFile(s) as zf:
                        name = next(n for n in zf.namelist() if Path(n).name == "counts_test.npz")
                        z = np.load(io.BytesIO(zf.read(name)), allow_pickle=False)
                else:
                    z = np.load(s, allow_pickle=False)
                key = {(str(v), int(f_)): i for i, (v, f_) in enumerate(zip(z["video"], z["frame"]))}
                A = np.stack([z["Blend"][key[(v, int(f_))]] for v, f_ in zip(vid, fr)])
            return A.astype(np.int64), str(s)
        except (KeyError, StopIteration, FileNotFoundError, ValueError, zipfile.BadZipFile, OSError) as e:
            print(f"NRA counts not usable from {s}: {type(e).__name__} {e}", flush=True)
    return None, None


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(C, Dd, vid, fr, sel, nra_sources, out):
    np.savez_compressed(out / "counts_test.npz", grid=grid, video=vid, frame=fr, **{"FR-UNet": C})
    duals = dual_list(sel)
    np.savez_compressed(out / "dti_test.npz", video=vid, frame=fr, dti=Dd, names=np.array([d[0] for d in duals]),
                        high=np.array([d[1] for d in duals]), low=np.array([d[2] for d in duals]))
    S = C.sum(0)
    n, b, l = S[2, 0], S[3, 0], S[5, 0]
    A, src = read_nra(nra_sources, vid, fr)
    same = A is not None and np.array_equal(A[:, 2:4, 0], C[:, 2:4, 0]) and np.array_equal(A[:, 5, 0], C[:, 5, 0])
    if A is not None and not same:
        print("WARNING: the NRA counts were made on different masks; the paired comparison is skipped.", flush=True)
    rows = []
    if A is not None and same:
        Sa = A.sum(0)
        for t in NRA_POINTS:
            i = ix(t)
            rows.append(dict(model="PulseVessel-Net-NRA", setting="validation cutoff", cutoff=f"{t:.3f}",
                             **score(Sa[0, i], Sa[1, i], n, b, Sa[4, i], l)))
    for k, t in sel["plain"].items():
        if t is None:
            continue
        i = ix(t)
        rows.append(dict(model="FR-UNet", setting=k, cutoff=f"{t:.3f}", **score(S[0, i], S[1, i], n, b, S[4, i], l)))
    Ds = Dd.sum(0)
    for j, (k, h, lo) in enumerate(duals):
        rows.append(dict(model="FR-UNet + DTI", setting=k, cutoff=f"{h:.2f}/{lo:.2f}", **score(Ds[j, 0], Ds[j, 1], n, b, Ds[j, 2], l)))
    rows = [{k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in r.items()} for r in rows]
    write(out / "test_rows.csv", rows)
    print(f"\nRVD TEST SET | {len(C)} keyframes, {len(set(vid))} videos | every FR-UNet cutoff and DTI pair fixed on validation")
    print(f"{'model':20} | {'setting':22} | {'cutoff':9} | mAcc  | Thin  | Prec. | Dice  | FPR  | mIoU  | mF1   | Sens. | FP")
    for r in rows:
        print(f"{r['model']:20} | {r['setting'][:22]:22} | {r['cutoff']:9} | {r['mAcc']:5.2f} | {r['thin']:5.2f} | {r['precision']:5.2f} | "
              f"{r['dice']:5.2f} | {r['FPR']:4.2f} | {r['mIoU']:5.2f} | {r['mF1']:5.2f} | {r['sensitivity']:5.2f} | {int(r['FP']):,}")
    if A is None:
        print("\nNRA test counts not found. FR-UNet counts are saved in counts_test.npz (same layout as the v1.1 run), "
              "so the paired comparison can be made from the result ZIP.")
        return rows, []
    if not same:
        return rows, []
    print(f"NRA counts from {src} | masks identical keyframe by keyframe")
    uv = np.array(sorted(set(vid)))
    per = lambda X: np.stack([X[vid == v].sum(0) for v in uv]).astype(np.float64)
    PA, PF, PD = per(A), per(C), per(Dd)
    idx = np.random.default_rng(2026).integers(0, len(uv), (BOOT, len(uv)))
    W = np.stack([np.bincount(k, minlength=len(uv)) for k in idx]).astype(np.float64)
    one = np.ones((1, len(uv)))
    base = lambda w: (w @ PF[:, 2, 0], w @ PF[:, 3, 0], w @ PF[:, 5, 0])
    nW, bW, lW = base(W)
    n1, b1, l1 = base(one)
    fpF, thF = W @ PF[:, 1, :], W @ PF[:, 4, :]
    keys = ("thin", "precision", "dice", "mAcc", "FPR", "mIoU", "mF1")
    pairs_out = []
    print(f"\nPaired video bootstrap ({BOOT:,} resamples of {len(uv)} videos) | NRA minus FR-UNet | positive = NRA higher")
    print("Budgets: each FR-UNet cutoff or DTI pair was fixed on validation to stay within NRA's validation false positives")
    for t in NRA_POINTS:
        i = ix(t)
        sa = lambda w: score(w @ PA[:, 0, i], w @ PA[:, 1, i], *base(w)[:2], w @ PA[:, 4, i], base(w)[2])
        A1, AW = sa(one), sa(W)
        comps = []
        tf = sel["plain"].get(f"NRA budget {t:.3f}")
        if tf is not None:
            j = ix(tf)
            P3 = PF[:, [0, 1, 4], j]
            comps.append(("FR-UNet", f"{tf:.3f}", P3, j))
        names = [d[0] for d in duals]
        if f"NRA budget {t:.3f}" in names:
            k_ = names.index(f"NRA budget {t:.3f}")
            comps.append(("FR-UNet + DTI", f"{duals[k_][1]:.2f}/{duals[k_][2]:.2f}", PD[:, k_, :], None))
        for name, cut, P3, j in comps:
            f_ = lambda w: score(w @ P3[:, 0], w @ P3[:, 1], *base(w)[:2], w @ P3[:, 2], base(w)[2])
            F1, FW = f_(one), f_(W)
            r = dict(budget=f"NRA {t:.3f}", second=name, second_setting=cut)
            for q in keys:
                d = AW[q] - FW[q]
                r[q] = float(A1[q][0] - F1[q][0])
                r[q + "_low"], r[q + "_high"] = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            r["FP_change"] = float(A1["FP"][0] - F1["FP"][0])
            per_a = PA[:, 4, i] / np.maximum(PA[:, 5, 0], 1)
            per_f = P3[:, 2] / np.maximum(PF[:, 5, 0], 1)
            r["videos_nra_higher_thin"] = int((per_a > per_f).sum())
            r["videos"] = len(uv)
            if j is not None:
                th = np.where(fpF <= AW["FP"][:, None], 100 * thF / lW[:, None], -np.inf).max(1)
                m = AW["thin"] - th
                m = m[np.isfinite(m)]
                r["thin_at_test_FP"] = float(np.median(m))
                r["thin_at_test_FP_low"], r["thin_at_test_FP_high"] = float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
            pairs_out.append(r)
            line = (f"NRA {t:.3f} vs {name} {cut}: thin {r['thin']:+.2f} [{r['thin_low']:+.2f}, {r['thin_high']:+.2f}] | "
                    f"precision {r['precision']:+.2f} [{r['precision_low']:+.2f}, {r['precision_high']:+.2f}] | "
                    f"Dice {r['dice']:+.2f} [{r['dice_low']:+.2f}, {r['dice_high']:+.2f}] | mAcc {r['mAcc']:+.2f} "
                    f"[{r['mAcc_low']:+.2f}, {r['mAcc_high']:+.2f}] | FPR {r['FPR']:+.2f} | mIoU {r['mIoU']:+.2f} | "
                    f"mF1 {r['mF1']:+.2f} | NRA higher thin in {r['videos_nra_higher_thin']}/{len(uv)} videos")
            print(line)
            if j is not None:
                print(f"   thin with FR-UNet's cutoff re-chosen in each resample to NRA's test false positives: "
                      f"{r['thin_at_test_FP']:+.2f} [{r['thin_at_test_FP_low']:+.2f}, {r['thin_at_test_FP_high']:+.2f}]")
    if pairs_out:
        write(out / "test_pairs_vs_nra.csv", pairs_out)
    return rows, pairs_out


def run(c):
    out = Path(c["out"])
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(c["run"])
    run_dir.mkdir(parents=True, exist_ok=True)
    demo = bool(c.get("demo"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not demo:
        raise RuntimeError("No GPU. Runtime > Change runtime type > L4 GPU, then run the cell again.")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    root = Path(c["root"])
    if c.get("archive"):
        print("Unpacking training, validation and test keyframes", flush=True)
        unpack(c["archive"], root, ["training", "validation", "testing"])
    tr = pairs(root, "training", demo=demo)
    val = pairs(root, "validation", demo=demo)
    te = pairs(root, "testing", demo=demo)
    separated(tr, val, te)
    print(f"Released split | training {len(tr)} keyframes ({len({k.video for k in tr})} videos) | validation {len(val)} | "
          f"test {len(te)} | no video, image or mask shared", flush=True)
    t_all = time.monotonic()
    final, log = train(c, tr, val, dev, run_dir)
    if log:
        write(out / "train_log.csv", log)
    sha = sha_file(final)
    print(f"FR-UNet weights sha256 {sha}", flush=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    model = load_model(final, dev)
    vcache = run_dir / f"val_{sha[:12]}"
    print(f"\nScoring the {len(val)} validation keyframes at full resolution", flush=True)
    Cv, Dv = validation(val, model, dev, vcache)
    np.savez_compressed(out / "counts_val.npz", grid=grid, video=np.array([k.video for k in val]),
                        frame=np.array([k.frame for k in val]), **{"FR-UNet": Cv})
    np.savez_compressed(out / "dti_val_grid.npz", grid=np.array(DTI_GRID), dti=Dv)
    sel = select(Cv, Dv, demo, out)
    sel["weights_sha256"] = sha
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    tag = hashlib.sha256(json.dumps(sel, sort_keys=True).encode()).hexdigest()[:12]
    tcache = run_dir / f"test_{sha[:12]}"
    tcache.mkdir(parents=True, exist_ok=True)
    used = tcache / "selection_used.json"
    if used.exists() and json.loads(used.read_text()) != sel:
        raise RuntimeError(f"The validation selection changed since {tcache} was started. Delete that folder to restart the test.")
    used.write_text(json.dumps(sel, indent=2))
    print(f"\nSelection written before the test set was read: {out / 'selection.json'} ({tag})", flush=True)
    print(f"Scoring the {len(te)} test keyframes once", flush=True)
    C, Dd, vid, fr = test(te, model, dev, sel, tcache, out)
    rows, prs = summarize(C, Dd, vid, fr, sel, c.get("nra_sources") or [], out)
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    for f in list(vcache.glob("frunet_prob_*.png")) + list(tcache.glob("frunet_prob_*.png")):
        (maps / f.name).write_bytes(f.read_bytes())
    json.dump(dict(recipe=recipe_of(c), weights=str(final), weights_sha256=sha, selection=sel, inference=dict(MODE),
                   dti="converged 8-connected hysteresis", nra_points=NRA_POINTS, nra_validation=NRA_VAL["points"],
                   bootstrap=BOOT, minutes_this_session=(time.monotonic() - t_all) / 60),
              open(out / "frunet_run.json", "w"), indent=2, default=str)
    print(f"\nInference: whole image {MODE['whole']} keyframes, tiled {MODE['tiled']} (tiled only after running out of GPU memory)")
    print("Done. FR-UNet settings were fixed on validation; the test set was scored once. Do not tune on these numbers.")


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()))
''',encoding='utf-8')

    def first_file(paths):
        return next((Path(p).expanduser().resolve() for p in paths if p and Path(p).expanduser().is_file()),None)
    root=home/'rvd-frunet-data'
    archive=None
    def extracted(d):
        if not d:return
        d=Path(d).expanduser().resolve()
        for s in [d/'Labels/Spatial',d/'Spatial',d]:
            if all((s/'metadata'/f).is_file() for f in ('training.json','validation.json','testing.json')) and (s/'masks/Binary').is_dir():return s
    zs=[RVD_PATH] if RVD_PATH and Path(RVD_PATH).suffix.lower()=='.zip' else [*(home/'rvd-archives').glob('*.zip'),home/'RVD Labels.zip',home/'Labels.zip',md/'RVD Labels.zip',md/'Labels.zip']
    archive=first_file(zs)
    if not archive:
        dirs=[RVD_PATH] if RVD_PATH else [home/'rvd-data',*sorted(home.glob('rvd-*')),md/'RVD',md]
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
            spec=importlib.util.spec_from_file_location('frunet_drive',project/'pvdrive.py')
            mod=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            archive=mod.fetch_archive(api,MediaIoBaseDownload,RVD_DRIVE_ID,home/'rvd-archives')
    print('RVD',archive or root,flush=True)
    if NRA_COUNTS:nra=[str(Path(NRA_COUNTS).expanduser())]
    else:
        t1=md/'PulseVessel_Test'
        zips=sorted(t1.glob('*/PulseVessel-test_v1.1.zip'),reverse=True)+[home/'PulseVessel-test_v1.1.zip',md/'PulseVessel-test_v1.1.zip']
        nra=[str(p) for p in zips if p.is_file()]
        if (t1/'cache_v1/test_blend_linear').is_dir():nra.append(str(t1/'cache_v1/test_blend_linear'))
        nra+=[str(p) for p in sorted(t1.glob('*/PulseVessel-test_v1.2.zip'),reverse=True)]
    print('NRA test counts:',nra[0] if nra else 'not found (FR-UNet counts are saved for a later comparison)',flush=True)
    print('Checkpoints and resume files:',run,flush=True)
    cfg=dict(out=str(out),run=str(run),root=str(root),archive=str(archive) if archive else None,epochs=EPOCHS,epoch_iters=EPOCH_ITERS,
        batch=BATCH,val_patches=8192,nra_sources=nra)
    (project/'settings.json').write_text(json.dumps(cfg))
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    req={'skimage':'scikit-image','scipy':'scipy','cv2':'opencv-python-headless','PIL':'Pillow'}
    missing=[name for module,name in req.items() if importlib.util.find_spec(module) is None]
    if missing:subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True,env=env)
    with subprocess.Popen([sys.executable,'-u','frunet.py','settings.json'],cwd=project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
        try:
            for line in proc.stdout:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('Check the error above. Saved epochs and scored keyframes are kept in '+str(run)+', so running the cell again continues from there.')
        except KeyboardInterrupt:
            proc.terminate()
            raise
    pack=project/'PulseVessel-frunet_v1.0.zip'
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
FRUNET_PROJECT,FRUNET_RESULTS,FRUNET_ZIP=launch_frunet()
