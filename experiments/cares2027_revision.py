"""CARES 2027 DWI revision: subject-independent, paired model comparison.

Run against the public DWI_Denoising repository and dwi_prepared_v1.
This is a NEW experiment, not a recovery of the historical checkpoints.
All variants use the repository's StrongLoss, noise generator, encoder/decoder
components, 45-epoch curriculum, and a common deterministic data schedule.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import piq

NOISE = (1, 3, 5, 7, 9, 11, 13, 15)
VARIANTS = ("image_only", "wavelet_only", "combined")
METRICS = ("PSNR", "SSIM", "MAE", "HFEN", "GMSD", "GMC")
EXPECTED = {"train": 10610, "val": 2950, "test": 3500}
SUBJECTS = {"train": {"sub-THP0002", "sub-THP0003", "sub-THP0004"},
            "val": {"sub-THP0005"}, "test": {"sub-THP0001"}}

def load_repo(repo):
    repo = Path(repo).resolve()
    assert (repo / "ours/model.py").is_file(), f"Missing repository: {repo}"
    sys.path.insert(0, str(repo))
    importlib.invalidate_caches()
    # Explicit package registration avoids Kaggle's reported import issue.
    if "ours" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "ours", repo / "ours/__init__.py",
            submodule_search_locations=[str(repo / "ours")])
        package = importlib.util.module_from_spec(spec)
        sys.modules["ours"] = package
        spec.loader.exec_module(package)
    from ours.model import HybridMultiModal
    from ours.loss import StrongLoss
    from ours.utils import add_rician_noise
    return HybridMultiModal, StrongLoss, add_rician_noise

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def stable_seed(*args):
    return int.from_bytes(hashlib.sha256(
        "|".join(map(str, args)).encode()).digest()[:8], "little") % (2**63 - 1)

def noise_schedule(epoch):
    return NOISE[:min(len(NOISE), epoch // 5 + 1)]

class PairedDWI(Dataset):
    def __init__(self, files, noise_fn, seed, split, epoch=0, noise_level=None):
        self.files = files
        self.noise_fn = noise_fn
        self.seed = seed
        self.split = split
        self.epoch = epoch
        self.noise_level = noise_level

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        clean = torch.from_numpy(np.array(
            Image.open(path).convert("L"), dtype=np.float32) / 255.0)[None]
        assert tuple(clean.shape) == (1,160,160), f"Unexpected PNG shape: {path}"
        sample_seed = stable_seed(self.seed, self.split, self.epoch, path.name,
                                  self.noise_level)
        rng = random.Random(sample_seed)
        if self.split == "train":
            top, left = rng.randint(0,64), rng.randint(0,64)
            clean = clean[:, top:top+96, left:left+96]
            level = rng.choice(noise_schedule(self.epoch))
        elif self.split == "val":
            # Every image receives a fixed, near-balanced noise condition.
            level = NOISE[i % len(NOISE)]
        else:
            level = int(self.noise_level)
        sigma = torch.tensor(level / 100.0, dtype=torch.float32)
        # Reuse the original noise generator while isolating its CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(sample_seed)
            noisy = self.noise_fn(clean, sigma)
        return noisy, clean, sigma, path.name, level

def make_loader(files, noise_fn, args, split, epoch=0, noise_level=None):
    g = torch.Generator().manual_seed(stable_seed(args.seed, split, epoch, "order"))
    return DataLoader(PairedDWI(files, noise_fn, args.seed, split, epoch, noise_level),
                      batch_size=args.batch_size if split == "train" else args.eval_batch,
                      shuffle=split == "train", generator=g,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available())

class BranchVariant(nn.Module):
    def __init__(self, full, variant):
        super().__init__()
        self.variant = variant
        if variant == "combined":
            self.full = full
        else:
            # Same initialized shared modules as the full model; inactive
            # branches are genuinely removed, not merely zero-masked.
            self.decoder = full.decoder
            self.recon = full.recon
            if variant == "image_only":
                self.embed = full.embed
                self.noise_embed = full.noise_embed
                self.spatial_encoder = full.spatial_encoder
            elif variant == "wavelet_only":
                self.wavelet_branch = full.wavelet_branch
            else:
                raise ValueError(variant)

    def forward(self, x, sigma):
        if self.variant == "combined":
            return self.full(x, sigma)
        if self.variant == "image_only":
            f = self.embed(x) + self.noise_embed(sigma.view(-1,1))[:, :, None, None]
            f = self.spatial_encoder(f)
        else:
            f = self.wavelet_branch(x)
            f = F.interpolate(f, size=x.shape[-2:], mode="bilinear",
                              align_corners=False)
        return x - self.recon(self.decoder(f))

def model_for(model_cls, variant, seed, device):
    seed_all(seed)
    return BranchVariant(model_cls(), variant).to(device)

def verify_dataset(root):
    root = Path(root)
    manifest = pd.read_csv(root / "manifest.csv")
    assert not manifest["image"].duplicated().any(), "Duplicate manifest paths"
    assert manifest["source"].nunique() == 282, "Expected 282 source acquisitions"
    files = {}
    for split in EXPECTED:
        m = manifest[manifest["split"] == split]
        actual = sorted((root / split).glob("*.png"))
        expected_paths = {str(p.relative_to(root)) for p in actual}
        assert expected_paths == set(m["image"]), f"{split}: file/manifest mismatch"
        assert len(actual) == EXPECTED[split], f"{split}: count mismatch"
        assert set(m["subject"]) == SUBJECTS[split], f"{split}: subject mismatch"
        files[split] = actual
    print("Verified dataset:", {s:len(v) for s,v in files.items()}, flush=True)
    return files, hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()

def atomic_save(obj, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)

def write_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)

def protocol(args, manifest_hash):
    return {"epochs":args.epochs, "seed":args.seed, "batch_size":args.batch_size,
            "eval_batch":args.eval_batch, "lr":args.lr, "weight_decay":1e-4,
            "manifest_sha256":manifest_hash, "schedule":list(NOISE),
            "loss":"repository StrongLoss", "validation":"fixed noise condition per slice",
            "train_patch":96, "input_size":160, "precision":"float32"}

@torch.no_grad()
def validate(model, files, noise_fn, args, device):
    model.eval()
    total, n = 0., 0
    for noisy, clean, sigma, _, _ in make_loader(files, noise_fn, args, "val"):
        noisy, clean, sigma = noisy.to(device), clean.to(device), sigma.to(device)
        pred = model(noisy, sigma).clamp(0,1)
        scores = piq.psnr(pred, clean, data_range=1., reduction="none")
        total += scores.sum().item()
        n += len(clean)
    return total/n

def train_one(variant, model_cls, loss_cls, noise_fn, files, args, device, config):
    out = Path(args.out) / variant
    out.mkdir(parents=True, exist_ok=True)
    model = model_for(model_cls, variant, args.seed, device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = loss_cls().to(device)
    last = out / "last.pth"
    start, best, history = 0, -float("inf"), []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["protocol"] != config or ck["variant"] != variant:
            raise RuntimeError("Saved protocol differs. Use the original arguments or a new --out.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best, history = ck["epoch"], ck["best"], ck["history"]
        # Recover best if an interruption happened between last and best writes.
        if ck["is_best"]:
            best_file = out / "best.pth"
            if not best_file.exists() or torch.load(best_file,map_location="cpu",weights_only=False)["epoch"] != ck["epoch"]:
                atomic_save(ck, best_file)
        print(f"Resuming {variant} after epoch {start}", flush=True)
    print(f"\n{variant}: {params:,} trainable parameters", flush=True)
    for epoch in range(start, args.epochs):
        seed_all(stable_seed(args.seed, "epoch", epoch) % 2**32)
        model.train()
        t = time.perf_counter()
        running, n = 0., 0
        loader = make_loader(files["train"], noise_fn, args, "train", epoch)
        bar = tqdm(loader, desc=f"{variant} {epoch+1}/{args.epochs}", mininterval=3)
        for noisy, clean, sigma, _, _ in bar:
            noisy, clean, sigma = noisy.to(device), clean.to(device), sigma.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(noisy, sigma)
            loss = loss_fn(pred, clean)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {variant}, epoch {epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(clean)
            n += len(clean)
        sched.step()
        v = validate(model, files["val"], noise_fn, args, device)
        is_best = v > best
        if is_best:
            best = v
        row = {"epoch":epoch+1, "train_loss":running/n, "val_psnr":v,
               "lr_next":sched.get_last_lr()[0], "seconds":time.perf_counter()-t}
        history.append(row)
        state = {"epoch":epoch+1, "variant":variant, "protocol":config, "model":model.state_dict(),
                 "optimizer":opt.state_dict(), "scheduler":sched.state_dict(),
                 "best":best, "is_best":is_best, "history":history, "parameters":params}
        atomic_save(state, last)
        if is_best:
            atomic_save(state, out / "best.pth")
        write_csv(pd.DataFrame(history), out / "training.csv")
        print(f"{variant} epoch {epoch+1}: loss={row['train_loss']:.5f} "
              f"val PSNR={v:.3f} dB; best={best:.3f}; {row['seconds']/60:.2f} min", flush=True)
    print(f"Finished {variant}; best validation PSNR {best:.3f} dB", flush=True)
    del model, opt, sched, loss_fn
    if device.type == "cuda":
        torch.cuda.empty_cache()

def filter2d(x, kernel):
    k = kernel.shape[-1] // 2
    return F.conv2d(F.pad(x, (k,k,k,k), mode="reflect"), kernel)

def gradmag(x):
    kx = x.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])[None,None]/8
    gx, gy = filter2d(x,kx), filter2d(x,kx.transpose(-1,-2))
    return (gx.square()+gy.square()).sqrt().flatten(1)

def metrics(pred, ref):
    # Normalized HFEN: relative L2 error after 15x15, sigma=1.5 LoG filtering.
    r = torch.arange(-7,8,device=pred.device,dtype=pred.dtype)
    yy, xx = torch.meshgrid(r,r,indexing="ij")
    rad = xx.square()+yy.square()
    s = 1.5
    log = (rad-2*s*s)*torch.exp(-rad/(2*s*s))/(s**4)
    log = (log-log.mean())[None,None]
    a,b = filter2d(pred,log).flatten(1),filter2d(ref,log).flatten(1)
    denom = torch.linalg.vector_norm(b,dim=1)
    hfen = torch.linalg.vector_norm(a-b,dim=1)/denom.clamp_min(1e-8)
    hfen = torch.where(denom > 1e-8,hfen,torch.nan)
    # GMC: Pearson correlation of Sobel-gradient magnitude maps.
    a,b = gradmag(pred),gradmag(ref)
    a,b = a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True)
    den = torch.linalg.vector_norm(a,dim=1)*torch.linalg.vector_norm(b,dim=1)
    gmc = (a*b).sum(1)/den.clamp_min(1e-8)
    gmc = torch.where(den > 1e-8,gmc,torch.nan)
    return {"PSNR":piq.psnr(pred,ref,data_range=1.,reduction="none"),
            "SSIM":piq.ssim(pred,ref,data_range=1.,reduction="none"),
            "MAE":(pred-ref).abs().flatten(1).mean(1), "HFEN":hfen,
            "GMSD":piq.gmsd(pred,ref,data_range=1.,reduction="none"), "GMC":gmc}

@torch.no_grad()
def eval_one(variant, model_cls, noise_fn, files, args, device, config):
    out = Path(args.out)/variant
    # Require completed training, not an early partial checkpoint.
    last = torch.load(out/"last.pth",map_location="cpu",weights_only=False)
    if last["epoch"] != args.epochs or last["protocol"] != config:
        raise RuntimeError(f"{variant} training is not complete for this protocol")
    ck = torch.load(out/"best.pth",map_location=device,weights_only=False)
    if ck["protocol"] != config:
        raise RuntimeError(f"Wrong checkpoint protocol: {variant}")
    best_id = hashlib.sha256((out/"best.pth").read_bytes()).hexdigest()
    model = model_for(model_cls,variant,args.seed,device)
    model.load_state_dict(ck["model"])
    model.eval()
    ev = out/"evaluation"
    ev.mkdir(exist_ok=True)
    test_names = {p.name for p in files["test"]}
    for level in NOISE:
        path = ev/f"noise_{level:02d}.csv"
        if path.exists():
            old = pd.read_csv(path)
            if (len(old)==len(test_names) and set(old.image)==test_names and
                set(old.checkpoint_sha256)=={best_id} and set(old.noise)=={level}):
                print(f"Already evaluated {variant} @ {level}%")
                continue
        rows=[]
        for noisy,clean,sigma,names,levels in tqdm(
            make_loader(files["test"],noise_fn,args,"test",noise_level=level),
            desc=f"{variant} @ {level}%"):
            noisy,clean,sigma=noisy.to(device),clean.to(device),sigma.to(device)
            pred=model(noisy,sigma).clamp(0,1)
            batch={k:v.detach().cpu().numpy().reshape(-1) for k,v in metrics(pred,clean).items()}
            for i,name in enumerate(names):
                rows.append({"variant":variant,"noise":level,"image":name,
                             "checkpoint_sha256":best_id,
                             **{k:float(v[i]) for k,v in batch.items()}})
        frame=pd.DataFrame(rows)
        assert len(frame)==len(test_names) and not frame.image.duplicated().any()
        write_csv(frame,path)
        print(variant,level,frame[list(METRICS)].mean().round(5).to_dict(),flush=True)
    del model
    if device.type=="cuda": torch.cuda.empty_cache()

def summarize(args):
    out=Path(args.out)
    frames=[]
    for variant in VARIANTS:
        for level in NOISE:
            p=out/variant/"evaluation"/f"noise_{level:02d}.csv"
            if not p.exists():
                print(f"Summary awaits {variant} at {level}%")
                return
            f=pd.read_csv(p)
            assert len(f)==EXPECTED["test"] and not f.image.duplicated().any()
            frames.append(f)
    all_rows=pd.concat(frames,ignore_index=True)
    # All model/noise groups must have identical image IDs.
    groups=list(all_rows.groupby(["variant","noise"]))
    expected_ids=set(groups[0][1].image)
    assert all(set(g.image)==expected_ids for _,g in groups)
    write_csv(all_rows,out/"per_image_metrics.csv")
    grouped=all_rows.groupby(["variant","noise"])[list(METRICS)]
    per_level=grouped.mean().reset_index()
    counts=grouped.count().reset_index()
    overall=per_level.groupby("variant")[list(METRICS)].mean().reset_index()
    write_csv(per_level,out/"per_noise_metrics.csv")
    write_csv(overall,out/"overall_metrics.csv")
    write_csv(counts,out/"valid_metric_counts.csv")
    print("\nFINAL COMPARISON (equal weight per noise level):\n",overall.round(5).to_string(index=False))
    print("NaN metrics denote undefined denominators; counts saved separately.")

def smoke(model_cls,loss_cls,noise_fn,files,args,device):
    for variant in VARIANTS:
        model=model_for(model_cls,variant,args.seed,device)
        loader=make_loader(files["train"][:max(4,args.batch_size)],noise_fn,args,"train")
        noisy,clean,sigma,_,_=next(iter(loader))
        noisy,clean,sigma=noisy.to(device),clean.to(device),sigma.to(device)
        pred=model(noisy,sigma)
        loss=loss_cls().to(device)(pred,clean)
        assert pred.shape==clean.shape and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad)
        with torch.no_grad():
            result=metrics(pred.clamp(0,1),clean)
            assert all(x.numel()==len(clean) for x in result.values())
        print(f"SMOKE PASS {variant}: {sum(p.numel() for p in model.parameters()):,} params; loss={loss.item():.5f}")
        del model,pred,loss
        if device.type=="cuda": torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["smoke","train","eval","summary"],required=True)
    p.add_argument("--variant",choices=(*VARIANTS,"all"),default="all")
    p.add_argument("--repo",default="/kaggle/working/DWI_Denoising")
    p.add_argument("--data",default="/kaggle/working/dwi_prepared_v1")
    p.add_argument("--out",default="/kaggle/working/dwi_revision_runs")
    p.add_argument("--epochs",type=int,default=45)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--eval-batch",type=int,default=4)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if args.mode=="summary":
        summarize(args);return
    assert torch.cuda.is_available(),"No CUDA GPU visible to this process."
    device=torch.device("cuda")
    # Keep true FP32 arithmetic on Ampere, matching the earlier T4 protocol.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_cls,loss_cls,noise_fn=load_repo(args.repo)
    files,manifest_hash=verify_dataset(args.data)
    config=protocol(args,manifest_hash)
    Path(args.out).mkdir(parents=True,exist_ok=True)
    config_path=Path(args.out)/"protocol.json"
    if config_path.exists():
        assert json.loads(config_path.read_text())==config,"Protocol mismatch: choose new output directory."
    elif args.mode!="smoke":
        config_path.write_text(json.dumps(config,indent=2))
    print("GPU:",torch.cuda.get_device_name(0),flush=True)
    if args.mode=="smoke":
        smoke(model_cls,loss_cls,noise_fn,files,args,device);return
    variants=VARIANTS if args.variant=="all" else (args.variant,)
    if args.mode=="train":
        for v in variants: train_one(v,model_cls,loss_cls,noise_fn,files,args,device,config)
    else:
        for v in variants: eval_one(v,model_cls,noise_fn,files,args,device,config)
        if args.variant == "all":
            summarize(args)
if __name__=="__main__":
    main()
