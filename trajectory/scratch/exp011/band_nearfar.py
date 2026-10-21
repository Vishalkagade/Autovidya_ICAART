"""Which empty band cells cost the mAP (ins_024)? near = within one stride-8 cell of a GT cell (3x3 dilation), far = the rest.
  band_drop_far   band ∩ dilate(GT)            keeps GT cells + their neighbours
  band_drop_near  band ∩ (GT ∪ ¬dilate(GT))    keeps GT cells + far background
Reference numbers (band, band_and_gt) are in state/band_checks.json. Inference only, frozen eval set."""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from ultralytics import YOLO
from adapters.yolo26n_visdrone_scratch.modules import bandgate as BG

OUT = "trajectory/scratch/exp011/state/band_nearfar.json"; MODES = ("band_drop_far", "band_drop_near")
HOLD = {"batch": None, "mode": None, "stats": None}; _orig = BG.BandGatedDetect._select


def _select(self, scores, hw, boxes=None):
    sel, valid = _orig(self, scores, hw, boxes); b = HOLD["batch"]; B = scores.shape[0]; dev = scores.device
    if b is None or (b["img"].shape[2] // 8) * (b["img"].shape[3] // 8) != hw or b["img"].shape[0] != B: return sel, valid
    H, W = b["img"].shape[2:]; h8, w8 = H // 8, W // 8; bb = b["bboxes"]; bi = b["batch_idx"].long()
    cell = ((bb[:, 1] * H) // 8).long().clamp(0, h8 - 1) * w8 + ((bb[:, 0] * W) // 8).long().clamp(0, w8 - 1)
    gt = torch.zeros(B, hw, dtype=torch.bool, device=dev); gt[bi, cell] = True
    near = F.max_pool2d(gt.view(B, 1, h8, w8).float(), 3, 1, 1).view(B, hw) > 0
    m = torch.zeros(B, hw, dtype=torch.bool, device=dev).scatter(1, sel, valid); st = HOLD["stats"]
    for k, v in (("images", B), ("band", m.sum()), ("band_gt", (m & gt).sum()), ("band_near_empty", (m & near & ~gt).sum()), ("band_far_empty", (m & ~near).sum())): st[k] = st.get(k, 0) + int(v)
    m = m & near if HOLD["mode"] == "band_drop_far" else m & (gt | ~near)
    k = max(1, int(m.sum(1).max())); val, s2 = m.float().topk(k, dim=1); return s2, val > 0


BG.BandGatedDetect._select = _select


def _hook(validator):
    orig = validator.preprocess
    def pre(batch): batch = orig(batch); HOLD["batch"] = batch; return batch
    validator.preprocess = pre


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for seed in (42, 123, 7, 1000, 2000):
    res.setdefault(str(seed), {})
    for mode in MODES:
        if mode in res[str(seed)]: continue
        HOLD["mode"], HOLD["batch"], HOLD["stats"] = mode, None, {}; m = YOLO(f"runs_visdrone/exp011_mech_S2_seed{seed}/weights/last.pt")
        m.add_callback("on_val_start", _hook); t0 = time.time()
        f = m.val(data="visdrone.yaml", imgsz=640, batch=16, workers=4, device=0, plots=False, verbose=False)
        res[str(seed)][mode] = {"map50": float(f.box.map50), "stats": HOLD["stats"]}
        json.dump(res, open(OUT, "w"), indent=2); print(f"[nearfar] seed {seed} {mode:15s} mAP50 {f.box.map50:.4f} ({time.time()-t0:.0f}s)", flush=True)
print("NEARFAR_ALL_DONE")
