"""Ceiling test for the exp011 selection rule (inference only, frozen VisDrone eval set).

Same checkpoints, five ways of choosing where the stride-4 level may decide:
  band         the trained rule (top-q undecided stride-8 cells)            -> the anchor's number, sanity
  oracle_small cells holding the centre of a GT with area < 32^2 (cheating)  -> ceiling of ANY selection rule
  oracle_all   cells holding any GT centre (cheating)
  open         every stride-4 anchor live                                   -> gate removed
  closed       every stride-4 anchor masked                                 -> level removed (ins_022 level-off)
The oracle fills the same budget K = q*hw; cells beyond K are dropped by stride-8 objectness, missing slots stay empty.
"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from ultralytics import YOLO
from adapters.yolo26n_visdrone_scratch.modules import bandgate as BG

SEEDS = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["42", "123", "7", "1000", "2000"])]
MODES = ("band", "oracle_small", "oracle_all", "open", "closed")
OUT = "trajectory/scratch/exp011/state/oracle_band.json"
HOLD = {"batch": None, "mode": "band"}
_orig_select = BG.BandGatedDetect._select


def _select(self, scores_l1, hw, boxes_l1=None):
    mode = HOLD["mode"]
    if mode == "band":
        return _orig_select(self, scores_l1, hw, boxes_l1)
    B = scores_l1.shape[0]; K = max(1, int(self.q * hw)); dev = scores_l1.device
    if mode == "open":
        sel = torch.arange(hw, device=dev).unsqueeze(0).expand(B, -1); return sel, torch.ones_like(sel, dtype=torch.bool)
    if mode == "closed":
        sel = torch.zeros(B, 1, dtype=torch.long, device=dev); return sel, torch.zeros_like(sel, dtype=torch.bool)
    b = HOLD["batch"]
    if b is None or (b["img"].shape[2] // 8) * (b["img"].shape[3] // 8) != hw or b["img"].shape[0] != B:
        return _orig_select(self, scores_l1, hw, boxes_l1)   # the validator's warm-up forward (dummy 640x640 image) has no batch
    H, W = b["img"].shape[2:]; w8 = W // 8
    bb = b["bboxes"]; bi = b["batch_idx"].long(); cx, cy = bb[:, 0] * W, bb[:, 1] * H; area = (bb[:, 2] * W) * (bb[:, 3] * H)
    keep = area < 32 ** 2 if mode == "oracle_small" else torch.ones_like(area, dtype=torch.bool)
    cell = ((cy // 8).long().clamp(0, H // 8 - 1) * w8 + (cx // 8).long().clamp(0, w8 - 1))
    hit = torch.zeros(B, hw, dtype=torch.bool, device=dev); hit[bi[keep], cell[keep]] = True
    o = scores_l1.max(1).values.sigmoid().masked_fill(~hit, -1.0)       # rank oracle cells by objectness to fill K; non-oracle cells never selected
    val, sel = o.topk(K, dim=1); return sel, val > -1.0


BG.BandGatedDetect._select = _select


def _hook(validator):
    orig = validator.preprocess
    def pre(batch): batch = orig(batch); HOLD["batch"] = batch; return batch
    validator.preprocess = pre


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for seed in SEEDS:
    w = f"runs_visdrone/exp011_mech_S2_seed{seed}/weights/last.pt"; res.setdefault(str(seed), {})
    for mode in MODES:
        if mode in res[str(seed)]: continue
        HOLD["mode"], HOLD["batch"] = mode, None; m = YOLO(w); info = BG.surgery_present(m.model); assert info["class"] == "BandGatedDetect" and info["selection"] == "band", info
        m.add_callback("on_val_start", _hook); t0 = time.time()
        f = m.val(data="visdrone.yaml", imgsz=640, batch=16, workers=4, device=0, plots=False, verbose=False)
        res[str(seed)][mode] = {"map50": float(f.box.map50), "map50_95": float(f.box.map), "per_class_ap50": [float(x) for x in f.box.ap50], "sec": round(time.time() - t0)}
        json.dump(res, open(OUT, "w"), indent=2); print(f"[oracle] seed {seed} {mode:13s} mAP50 {f.box.map50:.4f}  ({time.time()-t0:.0f}s)", flush=True)
print("ORACLE_ALL_DONE")
