"""Why does the exp011 band realise only half of the oracle ceiling on VisDrone (ins_023)? Inference only, frozen eval set.

Lists compared on the same checkpoints (GT cell = stride-8 cell holding a GT centre):
  band              trained rule, q=0.25, B_hi=0.5                       (reference; also collects the counting stats)
  band_q10/_q50     same rule, budget 0.10 / 0.50                        (is the budget the limit?)
  band_nocut        same rule without the decided cut (B_hi off)         (does the 0.5 cut cost?)
  band_and_gt       band minus its empty cells                           (precision fixed, misses kept)
  band_or_gt        band plus the GT cells it missed                     (misses fixed, empty cells kept)
  oracle            GT cells, top-K by objectness, K = 0.25*hw           (ins_023 ceiling)
  oracle_cut        GT cells that are undecided (o < B_hi) only          (the cut applied to the oracle)
  oracle_q10        GT cells, K = 0.10*hw                                (budget on the oracle)
"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from ultralytics import YOLO
from adapters.yolo26n_visdrone_scratch.modules import bandgate as BG

SEEDS = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["42", "123", "7", "1000", "2000"])]
MODES = ("band", "band_q10", "band_q50", "band_nocut", "band_and_gt", "band_or_gt", "oracle", "oracle_cut", "oracle_q10")
OUT = "trajectory/scratch/exp011/state/band_checks.json"
HOLD = {"batch": None, "mode": "band", "stats": None}
_orig = BG.BandGatedDetect._select


def _to_sel(mask):
    k = max(1, int(mask.sum(1).max())); val, sel = mask.float().topk(k, dim=1); return sel, val > 0


def _band_mask(self, scores, hw, boxes, q=None, b_hi=None):
    q0, b0 = self.q, self.b_hi; self.q, self.b_hi = q or q0, b_hi or b0
    try: sel, valid = _orig(self, scores, hw, boxes)
    finally: self.q, self.b_hi = q0, b0
    return torch.zeros(scores.shape[0], hw, dtype=torch.bool, device=scores.device).scatter(1, sel, valid)


def _select(self, scores, hw, boxes=None):
    mode = HOLD["mode"]; b = HOLD["batch"]; B = scores.shape[0]; dev = scores.device
    if b is None or (b["img"].shape[2] // 8) * (b["img"].shape[3] // 8) != hw or b["img"].shape[0] != B:
        return _orig(self, scores, hw, boxes)   # the validator's warm-up forward has no batch
    H, W = b["img"].shape[2:]; w8 = W // 8; bb = b["bboxes"]; bi = b["batch_idx"].long()
    cell = ((bb[:, 1] * H) // 8).long().clamp(0, H // 8 - 1) * w8 + ((bb[:, 0] * W) // 8).long().clamp(0, w8 - 1)
    small = (bb[:, 2] * W) * (bb[:, 3] * H) < 32 ** 2
    gt = torch.zeros(B, hw, dtype=torch.bool, device=dev); gt[bi, cell] = True
    gts = torch.zeros(B, hw, dtype=torch.bool, device=dev); gts[bi[small], cell[small]] = True
    o = scores.max(1).values.sigmoid(); K = max(1, int(self.q * hw))
    if mode == "band":
        m = _band_mask(self, scores, hw, boxes); st = HOLD["stats"]
        for k, v in (("images", B), ("cells", B * hw), ("budget", B * K), ("band", m.sum()), ("band_gt", (m & gt).sum()), ("band_gt_small", (m & gts).sum()),
                     ("gt", gt.sum()), ("gt_small", gts.sum()), ("gt_small_decided", (gts & (o >= self.b_hi)).sum()), ("gt_decided", (gt & (o >= self.b_hi)).sum()),
                     ("decided", (o >= self.b_hi).sum()), ("img_gt_over_budget", (gt.sum(1) > K).sum()), ("img_gt_over_q10", (gt.sum(1) > int(0.10 * hw)).sum())):
            st[k] = st.get(k, 0) + int(v)
        return _to_sel(m)
    if mode == "band_q10": return _to_sel(_band_mask(self, scores, hw, boxes, q=0.10))
    if mode == "band_q50": return _to_sel(_band_mask(self, scores, hw, boxes, q=0.50))
    if mode == "band_nocut": return _to_sel(_band_mask(self, scores, hw, boxes, b_hi=1.01))
    if mode == "band_and_gt": return _to_sel(_band_mask(self, scores, hw, boxes) & gt)
    if mode == "band_or_gt": return _to_sel(_band_mask(self, scores, hw, boxes) | gt)
    hit = gt & (o < self.b_hi) if mode == "oracle_cut" else gt
    k = max(1, int(0.10 * hw)) if mode == "oracle_q10" else K
    val, sel = o.masked_fill(~hit, -1.0).topk(k, dim=1); return sel, val > -1.0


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
        HOLD["mode"], HOLD["batch"], HOLD["stats"] = mode, None, {}; m = YOLO(w); assert BG.surgery_present(m.model)["class"] == "BandGatedDetect"
        m.add_callback("on_val_start", _hook); t0 = time.time()
        f = m.val(data="visdrone.yaml", imgsz=640, batch=16, workers=4, device=0, plots=False, verbose=False)
        res[str(seed)][mode] = {"map50": float(f.box.map50), "precision": float(f.box.mp), "recall": float(f.box.mr), "stats": HOLD["stats"] or None}
        json.dump(res, open(OUT, "w"), indent=2); print(f"[checks] seed {seed} {mode:12s} mAP50 {f.box.map50:.4f} P {f.box.mp:.3f} R {f.box.mr:.3f} ({time.time()-t0:.0f}s)", flush=True)
print("CHECKS_ALL_DONE")
