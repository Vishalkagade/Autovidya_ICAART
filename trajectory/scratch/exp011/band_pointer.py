"""Is the one-to-many stride-8 score a better pointer for the band than the one-to-one score it reads today (ins_024)?
The one-to-one loss trains the stride-8 anchor as a negative wherever a stride-4 anchor owns the object; the one-to-many
branch assigns several anchors per object and is not silenced that way. Inference only, exp011 checkpoints, frozen eval set.
The stride-8 one-to-many class head is copied before validation fuses it away and applied to the same stride-8 feature.
Lists (decided cut unchanged: one-to-one objectness >= B_hi never selected):
  o2m_qXX   top-q of undecided cells ranked by the one-to-many score, q = 0.25 / 0.10 / 0.05 / 0.02
  o2o_q05   the trained rule at q = 0.05 (reference for the small budgets; q = 0.10 / 0.25 are in band_checks.json)
  o2m_absT  undecided cells with one-to-many score >= T (cap 0.25*hw), T = 0.02 / 0.05 / 0.10 / 0.20
The first pass also counts how well each score ranks the GT cells (cells holding a GT centre)."""
import copy, json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from ultralytics import YOLO
from adapters.yolo26n_visdrone_scratch.modules import bandgate as BG

OUT = "trajectory/scratch/exp011/state/band_pointer.json"
MODES = ("o2m_q25", "o2m_q10", "o2m_q05", "o2m_q02", "o2o_q05", "o2m_abs02", "o2m_abs05", "o2m_abs10", "o2m_abs20")
QS = (0.01, 0.02, 0.05, 0.10, 0.25); TS = (0.001, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)
HOLD = {"batch": None, "mode": None, "stats": None, "x1": None, "cls": None}
_orig_select, _orig_forward = BG.BandGatedDetect._select, BG.BandGatedDetect.forward


def _forward(self, x):
    HOLD["x1"] = x[1]; return _orig_forward(self, x)


def _select(self, scores, hw, boxes=None):
    b = HOLD["batch"]; B = scores.shape[0]; dev = scores.device
    if b is None or (b["img"].shape[2] // 8) * (b["img"].shape[3] // 8) != hw or b["img"].shape[0] != B: return _orig_select(self, scores, hw, boxes)
    H, W = b["img"].shape[2:]; w8 = W // 8; bb = b["bboxes"]; bi = b["batch_idx"].long()
    cell = ((bb[:, 1] * H) // 8).long().clamp(0, H // 8 - 1) * w8 + ((bb[:, 0] * W) // 8).long().clamp(0, w8 - 1)
    gt = torch.zeros(B, hw, dtype=torch.bool, device=dev); gt[bi, cell] = True
    o1 = scores.max(1).values.sigmoid(); om = HOLD["cls"](HOLD["x1"].float()).view(B, self.nc, -1).max(1).values.sigmoid(); assert om.shape == o1.shape, (om.shape, o1.shape)
    mode = HOLD["mode"]; st = HOLD["stats"]
    if mode == MODES[0]:
        st["images"] = st.get("images", 0) + B; st["cells"] = st.get("cells", 0) + B * hw; st["gt"] = st.get("gt", 0) + int(gt.sum())
        for name, s in (("o2o", o1), ("o2m", om)):
            for q in QS:
                k = max(1, int(q * hw)); st[f"{name}_hit_q{q}"] = st.get(f"{name}_hit_q{q}", 0) + int(gt.gather(1, s.topk(k, dim=1).indices).sum()); st[f"k_q{q}"] = st.get(f"k_q{q}", 0) + B * k // 2
            for t in TS:
                st[f"{name}_cells_ge{t}"] = st.get(f"{name}_cells_ge{t}", 0) + int((s >= t).sum()); st[f"{name}_gt_ge{t}"] = st.get(f"{name}_gt_ge{t}", 0) + int((gt & (s >= t)).sum())
    und = o1 < self.b_hi
    if mode.startswith("o2m_q") or mode.startswith("o2o_q"):
        s = om if mode.startswith("o2m") else o1; k = max(1, int(float("0." + mode[-2:]) * hw))
        val, sel = s.masked_fill(~und, -1.0).topk(k, dim=1); m = torch.zeros(B, hw, dtype=torch.bool, device=dev).scatter(1, sel, val > -1.0)
    else:
        t = float("0." + mode[-2:]); val, sel = om.masked_fill(~(und & (om >= t)), -1.0).topk(max(1, int(self.q * hw)), dim=1)
        m = torch.zeros(B, hw, dtype=torch.bool, device=dev).scatter(1, sel, val > -1.0)
    for k_, v in (("n_img", B), ("list", m.sum()), ("list_gt", (m & gt).sum()), ("n_gt", gt.sum())): st[k_] = st.get(k_, 0) + int(v)
    k = max(1, int(m.sum(1).max())); val, s2 = m.float().topk(k, dim=1); return s2, val > 0


BG.BandGatedDetect._select, BG.BandGatedDetect.forward = _select, _forward


def _hook(validator):
    orig = validator.preprocess
    def pre(batch): batch = orig(batch); HOLD["batch"] = batch; return batch
    validator.preprocess = pre


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for seed in (42, 123, 7, 1000, 2000):
    res.setdefault(str(seed), {})
    for mode in MODES:
        if mode in res[str(seed)]: continue
        m = YOLO(f"runs_visdrone/exp011_mech_S2_seed{seed}/weights/last.pt"); det = m.model.model[-1]; assert type(det).__name__ == "BandGatedDetect" and det.cv3 is not None
        HOLD.update(mode=mode, batch=None, stats={}, x1=None, cls=copy.deepcopy(det.cv3[1]).float().cuda().eval())
        m.add_callback("on_val_start", _hook); t0 = time.time()
        f = m.val(data="visdrone.yaml", imgsz=640, batch=16, workers=4, device=0, plots=False, verbose=False); st = HOLD["stats"]
        res[str(seed)][mode] = {"map50": float(f.box.map50), "list_per_img": st["list"] / st["n_img"], "list_precision": st["list_gt"] / max(1, st["list"]), "gt_reached": st["list_gt"] / st["n_gt"], "stats": st if mode == MODES[0] else None}
        json.dump(res, open(OUT, "w"), indent=2); r = res[str(seed)][mode]
        print(f"[pointer] seed {seed} {mode:10s} mAP50 {r['map50']:.4f} list/img {r['list_per_img']:.0f} prec {r['list_precision']:.3f} reached {r['gt_reached']:.3f} ({time.time()-t0:.0f}s)", flush=True)
print("POINTER_ALL_DONE")
