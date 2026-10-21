"""Can a REAL rule remove the band's empty cells (ins_024)? Absolute floor on the stride-8 objectness: cells below b_lo
are decided-negative and take no second look (the SPRT's lower threshold; BandGatedDetect.b_lo, exp013's knob, never
run on VisDrone). Inference only on the exp011 checkpoints. b_lo is CHOSEN on 500 seeded TRAINING images (working
seeds); the frozen eval numbers are reported for every value as a diagnostic, not used for the choice."""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
import torch
from ultralytics import YOLO
from adapters.yolo26n_visdrone_scratch.modules import bandgate as BG

HERE = "trajectory/scratch/exp011"; OUT = f"{HERE}/state/band_floor.json"
FLOORS = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 2e-1)
tr = sorted(l.strip() for l in open("visdrone_train.txt") if l.strip()); sub = sorted(random.Random(42).sample(tr, 500))
open(f"{HERE}/floor_train500.txt", "w").write("\n".join(sub) + "\n")
names = "".join(l for l in open("visdrone.yaml") if not l.startswith(("path:", "train:", "val:", "#")))
open(f"{HERE}/floor_train500.yaml", "w").write(f"path: {os.path.dirname(os.path.dirname(os.path.dirname(sub[0])))}\ntrain: {os.path.abspath(HERE)}/floor_train500.txt\nval: {os.path.abspath(HERE)}/floor_train500.txt\n{names}")
HOLD = {"batch": None, "stats": None}; _orig = BG.BandGatedDetect._select


def _select(self, scores, hw, boxes=None):
    sel, valid = _orig(self, scores, hw, boxes); b = HOLD["batch"]; B = scores.shape[0]
    if b is None or (b["img"].shape[2] // 8) * (b["img"].shape[3] // 8) != hw or b["img"].shape[0] != B: return sel, valid
    H, W = b["img"].shape[2:]; w8 = W // 8; bb = b["bboxes"]; bi = b["batch_idx"].long()
    cell = ((bb[:, 1] * H) // 8).long().clamp(0, H // 8 - 1) * w8 + ((bb[:, 0] * W) // 8).long().clamp(0, w8 - 1)
    gt = torch.zeros(B, hw, dtype=torch.bool, device=scores.device); gt[bi, cell] = True
    m = torch.zeros(B, hw, dtype=torch.bool, device=scores.device).scatter(1, sel, valid); st = HOLD["stats"]
    for k, v in (("images", B), ("band", m.sum()), ("band_gt", (m & gt).sum()), ("gt", gt.sum())): st[k] = st.get(k, 0) + int(v)
    return sel, valid


BG.BandGatedDetect._select = _select


def _hook(validator):
    orig = validator.preprocess
    def pre(batch): batch = orig(batch); HOLD["batch"] = batch; return batch
    validator.preprocess = pre


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for split, data, seeds in (("train500", f"{HERE}/floor_train500.yaml", (42, 123, 7)), ("eval", "visdrone.yaml", (42, 123, 7, 1000, 2000))):
    for seed in seeds:
        for fl in FLOORS:
            key = f"{split}|{seed}|{fl:g}"
            if key in res: continue
            HOLD["batch"], HOLD["stats"] = None, {}; m = YOLO(f"runs_visdrone/exp011_mech_S2_seed{seed}/weights/last.pt"); det = m.model.model[-1]
            assert type(det).__name__ == "BandGatedDetect"; det.b_lo = fl if fl > 0 else None
            m.add_callback("on_val_start", _hook); t0 = time.time()
            f = m.val(data=data, imgsz=640, batch=16, workers=4, device=0, plots=False, verbose=False); st = HOLD["stats"]
            res[key] = {"map50": float(f.box.map50), "band_per_img": st["band"] / st["images"], "band_precision": st["band_gt"] / max(1, st["band"]), "gt_recall": st["band_gt"] / st["gt"]}
            json.dump(res, open(OUT, "w"), indent=2); print(f"[floor] {key:22s} mAP50 {f.box.map50:.4f} band/img {res[key]['band_per_img']:.0f} prec {res[key]['band_precision']:.3f} rec {res[key]['gt_recall']:.3f} ({time.time()-t0:.0f}s)", flush=True)
print("FLOOR_ALL_DONE")
