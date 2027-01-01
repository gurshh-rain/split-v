"""Emit anonymous, indexed B64 clip measurements and tie each timing cohort back to the full run.

For each split file, the last axis is the official clip index. Prediction, token
and action arrays have leading seed and target axes. Other control families are
stored as [seed, family, target, clip]. Source IDs are dense within each dataset
and shared between HMDB51 splits. No pixels, local paths or weights are exported.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, write_table
from .camera_audit import COHORTS
from .flux_fit import BASE
from .flux_stats import _clusters
from .job import digest
from .motion_cache import ROOT
from .motion_features import OUT
from .motion_stats import Split, load_split
from .series import SEEDS, read

ARRAYS = ("flux_pred","rlt_pred","candidate_pred","candidate_tokens","rlt_tokens","flux_tokens",
          "flux_reuse","flux_coarse","flux_split","candidate_reuse","candidate_coarse","candidate_split",
          "flux_quiet_tokens","candidate_quiet_tokens","flux_changed_reused","candidate_changed_reused",
          "changed_actions","candidate_extra","flux_high","rlt_changed_regions")


def release(part: Split, clusters: NDArray[np.int64]) -> Row:
    case = part.name
    ref = part.ref
    folder = ROOT/case
    output = OUT/"clips"/f"{case}.npz"
    output.parent.mkdir(exist_ok=True,parents=True)
    entries = [folder/f"seed{i}" for i in SEEDS]
    rows = []
    for entry in entries:
        job = read(entry/"eval.json")
        if job["sha256"]!=digest(entry/"accuracy_64.npz") or job["lock"]!=digest(ROOT/"locked.json"):
            raise ValueError(f"Evaluation provenance mismatch in {entry}")
        with np.load(entry/"diagnostics.npz") as z:
            if not np.array_equal(z["ids"],ref.ids) or not np.array_equal(z["labels"],ref.labels):
                raise ValueError(f"Unmatched diagnostic IDs in {entry}")
            rows.append({k:z[k] for k in ARRAYS})
    data = {k:np.stack([r[k] for r in rows]).astype(np.uint16) for k in ARRAYS}
    affected = data["candidate_extra"]>0
    if (np.any((data["changed_actions"]>0)!=affected) or np.any(affected&~part.groups["calm"]) or
            np.any(data["candidate_tokens"]>data["flux_tokens"])):
        raise ValueError(f"Actions changed outside the selected lower tier in {case}")
    for method in ("flux","candidate"):
        a,b,c = [data[method+"_"+k] for k in ("reuse","coarse","split")]
        if not np.all(a+b+c==392) or not np.array_equal(b+4*c,data[method+"_tokens"]):
            raise ValueError(f"Bad token decomposition in {case}")
    with np.load(folder/"groups.npz") as z:
        features = {k:z[k].astype(np.uint16) for k in ("total","hot","peak","score")}
    cuts = read(BASE/case/"seed0/locked.json")["cuts"]
    np.savez_compressed(output,cluster=clusters.astype(np.uint16),label=ref.labels.astype(np.uint8),
                        fractions=ref.fractions,taus=ref.taus,cuts=cuts,families=part.families,
                        correct=part.values[:,0].astype(bool),tokens=part.values[:,1].astype(np.uint16),
                        **data,**features,**part.groups)
    with np.load(output,allow_pickle=False) as exported:
        if (not np.array_equal(exported["correct"],part.values[:,0]>0) or
                not np.array_equal(exported["tokens"],part.values[:,1])):
            raise ValueError(f"Round trip failed at {output}")
    flat = ~affected
    return {"case":case,"observations":int(affected.size),"trimmed":int(affected.sum()),
            "unchanged_mask_flips":int((flat&(data["candidate_pred"]!=data["flux_pred"])).sum()),
            "id_order_sha256":hashlib.sha256(json.dumps(ref.ids.tolist()).encode()).hexdigest(),
            "sha256":digest(output)}


def timing(case: str, seed: int, bs: int) -> list[Row]:
    root = ROOT/case/f"seed{seed}"
    reference = BASE/case/f"seed{seed}"/f"accuracy_{bs}.npz"
    with np.load(reference) as ref:
        ids,labels = ref["ids"],ref["labels"]
        lookup = {key:i for i,key in enumerate(ids)}
        controls = ("fused_rlt" if bs==64 else "rapid_rlt","flux")
        methods = controls+("candidate",)
        positions = [ref["families"].tolist().index(key) for key in controls]
        pred,ln,bits = ref["predictions"][positions],ref["lengths"][positions],ref["masks"][positions]
    if bs==64:
        with np.load(root/"accuracy_64.npz") as extra:
            if not np.array_equal(ids,extra["ids"]) or not np.array_equal(labels,extra["labels"]):
                raise ValueError(f"Candidate timing identities differ for {case}")
            pred,ln,bits = [np.concatenate((a,extra[k][None])) for a,k in
                            zip((pred,ln,bits),("predictions","lengths","masks"),strict=True)]
    rows: list[Row] = []
    for t in range(ln.shape[1]):
        for j,key in enumerate(methods):
            trial = read(root/"timing"/f"{bs}_{t}_{key}_0.json")
            idx = np.array([lookup[i] for i in trial["ids"]])
            values = trial["direct"]
            if not np.array_equal(labels[idx],trial["labels"]):
                raise ValueError(f"Timing labels differ at {case} {seed} {t} {bs}")
            row: Row = {"case":case,"seed":seed,"target":t,"bs":bs,"family":key,"count":len(idx),
                        "full_reference":j<len(pred),"length_changes":None,"mask_match":None,"top1_changes":None}
            if j<len(pred):
                row.update({"length_changes":int(np.count_nonzero(ln[j,t,idx]!=values["lengths"])),
                            "mask_match":hashlib.sha256(bits[j,t,idx].tobytes()).hexdigest()==values["mask_sha256"],
                            "top1_changes":int(np.count_nonzero(pred[j,t,idx]!=values["predictions"]))})
            rows.append(row)
    return rows


if __name__=="__main__":
    summary: list[Row] = []
    audit: list[Row] = []
    for corpus,settings in COHORTS.items():
        parts = [load_split(case,src) for case,src in settings]
        clusters,_ = _clusters(corpus,[p.ref.ids for p in parts],[p.ref.labels for p in parts])
        for part,idx in zip(parts,clusters,strict=True):
            summary.append(release(part,idx))
            for i in SEEDS:
                for batch in (1,64):
                    audit.extend(timing(part.name,i,batch))
    write_table(OUT/"clips"/"index.csv",summary)
    write_table(OUT/"timing"/"identity.csv",audit)
    print(json.dumps(summary))
