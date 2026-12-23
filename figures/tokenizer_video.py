"""Side-by-side tokenizer video: each method's tokens drawn over the frames of any video, at one shared budget.

    python figures/tokenizer_video.py splitv/test.mp4 --out figures/demo

The video is cut into the model's clips (16 frames at stride 4, so one clip per 64 raw frames, 8 two-frame slots;
a short last stretch gets one more clip that ends on the last frame). Each clip goes through the UCF101 test
pipeline: short side resized to 240, centre 224 crop, so a portrait video shows its middle square.

Every tokenizer is set to the same mean token count over the video's clips. Per-frame SPLIT spends 392 + 24k on
every clip; RLT's tau, SPLIT-V's cost mu and the heuristic's budget are bisected to that mean. This is a per-video
match, for the picture only: the paper's budgets are set on training clips.

Drawn per 32 px region as in fig6: faded = no new token (an earlier token stands in), yellow square = one coarse
token, white 2x2 = four fine tokens. Each raw frame shows the token map of the slot it falls in. Under each panel:
that clip's token count and the backbone's top-1 UCF101 class with those tokens.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from splitv.splitv_policy import actions_to_valid, heuristic_actions, load_splitv, policy_inputs  # noqa: E402
from splitv.train_video import load_video_backbone  # noqa: E402
from splitv.train_video_policy import load_video_policy, video_policy_logits  # noqa: E402
from splitv.video_data import Normalizer, ucf101_items  # noqa: E402
from splitv.video_tokens import _per_slot_topk, from_actions, n_tokens, rlt, uniform  # noqa: E402
from splitv.video_vit import N_FULL  # noqa: E402

RUNS = ROOT / "runs" / "phase2_ucf101"
NF, STRIDE, SHORT, CROP = 16, 4, 240, 224
SPAN = (NF - 1) * STRIDE + 1  # raw frames one clip's samples cover
WINDOW = NF * STRIDE           # raw frames shown per clip

P = 392                        # panel side: 7 regions of 56 px (= 32 px at 224), fine cells 28 px
M, G = 28, 14                  # outer margin, gutter between panels
INK, INK2, BG = (25, 25, 25), (102, 102, 102), (255, 255, 255)
COARSE_EDGE = (255, 210, 63)
FINE_EDGE = (255, 255, 255, 215)


def font(size, bold=False):
    for p in (f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
              "/System/Library/Fonts/Helvetica.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def cls_name(c):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", c).replace("_", " ")


def decode(path):
    """Model frames (n, 224, 224, 3) exactly as the test loader makes them, the same square from the source
    pixels at panel size (n, P, P, 3), and the frame rate."""
    model, disp = [], []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = s.average_rate
        for f in c.decode(s):
            w, h = f.width, f.height
            sc = SHORT / min(w, h)
            mw, mh = (round(w * sc), round(h * sc)) if min(w, h) != SHORT else (w, h)
            m = (f.reformat(width=mw, height=mh) if (mw, mh) != (w, h) else f).to_ndarray(format="rgb24")
            top, left = (mh - CROP) // 2, (mw - CROP) // 2
            model.append(m[top:top + CROP, left:left + CROP])
            box = (left / sc, top / sc, (left + CROP) / sc, (top + CROP) / sc)
            disp.append(np.asarray(f.to_image().crop(tuple(round(b) for b in box)).resize((P, P), Image.LANCZOS)))
    return np.stack(model), np.stack(disp), fps


def clips_for(n):
    """[(sample indices (16,), first raw frame shown, end)] covering frames 0..n-1."""
    if n < SPAN:  # too short for stride 4: spread the 16 samples, as clip_indices does
        return [(np.linspace(0, n - 1, NF).round().astype(int), 0, n)]
    out = [(s + np.arange(NF) * STRIDE, s, s + WINDOW) for s in range(0, n - SPAN + 1, WINDOW)]
    out[-1] = (out[-1][0], out[-1][1], min(out[-1][2], n))
    if out[-1][2] < n:  # the rest gets a clip ending on the last frame
        s = n - SPAN
        out.append((s + np.arange(NF) * STRIDE, out[-1][2], n))
    return out


def bisect(tokens_of, target, lo, hi, iters=40, log=False, rising=False):
    """Knob value whose mean tokens are nearest the target; tokens fall as the knob rises (rise if `rising`)."""
    best = None
    for _ in range(iters):
        mid = math.sqrt(lo * hi) if log else (lo + hi) / 2
        t = tokens_of(mid)
        if best is None or abs(t - target) < abs(best[1] - target):
            best = (mid, t)
        lo, hi = (mid, hi) if (t > target) != rising else (lo, mid)
    return best


def render(frame, v):
    """frame (P, P, 3) uint8; v (49, 5) bool [coarse, fine0..3] -> PIL image with the token map."""
    R, h = P // 7, P // 14
    fade = np.zeros((14, 14), bool)
    for r in range(49):
        gy, gx = r // 7, r % 7
        if not v[r].any():
            fade[2 * gy:2 * gy + 2, 2 * gx:2 * gx + 2] = True
        elif not v[r, 0]:
            for j in range(4):
                fade[2 * gy + j // 2, 2 * gx + j % 2] = not v[r, 1 + j]
    img = frame.astype(np.float32) / 255
    mask = np.kron(fade, np.ones((h, h), bool))[..., None]
    img = np.where(mask, 0.35 * img.mean(-1, keepdims=True) + 0.6, img)
    pil = Image.fromarray((img * 255).round().astype(np.uint8))
    d = ImageDraw.Draw(pil, "RGBA")
    for r in range(49):
        y, x = R * (r // 7), R * (r % 7)
        if v[r, 0]:
            d.rectangle([x + 1, y + 1, x + R - 2, y + R - 2], outline=COARSE_EDGE, width=2)
        elif v[r, 1:].any():
            for j in range(4):
                if v[r, 1 + j]:
                    yy, xx = y + h * (j // 2), x + h * (j % 2)
                    d.rectangle([xx + 1, yy + 1, xx + h - 2, yy + h - 2], outline=FINE_EDGE, width=1)
    return pil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=str(ROOT / "figures" / "demo"))
    ap.add_argument("--k", type=int, default=9, help="per-frame SPLIT's splits per slot; sets the shared budget "
                    "392 + 24k (k = 9: 608 tokens, about RLT tau 0.4's mean on UCF101)")
    ap.add_argument("--splitv", default=str(RUNS / "splitv_rho0.4_kl.pt"))
    ap.add_argument("--perframe", default=str(RUNS / "vpolicy_rho0.4_f1.pt"))
    ap.add_argument("--ws-tau", type=float, default=0.2, help="RLT threshold of the heuristic (SPLIT-V's teacher)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    frames, disp, fps = decode(args.video)
    n = len(frames)
    clips = clips_for(n)
    print(f"{n} frames at {float(fps):.2f} fps -> {len(clips)} clips")

    dev = torch.device(args.device)
    torch.set_grad_enabled(False)
    model = load_video_backbone(RUNS / "backbone.pt", dev)
    sv_pol, sv_fb, _ = load_splitv(args.splitv, model.dim, dev)
    pf_pol, pf_fb, _ = load_video_policy(args.perframe, model.dim, dev)
    classes = ucf101_items(ROOT / "data", 1, False)[1]

    batch = torch.from_numpy(np.stack([frames[idx] for idx, _, _ in clips]))
    x, _ = Normalizer(dev)(batch)
    emb = model.embed(x)
    target = N_FULL // 4 + 24 * args.k
    mean_tok = lambda v: n_tokens(v).float().mean().item()  # noqa: E731

    sv_inp, h_inp = policy_inputs(model, emb, x, sv_fb), policy_inputs(model, emb, x, 0)
    splitv_v = lambda mu: actions_to_valid(sv_pol(sv_inp, mode="mode", mu=mu)[1])  # noqa: E731
    heur_v = lambda rho: actions_to_valid(heuristic_actions(h_inp, rho, args.ws_tau))  # noqa: E731
    tau, _ = bisect(lambda t: mean_tok(rlt(x, t)), target, 1e-4, 20.0, log=True)
    mu, _ = bisect(lambda m: mean_tok(splitv_v(m)), target, -20.0, 20.0)
    rho, _ = bisect(lambda r: mean_tok(heur_v(r)), target, 0.0, 1.0, rising=True)
    logits = video_policy_logits(pf_pol, model, emb, pf_fb).float()
    methods = [  # key, title, valid (C, 8, 49, 5), knob
        ("input", "Input", uniform(len(clips), True, dev), "all tokens"),
        ("rlt", "RLT", rlt(x, tau), f"tau {tau:.3f}"),
        ("perframe", "Per-frame SPLIT", from_actions(_per_slot_topk(logits, args.k)), f"k {args.k}"),
        ("heuristic", "Reuse + split heuristic", heur_v(rho), f"rho {rho:.3f}, tau {args.ws_tau}"),
        ("splitv", "SPLIT-V", splitv_v(mu), f"mu {mu:+.3f}"),
    ]

    # for reference: what the UCF101-calibrated settings (both ~610 tokens on UCF101) spend on this video
    meta = json.loads((RUNS / "eval_phase4_seeds.json").read_text())
    mu_ucf = meta["splitv_mu"][Path(args.splitv).stem]["0.3698"]
    ref = {"rlt_tau0.4": mean_tok(rlt(x, 0.4)), "splitv_mu_ucf101": mean_tok(splitv_v(mu_ucf))}

    summary = {"video": str(args.video), "frames": n, "fps": float(fps), "clips": len(clips), "target_tokens": target,
               "ucf101_settings_on_this_video": ref, "methods": {}}
    for key, title, v, knob in methods:
        p = model(x, v, emb).float().softmax(1)
        conf, pred = p.max(1)
        tok = n_tokens(v)
        summary["methods"][key] = {"knob": knob, "tokens_per_clip": tok.tolist(), "mean_tokens": tok.float().mean().item(),
                                   "top1": [classes[i] for i in pred.tolist()], "conf": [round(c, 3) for c in conf.tolist()]}
        print(f"{title:26s} {knob:22s} mean {tok.float().mean():6.1f} tokens  "
              f"{', '.join(f'{classes[i]} {c:.2f}' for i, c in zip(pred.tolist(), conf.tolist()))}")
    print(f"UCF101 settings on this video: RLT tau 0.4 {ref['rlt_tau0.4']:.0f} tokens, "
          f"SPLIT-V mu {mu_ucf:+.3f} {ref['splitv_mu_ucf101']:.0f} tokens (both ~610 on UCF101 test)")
    (out / f"{stem}_tokenizers.json").write_text(json.dumps(summary, indent=1))
    valid = {key: v.cpu().numpy() for key, _, v, _ in methods}

    # layout
    f_title, f_head, f_body, f_small = font(26, True), font(22, True), font(19), font(17)
    W = 2 * M + len(methods) * P + (len(methods) - 1) * G
    y_head = M + 44
    y_panel = y_head + 34
    y_foot = y_panel + P + 12
    y_key = y_foot + 62
    H = y_key + 30 + M
    W, H = W + W % 2, H + H % 2

    def frame_at(f):
        c = max(i for i, (_, lo, _) in enumerate(clips) if lo <= f)
        idx = clips[c][0]
        s = min(int(np.searchsorted(idx[::2], f, side="right")) - 1, 7)
        s = max(s, 0)
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((M, M), f"Same token budget: {target} tokens per 16-frame clip on average "
               f"({100 * target / N_FULL:.0f}% of {N_FULL})", font=f_title, fill=INK)
        tr = f"clip {c + 1}/{len(clips)}   slot {s + 1}/8   {f / float(fps):5.1f} s"
        d.text((W - M - d.textlength(tr, font=f_body), M + 5), tr, font=f_body, fill=INK2)
        for m, (key, title, _, _) in enumerate(methods):
            x0 = M + m * (P + G)
            d.text((x0, y_head + 2), title, font=f_head, fill=INK)
            panel = Image.fromarray(disp[f]) if key == "input" else render(disp[f], valid[key][c, s])
            im.paste(panel, (x0, y_panel))
            info = summary["methods"][key]
            tok = info["tokens_per_clip"][c]
            d.text((x0, y_foot), f"{tok} tokens this clip ({100 * tok / N_FULL:.0f}%)", font=f_body, fill=INK)
            d.text((x0, y_foot + 26), f"predicts {cls_name(info['top1'][c])} ({100 * info['conf'][c]:.0f}%)",
                   font=f_small, fill=INK2)
        # key
        kx, ky, sw = M, y_key, 22
        for label, kind in (("coarse token (32 px)", "coarse"), ("fine tokens (16 px)", "fine"),
                            ("no new token: an earlier one stands in", "none")):
            d.rectangle([kx, ky, kx + sw, ky + sw], fill=(122, 122, 122) if kind != "none" else (217, 217, 217),
                        outline=COARSE_EDGE if kind == "coarse" else None, width=2)
            if kind == "fine":
                d.line([kx + sw // 2, ky, kx + sw // 2, ky + sw], fill=(255, 255, 255), width=1)
                d.line([kx, ky + sw // 2, kx + sw, ky + sw // 2], fill=(255, 255, 255), width=1)
                d.rectangle([kx, ky, kx + sw, ky + sw], outline=(255, 255, 255), width=1)
            d.text((kx + sw + 8, ky), label, font=f_small, fill=INK2)
            kx += sw + 8 + d.textlength(label, font=f_small) + 34
        note = "Centre square of the frame (the model's 224 x 224 crop)"
        d.text((W - M - d.textlength(note, font=f_small), ky), note, font=f_small, fill=INK2)
        return im

    # encode: real speed with the source audio, and half speed without
    audio_src = av.open(str(args.video))
    a_in = next((s for s in audio_src.streams if s.type == "audio"), None)
    outs = []
    for name, rate, with_audio in ((f"{stem}_tokenizers.mp4", fps, True), (f"{stem}_tokenizers_half_speed.mp4", fps / 2, False)):
        o = av.open(str(out / name), "w")
        vs = o.add_stream("libx264", rate=rate)
        cc = vs.codec_context
        cc.width, cc.height, cc.pix_fmt = W, H, "yuv420p"
        cc.options = {"crf": "18", "preset": "medium"}
        a_out = o.add_stream_from_template(a_in) if (with_audio and a_in is not None) else None
        outs.append((o, vs, a_out))
    stills = sorted({int(n * q) for q in (0.15, 0.5, 0.85)})
    for f in range(n):
        im = frame_at(f)
        if f in stills:
            im.save(out / f"{stem}_tokenizers_t{f / float(fps):04.1f}s.png")
        for o, vs, _ in outs:
            vf = av.VideoFrame.from_image(im)
            vf.pts = f  # stream time base is 1 / rate
            for pkt in vs.encode(vf):
                o.mux(pkt)
    for o, vs, a_out in outs:
        for pkt in vs.encode():
            o.mux(pkt)
        if a_out is not None:
            for pkt in audio_src.demux(a_in):
                if pkt.dts is None:
                    continue
                pkt.stream = a_out
                o.mux(pkt)
        o.close()
    audio_src.close()
    print(f"wrote {out}/{stem}_tokenizers.mp4, {stem}_tokenizers_half_speed.mp4, stills {stills}, json")


if __name__ == "__main__":
    main()
