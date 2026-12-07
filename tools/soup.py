"""Average the weights of two Ultralytics checkpoints of the same architecture ("model soup").

Works when one run was fine-tuned from the other (run 2 ft640 continued from run 1 ft960), so both sit in
the same loss basin. The result is one model, same size and speed as either input.

  python -m tools.soup --a ft960_best.pt --b ft640_best.pt --alpha 0.5 --out soup_best.pt
alpha is the weight of --b: 0 = a, 1 = b. BatchNorm running statistics are averaged too.
"""
import argparse

import torch


def _model(ckpt):
    m = ckpt.get("ema") or ckpt.get("model")
    if m is None:
        raise ValueError("checkpoint has neither 'ema' nor 'model'")
    return m.float()


def soup(a: str, b: str, alpha: float, out: str):
    ca = torch.load(a, map_location="cpu", weights_only=False)
    cb = torch.load(b, map_location="cpu", weights_only=False)
    ma, mb = _model(ca), _model(cb)
    sa, sb = ma.state_dict(), mb.state_dict()
    if sa.keys() != sb.keys() or any(sa[k].shape != sb[k].shape for k in sa):
        raise ValueError("checkpoints have different architectures")
    mixed = {k: (sa[k] * (1 - alpha) + sb[k] * alpha) if sa[k].is_floating_point() else sb[k] for k in sa}
    mb.load_state_dict(mixed)
    ck = {k: v for k, v in cb.items() if k not in ("optimizer", "ema", "model")}
    ck.update(model=mb.half(), ema=None, optimizer=None, soup={"a": a, "b": b, "alpha": alpha})
    torch.save(ck, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    print("soup:", soup(args.a, args.b, args.alpha, args.out))


if __name__ == "__main__":
    main()
