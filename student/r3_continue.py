"""Amendment R3-C: prepare a cap_bound seed for an uncapped continuation (state surgery on ckpt_seed<s>.pt).

Usage: python r3_continue.py <out_dir> <seed> [<seed> ...]
For each seed whose checkpoint has stop_reason == "cap_bound":
  - the partial-epoch val evaluation done AT the cap stays in history (flagged "cap_eval") and in best-checkpoint selection,
    but plays no part in plateau detection (it was an artefact of the cap, not an epoch boundary): plateau compares
    against "plateau_best", the best over epoch-boundary evaluations only;
  - the epoch counter is rolled back so training resumes the SAME epoch at the same step (same permutation, same optimiser
    state, constant LR), i.e. mechanically continuous with the interrupted run;
  - the cap time is recorded; r3_run.py shifts plateau_ts by the interruption gap on resume, so the +1 h window counts
    training wall time only.
Seeds that stopped for any other reason are left untouched. Files written at the cap are kept with a _capbound suffix.
"""
import json
import os
import sys
from pathlib import Path

import torch


def main(out, seeds):
    out = Path(out)
    for s in seeds:
        ck_path = out / f"ckpt_seed{s}.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        st = ck["state"]
        if st.get("stop_reason") != "cap_bound":
            print(f"seed {s}: stop_reason {st.get('stop_reason')} -> no continuation"); continue
        last = st["history"][-1]
        assert last["partial"], "cap_bound stop must end with a partial-epoch evaluation"
        last["cap_eval"] = True
        if st["plateau_ts"] is None:   # pre-plateau: bad was 0 before the cap eval (patience 1); a worse cap eval must not count
            st["bad"] = 0
        st["epoch"] -= 1               # r3_run increments epoch on a stop; resume the same epoch at state["step"]
        st["continuation"] = {"cap_ts": last["t"], "cap_epoch": last["epoch"], "cap_step": st["step"],
                              "best_at_cap": st["best"], "resumed_ts": None,
                              "plateau_best": min([h["val_kl"] for h in st["history"][:-1]], default=float("inf"))}
        st["done"], st["stop_reason"] = False, None
        tj = out / f"train_seed{s}.json"
        if tj.exists():
            os.replace(tj, out / f"train_seed{s}_capbound.json")
        tmp = f"{ck_path}.tmp"
        torch.save(ck, tmp)
        os.replace(tmp, ck_path)
        print(f"seed {s}: prepared continuation from epoch {st['epoch'] + 1} step {st['step']} "
              f"(cap at {last['t']}, best val KL {st['best']:.4f})")


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
