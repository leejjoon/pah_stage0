# Vectorised all-pairs graph for PolarMACE's real-space electrostatics (graph_longrange 0.4.4).
# graph_longrange.realspace_electrostatics.batch_complete_graph_excluding_self_duplicates_vector builds the
# per-molecule complete graph with a Python loop over molecules (a GPU sync per molecule) and is called 5x per forward:
# ~1.3 ms per molecule per call, so batched dipole evaluation does not get cheaper per frame with batch size and
# training is CPU-bound. This replacement builds the same edge list (same order, for PyG batches whose `batch` is
# sorted, as mace's are) with tensor ops only. install() patches the module attribute, which all callers look up.
#   python d1/polar_fastgraph.py check                       # equality test against the original
#   python d1/polar_fastgraph.py train <run_train args...>   # mace.cli.run_train with the patch (torchrun-able)
# DIPOLE_LOSS=total | sqrtN (environment, train only): replaces mace's per-atom dipole loss ((dmu/N)^2, which gives a
# 126-atom cation ~1/49 of the weight of an 18-atom one) with (dmu)^2 or (dmu/sqrt N)^2, for every loss class that
# uses mace.modules.loss.weighted_mean_squared_error_dipole (energy_forces_dipole included).
# DIPOLE_FRAME_WEIGHT=1 (environment, train only): per-frame dipole weights (config_dipole_weight), which mace ignores.
# POLAR_INIT=<exported .model> (environment, train only): start from that model's weights (fine-tuning; the config
# must describe the same architecture).
import sys
import torch


@torch.no_grad()
def complete_graph_excluding_self_duplicates(batch: torch.Tensor, N: int) -> torch.Tensor:
    batch = batch.long()
    orig2 = torch.arange(batch.size(0), device=batch.device).repeat_interleave(N)
    batch2 = batch.repeat_interleave(N)
    if batch2.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=batch.device)
    D = torch.bincount(batch2)                        # duplicated nodes per graph
    start = torch.cumsum(D, 0) - D
    per_row = D[batch2]                               # each node pairs with every node of its graph
    rows = torch.repeat_interleave(torch.arange(batch2.numel(), device=batch.device), per_row)
    row_start = torch.cumsum(per_row, 0) - per_row
    within = torch.arange(rows.numel(), device=batch.device) - torch.repeat_interleave(row_start, per_row)
    cols = start[batch2[rows]] + within
    keep = orig2[rows] != orig2[cols]
    return torch.stack([rows[keep], cols[keep]], dim=0)


def install():
    from graph_longrange import realspace_electrostatics as rs
    rs._orig_complete_graph = getattr(rs, "_orig_complete_graph", rs.batch_complete_graph_excluding_self_duplicates_vector)
    rs.batch_complete_graph_excluding_self_duplicates_vector = complete_graph_excluding_self_duplicates


def check():
    from graph_longrange import realspace_electrostatics as rs
    for sizes in ([24, 24, 3], [1, 5, 126], [126] * 7, [2]):
        b = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
        for N in (1, 4):
            ref = rs.batch_complete_graph_excluding_self_duplicates_vector(b, N)
            new = complete_graph_excluding_self_duplicates(b, N)
            assert torch.equal(ref, new), (sizes, N)
    print("identical edge lists")


if __name__ == "__main__":
    cmd = sys.argv.pop(1)
    if cmd == "check":
        check()
    elif cmd == "train":
        install()
        import os
        mode = os.environ.get("DIPOLE_LOSS", "per_atom")
        if os.environ.get("DIPOLE_FRAME_WEIGHT") == "1":
            # mace's dipole loss ignores the per-frame weights; this one multiplies each frame's (dmu / N)^2 by
            # config_weight * config_dipole_weight (extxyz info keys; 1 when absent), as the energy and force losses do
            from mace.modules import loss as L
            assert mode == "per_atom", "DIPOLE_FRAME_WEIGHT is implemented for the per-atom dipole loss only"

            def dipole_loss_w(ref, pred, ddp=None):
                n = (ref.ptr[1:] - ref.ptr[:-1]).unsqueeze(-1).to(pred["dipole"].dtype)
                w = (ref.weight.view(-1, 1) * ref.dipole_weight.view(ref.weight.numel(), -1)).to(pred["dipole"].dtype)
                return L.reduce_loss(w * torch.square((ref["dipole"] - pred["dipole"]) / n), ddp)
            L.weighted_mean_squared_error_dipole = dipole_loss_w
            print("polar_fastgraph: dipole loss weighted per frame (config_weight * config_dipole_weight)", flush=True)
        if mode != "per_atom":
            from mace.modules import loss as L
            p = {"total": 0.0, "sqrtN": 0.5}[mode]

            def dipole_loss(ref, pred, ddp=None):
                n = (ref.ptr[1:] - ref.ptr[:-1]).unsqueeze(-1).to(pred["dipole"].dtype)
                return L.reduce_loss(torch.square((ref["dipole"] - pred["dipole"]) / n ** p), ddp)
            L.weighted_mean_squared_error_dipole = dipole_loss
            print(f"polar_fastgraph: dipole loss = (dmu / N^{p})^2", flush=True)
        init = os.environ.get("POLAR_INIT")
        if init:
            # Fine-tune start without a training checkpoint: the model run_train builds from the config gets every
            # parameter and buffer (E0s, scale/shift included) of an exported model file, strict.
            import mace.cli.run_train as RT
            _configure = RT.configure_model

            def configure_model(*args, **kw):
                model, out = _configure(*args, **kw)
                src = torch.load(init, map_location="cpu", weights_only=False)
                model.load_state_dict(src.state_dict(), strict=True)
                print(f"polar_fastgraph: model initialised from {init}", flush=True)
                return model, out
            RT.configure_model = configure_model
        from mace.cli.run_train import main
        main()
