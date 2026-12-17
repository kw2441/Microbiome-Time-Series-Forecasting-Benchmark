"""Graph learning of GNeuralFlow, training scheme "lgnf" of the authors' code
(https://github.com/gmerca/GNeuralFlow, nfe/experiments/base_experiment.py: learn_dag, train_loop, train_epoch).

The adjacency matrix A is learned in augmented-Lagrangian rounds of `DAG_EPOCHS` epochs that add
0.5*rho*h^2 + alpha*h to the forecast
loss, h(A) = trace(expm(A_hat * A_hat)) - V, A_hat = A / max(A); then the final training of the
network and A together with rho and alpha fixed (the standard loop of exp_main).
Settings are the defaults of the authors' parser.
"""
import copy

import numpy as np
import torch

from utils.globals import accelerator, logger

RHO_FACTOR = 10     # --rho
H_PAR = 0.5         # --h_par
RHO_MAX = 1e26      # --rho_max
H_TOL = 1e-9        # --h_tol
DAG_EPOCHS = 1      # --dag_epochs
MAX_ITER = 20       # --max_iter


def _train_loop(exp, model, train_loader, vali_loader, criterion, rho, alpha):
    """The authors' train_loop for dag_iter >= 0: fresh optimizer, DAG_EPOCHS epochs, best epoch kept."""
    net = accelerator.unwrap_model(model)
    net.graph_learner.rho, net.graph_learner.alpha = rho, alpha
    optimizer = exp._select_optimizer(model)
    use_revin = exp.configs.revin and exp.configs.task_name != "classification"
    best_loss, best_state, h = np.inf, None, None
    for _ in range(DAG_EPOCHS):
        model.train()
        for batch in train_loader:
            if torch.sum(batch["y_mask"]).item() == 0:
                continue
            optimizer.zero_grad()
            batch = {k: v.to(exp.device) for k, v in batch.items()}
            model_batch = exp._revin_norm_batch(batch) if use_revin else batch
            outputs = model(**model_batch, exp_stage="train", train_stage=1, current_epoch=0)
            if use_revin:
                outputs = exp._revin_denorm_outputs(outputs, batch)
            outputs = exp._simplex_project_outputs(outputs)
            loss = criterion(**outputs, exp_stage="train", train_stage=1, current_epoch=0, model=model)["loss"]
            accelerator.backward(loss + outputs["penalty"])
            optimizer.step()
            net.after_step()
            h = float(outputs["h"])
        val_loss = exp.vali(model_train=model, vali_loader=vali_loader, criterion=criterion, current_epoch=1, train_stage=1)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items() if not k.startswith("graph_learner.")}
    if best_state is not None:      # the authors reload the best network; A stays at its last value
        net.load_state_dict({**net.state_dict(), **best_state})
    return h, best_loss


def learn_dag(exp, model, train_loader, vali_loader, criterion):
    """The authors' learn_dag up to the final training, which exp_main runs with the rho and alpha found here."""
    graph = accelerator.unwrap_model(model).graph_learner
    rho, alpha, h_old, n_epochs = 1.0, 0.0, np.inf, 0
    for _ in range(MAX_ITER):
        h = h_old
        while rho < RHO_MAX:
            h, val_loss = _train_loop(exp, model, train_loader, vali_loader, criterion, rho, alpha)
            n_epochs += DAG_EPOCHS
            logger.debug(f"graph learning: rho {rho:.0e}, alpha {alpha:.2e}, h {h:.2e}, validation loss {val_loss:.4f}")
            if h > H_PAR * h_old:
                rho *= RHO_FACTOR
            else:
                break
        h_old = h
        alpha += rho * h
        if h_old <= H_TOL or rho >= RHO_MAX:
            break
    graph.rho, graph.alpha = rho, alpha
    A = graph.adjacency_matrix.detach()
    logger.info(f"graph learning done: {n_epochs} epochs, h {h_old:.2e}, rho {rho:.0e}, alpha {alpha:.2e}, "
                f"{int((A >= 0.1).sum())} of {A.numel() - A.shape[0]} possible edges with weight >= 0.1")
