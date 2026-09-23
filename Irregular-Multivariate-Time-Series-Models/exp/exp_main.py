# Code from: https://github.com/Ladbaby/PyOmniTS
import datetime
import importlib
import json
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Generator

import numpy as np
import torch
from accelerate import load_checkpoint_in_model
from torch import Tensor, optim
from torch.nn import Module
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    LRScheduler,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.ExpConfigs import ExpConfigs
from utils.globals import accelerator, logger
from utils.metrics import (
    metric,
    metric_classification,
)
from utils.tools import (
    EarlyStopping,
    simplex_project_flattened,
    test_gpu_memory,
    test_params_flop,
    test_train_time,
)
from layers.RevIN.RevIN import MaskedRevIN

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, configs: ExpConfigs):
        '''
        Available variables:
        - self.configs
        - self.device
        '''
        super(Exp_Main, self).__init__(configs)
        if configs.revin and configs.task_name != "classification":
            self.revin_layer = MaskedRevIN(num_features=configs.enc_in).to(self.device)

    def _simplex_project_outputs(self, outputs: dict) -> dict:
        """Project outputs['pred'] onto the probability simplex: clamp negatives, L1-normalise."""
        if "pred" not in outputs:
            return outputs
        pred = outputs["pred"]
        # Some models (e.g. GraFITi, HyperIMTS) emit a flattened (B, N_obs) pred
        # during train/val where dim=-1 is the observation axis, not the feature
        # axis. They hand us the observation indices so the projection can be done
        # per-timestep over channels — and, crucially, *after* RevIN denorm, which
        # the shape guard below would otherwise skip for them.
        if "obs_time_indices" in outputs and "obs_channel_indices" in outputs:
            return self._simplex_project_flattened_outputs(outputs)
        # L1-normalising over an observation axis would corrupt the training
        # signal, so only the standard (B, T, C) layout is projected here.
        # Read the channel count from configs, not self.revin_layer: simplex
        # projection runs unconditionally but the RevIN layer only exists when
        # configs.revin is set.
        if not (pred.ndim == 3 and pred.shape[-1] == self.configs.enc_in):
            return outputs
        pred = pred.clamp(min=0)
        row_sums = pred.sum(dim=-1, keepdim=True)
        num_features = pred.shape[-1]
        # A timestep whose channels are all non-positive carries no usable
        # composition; assign it the uniform composition (1/C per channel)
        # rather than the degenerate all-zero vector (which would not sum to 1).
        uniform = pred.new_full(pred.shape, 1.0 / num_features)
        normalized = pred / row_sums.clamp(min=1e-12)
        pred = torch.where(row_sums > 0, normalized, uniform)
        return {**outputs, "pred": pred}

    def _simplex_project_flattened_outputs(self, outputs: dict) -> dict:
        """Denormalize then simplex-project a flattened (B, N_obs) train/val pred.

        GraFITi and HyperIMTS return their predictions as a scattered list of
        (timestep, channel) observations rather than (B, T, C), so
        _revin_denorm_outputs' shape guard skips them. Clip-and-renormalise in
        RevIN space is destructive: the normalized targets are ~zero-mean, so
        roughly half the entries clamp to 0 with zero gradient and whole timesteps
        fall through to the constant uniform branch. Undo the normalization per
        observation first — using the channel index of each observation to gather
        the right RevIN statistics — so clipping happens in the original
        non-negative abundance space, exactly as it does for dense models.
        """
        pred = outputs["pred"]
        time_indices = outputs["obs_time_indices"].to(torch.int64)
        channel_indices = outputs["obs_channel_indices"].to(torch.int64)
        mask = outputs.get("mask")
        if mask is None:
            mask = torch.ones_like(pred)

        use_revin = self.configs.revin and self.configs.task_name != "classification"
        if use_revin:
            # RevIN stats are (B, 1, C); gather the per-observation channel's stats
            mean = self.revin_layer.mean[:, 0, :].gather(1, channel_indices)
            stdev = self.revin_layer.stdev[:, 0, :].gather(1, channel_indices)
            pred = pred * stdev + mean
            if "true" in outputs:
                # true is the same flattened layout in normalized space; denormalize
                # it too or the loss would compare abundances against z-scores.
                outputs = {**outputs, "true": outputs["true"] * stdev + mean}

        pred = simplex_project_flattened(pred, time_indices, mask)
        return {**outputs, "pred": pred}

    def _revin_norm_batch(self, batch: dict) -> dict:
        """Normalize batch['x'] (and batch['y']) with experiment-level MaskedRevIN."""
        x_norm = self.revin_layer(batch["x"], "norm", batch.get("x_mask"))
        model_batch = {**batch, "x": x_norm}
        if "y" in batch:
            model_batch["y"] = self.revin_layer._normalize(batch["y"])
        return model_batch

    def _revin_denorm_outputs(self, outputs: dict, original_batch: dict) -> dict:
        """Denormalize outputs['pred'] and restore outputs['true'] to original scale."""
        if "pred" in outputs:
            pred = outputs["pred"]
            # Some models (e.g. GraFITi) return pred in a flattened format (B, N_obs)
            # during train/val rather than the standard (B, T, C). RevIN stats have
            # shape (B, 1, C) and can't broadcast against a 2-D or wrong-C tensor.
            # In that case, pred and true are already in the same normalized space,
            # so skip denorm and leave them consistent for the loss computation.
            if pred.ndim == 3 and pred.shape[-1] == self.revin_layer.num_features:
                outputs["pred"] = self.revin_layer(pred, "denorm")
                if "true" in outputs and "y" in original_batch:
                    outputs["true"] = original_batch["y"]
        return outputs

    def _build_model(self) -> Module:
        # dynamically import the desired model class
        model_module = importlib.import_module("models." + self.configs.model_name)
        model = model_module.Model(self.configs)
        return model

    def _get_data(self, flag: str) -> tuple[Dataset, DataLoader]:
        data_set, data_loader = data_provider(self.configs, flag)
        return data_set, data_loader

    def _select_optimizer(self, model: Module) -> optim.Optimizer:
        model_optim = optim.Adam(model.parameters(), lr=self.configs.learning_rate)
        return model_optim

    def _select_lr_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler:
        # Initialize scheduler based on configs.lradj
        if self.configs.lr_scheduler == 'ExponentialDecayLR':
            '''
            Originally named as 'type1'
            '''
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 0.5 ** epoch)
        elif self.configs.lr_scheduler == 'ManualMilestonesLR':
            '''
            Originally named as 'type2'
            '''
            from lr_schedulers.ManualMilestonesLR import ManualMilestonesLR

            # Convert 1-based epochs to 0-based
            user_milestones = {2:5e-5, 4:1e-5, 6:5e-6, 8:1e-6, 10:5e-7, 15:1e-7, 20:5e-8}
            milestones = {k-1: v for k, v in user_milestones.items()}
            scheduler = ManualMilestonesLR(optimizer, milestones)
        elif self.configs.lr_scheduler == 'DelayedStepDecayLR':
            '''
            Originally named as 'type3'
            '''
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 2 else (0.8 ** (epoch - 2)))
        elif self.configs.lr_scheduler == 'CosineAnnealingLR':
            '''
            Originally named as 'cosine'
            '''
            scheduler = CosineAnnealingLR(optimizer, T_max=self.configs.train_epochs, eta_min=0.0)
        elif self.configs.lr_scheduler == "MultiStepLR":
            '''
            Configured following CSDI
            '''
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[0.75 * self.configs.train_epochs, 0.9 * self.configs.train_epochs], gamma=self.configs.lr_scheduler_gamma
            )
        else:
            logger.exception(f"Unknown lr scheduler '{self.configs.lr_scheduler}'", stack_info=True)
            exit(1)

        return scheduler

    def _select_criterion(self) -> Module:
        # dynamically import the desired loss function
        loss_module = importlib.import_module("loss_fns." + self.configs.loss)
        criterion = loss_module.Loss(self.configs)
        return criterion

    def _get_state_dict(self, path: Path) -> OrderedDict:
        '''
        Fix model state dict errors
        '''
        logger.info(f"Loading model checkpoint from {path}")
        state_dict = torch.load(path, map_location=self.device)
        new_state_dict = OrderedDict()
        if_fixed = False
        for key, value in state_dict.items():
            # you may insert modifications to the key and value here
            if 's4' in key and (('B' in key or 'P' in key or 'w' in key) and ('weight' not in key)):
                # S4 layer don't need to load these weights
                if_fixed = True
                continue
            new_state_dict[key] = value.contiguous()
        if if_fixed:
            logger.warning("Automatically fixed model state dict errors. It may cause unexpected behavior!")
        return new_state_dict

    def _check_model_outputs(self, batch:dict, outputs:dict) -> None:
        '''
        Perform necessary checks on model's outputs
        '''
        # check if the data type is dict
        if type(outputs) is not dict:
            logger.exception(f"Expect model's forward function to return dict. Current output's data type is {type(outputs)}.", stack_info=True)
            exit(1)

        if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
            # check if outputs' true is the the same as input dataset's y
            if "true" in outputs.keys() and not torch.equal(batch["y"], outputs["true"]):
                logger.warning(f"Model's outputs['true'] is not equal to input's batch['y']. Please confirm that you are not using input's batch['y'] as ground truth. This is expected in some models such as diffusion.")
        elif self.configs.task_name in ["classification"]:
            if "true_class" in outputs.keys():
                # check if outputs' true_class is the the same as input dataset's y_class
                if not torch.equal(batch["y_class"], outputs["true_class"]):
                    logger.warning(f"Model's outputs['true_class'] is not equal to input's batch['y_class']. Please confirm that you are not using input's batch['y_class'] as ground truth.")

    def _merge_gathered_dicts(self, dicts: list[dict]) -> dict:
        '''
        manually merge list of dictionary gathered when testing
        accelerate.gather_for_metrics may have unexpected behavior, thus merge manually instead
        '''
        merged_dict = {}
        keys_not_returned = []
        for d in dicts:
            for key, tensor in d.items():
                if type(tensor).__name__ != "Tensor":
                    # skip value that is not PyTorch Tensor
                    if key not in keys_not_returned:
                        keys_not_returned.append(key)
                        logger.warning(f"{key=} will not be gathered for metric calculation in test, since its value has data type '{type(tensor).__name__}', which is not 'Tensor'")
                    continue
                if key in merged_dict:
                    merged_dict[key] = torch.cat((merged_dict[key], tensor.detach().cpu()), dim=0)
                else:
                    merged_dict[key] = tensor.detach().cpu()
        return merged_dict

    def vali(
        self, 
        model_train: Module, 
        vali_loader: DataLoader, 
        criterion: Module, 
        current_epoch: int,
        train_stage: int
    ) -> np.ndarray:
        total_loss = []
        model_train.eval()
        with torch.no_grad():
            with tqdm(total=len(vali_loader), leave=False, desc="Validating") as it:
                batch: dict[str, Tensor] # type hints
                for i, batch in enumerate(vali_loader):
                    # warn if the size does not match
                    if batch[next(iter(batch))].shape[0] != self.configs.batch_size and current_epoch == 0:
                        logger.warning(f"Exp_Main.vali(): Batch No.{i} out of [0~{len(vali_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                    if "y_mask" in batch.keys():
                        if torch.sum(batch["y_mask"]).item() == 0:
                            if current_epoch == 0:
                                logger.warning(f"Exp_Main.vali(): Batch No.{i} out of [0~{len(vali_loader) - 1}] has no evaluation point (inferred from y_mask), thus skipping")
                            continue
                    if not self.configs.use_multi_gpu:
                        batch = {k: v.to(self.device) for k, v in batch.items()}

                    use_revin = self.configs.revin and self.configs.task_name != "classification"
                    model_batch = self._revin_norm_batch(batch) if use_revin else batch

                    # some model's forward function return different values in "train", "val", "test", they can use `exp_stage` as argument to distinguish
                    outputs: dict[str, Tensor] = model_train(
                        **model_batch,
                        exp_stage="val",
                        train_stage=train_stage,
                        current_epoch=current_epoch
                    )

                    if use_revin:
                        outputs = self._revin_denorm_outputs(outputs, batch)

                    # Simplex projection: clip negatives to 0 then L1-normalise
                    # to sum 1, before the loss.
                    outputs = self._simplex_project_outputs(outputs)

                    loss: Tensor = criterion(
                        **outputs,
                        exp_stage="val",
                        train_stage=train_stage,
                        current_epoch=current_epoch,
                        model=model_train
                    )["loss"]
                    total_loss.append(loss.item())

                    if accelerator.is_main_process:
                        # update only in main process
                        it.update()
                        it.set_postfix(loss=f"{loss.item():.2e}")
        total_loss = np.average(total_loss)
        model_train.train()
        return total_loss

    def train(self) -> None:
        logger.info('>>>>>>> training start <<<<<<<')
        path = self.configs.storage_path()
        if (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
            import wandb

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        # model initialized after dataset to obtain possible dynamic information from dataset (e.g., seq_len_max_irr)
        model_train = self._build_model()

        model_optim = self._select_optimizer(model_train)
        lr_scheduler = self._select_lr_scheduler(model_optim)
        criterion = self._select_criterion()

        if not self.configs.sweep:
            train_loader, vali_loader, model_train, model_optim = accelerator.prepare(
                train_loader, vali_loader, model_train, model_optim
            )
            accelerator.register_for_checkpointing(model_optim)
        else:
            model_train, model_optim = accelerator.prepare(
                model_train, model_optim
            )

        # Save initial states
        initial_optimizer_state = model_optim.state_dict()
        initial_scheduler_state = lr_scheduler.state_dict()

        if not self.configs.use_multi_gpu:
            model_train = model_train.to(self.device)

        if_nan_loss = False # break nested loop without using for...else...
        for train_stage in range(1, self.configs.n_train_stages + 1):
            early_stopping = EarlyStopping(patience=self.configs.patience, verbose=True)
            logger.info(f"Train stage {train_stage}/{self.configs.n_train_stages} starts.")
            for epoch in tqdm(range(self.configs.train_epochs), desc="Epochs"):
                train_loss = []
                model_train.train()
                with tqdm(total=len(train_loader), leave=False, desc="Training") as it:
                    batch: dict[str, Tensor] # type hints
                    for i, batch in enumerate(train_loader):
                        # warn if the size does not match
                        if batch[next(iter(batch))].shape[0] != self.configs.batch_size and epoch == 0:
                            logger.warning(f"Exp_Main.train(): Batch No.{i} out of [0~{len(train_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                        if "y_mask" in batch.keys():
                            if torch.sum(batch["y_mask"]).item() == 0:
                                if epoch == 0:
                                    logger.warning(f"Exp_Main.train(): Batch No.{i} out of [0~{len(train_loader) - 1}] has no evaluation point (inferred from y_mask), thus skipping")
                                continue
                        model_optim.zero_grad()
                        if not self.configs.use_multi_gpu:
                            batch = {k: v.to(self.device) for k, v in batch.items()}

                        use_revin = self.configs.revin and self.configs.task_name != "classification"
                        model_batch = self._revin_norm_batch(batch) if use_revin else batch

                        outputs: dict[str, Tensor] = model_train(
                            **model_batch,
                            exp_stage="train",
                            train_stage=train_stage,
                            current_epoch=epoch
                        )

                        # check model's outputs only in the first iteration
                        if i == 0 and epoch == 0:
                            self._check_model_outputs(batch, outputs)

                        if use_revin:
                            outputs = self._revin_denorm_outputs(outputs, batch)

                        # Simplex projection: clip negatives to 0 then L1-normalise
                        # to sum 1, before the loss.
                        outputs = self._simplex_project_outputs(outputs)

                        loss: Tensor = criterion(
                            **outputs,
                            exp_stage="train",
                            train_stage=train_stage,
                            current_epoch=epoch,
                            model=model_train
                        )["loss"]

                        # check loss
                        if torch.any(torch.isnan(loss)):
                            logger.exception("Loss is nan! Training interruptted!")
                            for key, value in outputs.items():
                                if key == "loss":
                                    continue
                                elif type(value).__name__ == "Tensor" and torch.any(torch.isnan(value)):
                                    logger.error(f"Nan value found in model's output tensor '{key}' of shape {value.shape}: {value}")
                            logger.warning("Hint: possible cause for nan loss: 1. large learning rate; 2. sqrt(0); 3. ReLU->LeakyReLU")
                            if_nan_loss = True
                            break

                        train_loss.append(loss.item())

                        if accelerator.is_main_process:
                            # update progress bar only in main process
                            it.update()
                            it.set_postfix(loss=f"{loss.item():.2e}")

                        if self.configs.sweep:
                            loss.backward(retain_graph=self.configs.retain_graph)
                        else:
                            accelerator.backward(loss, retain_graph=self.configs.retain_graph)
                        if self.configs.task_name == "classification":
                            clip_grad_norm_(model_train.parameters(), max_norm=4.0)
                        model_optim.step()

                if if_nan_loss:
                    accelerator.set_trigger()
                    if accelerator.check_trigger():
                        accelerator.wait_for_everyone()
                        break
                # DEBUG: state saving is disabled to minimize disk write time
                # save the state of optimizer
                # if not self.configs.sweep:
                #     accelerator.save_state(safe_serialization=False)

                # validation
                if epoch % self.configs.val_interval == 0:
                    vali_loss = self.vali(
                        model_train=model_train, 
                        vali_loader=vali_loader, 
                        criterion=criterion, 
                        current_epoch=epoch,
                        train_stage=train_stage
                    )
                    early_stopping(vali_loss, model_train, path)
                    if (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
                        wandb.log({
                            "loss_train": np.mean(train_loss),
                            "loss_val": vali_loss,
                            "loss_val_best": -early_stopping.best_score
                        })
                    if early_stopping.early_stop:
                        logger.info("Early stopping")
                        accelerator.set_trigger()
                elif (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
                    wandb.log({
                        "loss_train": np.mean(train_loss),
                    })

                lr_scheduler.step()
                logger.debug(f'Updating learning rate to {lr_scheduler.get_last_lr()[0]:.6e}')
                if accelerator.check_trigger():
                    accelerator.wait_for_everyone()
                    break

            # Reset optimizer, scheduler
            model_optim.load_state_dict(initial_optimizer_state)
            lr_scheduler.load_state_dict(initial_scheduler_state)


    def test(self) -> None:
        logger.info('>>>>>>> testing start <<<<<<<')

        # convert task_name to task_key for storage folder naming
        task_key_mapping = {
            "short_term_forecast": "forecasting",
            "long_term_forecast": "forecasting",
        }
        if self.configs.test_flop:
            self.configs.batch_size = 1
            logger.debug("batch_size automatically overwritten to 1.")
            test_params_flop(
                model=self._build_model().to(self.device), 
                x_shape=(self.configs.seq_len,self.configs.enc_in),
                model_id=self.configs.model_id,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name
            )
            exit(0)

        if self.configs.test_train_time:
            self.configs.batch_size = 32
            logger.debug("batch_size automatically overwritten to 32.")
            train_data, train_loader = self._get_data(flag='train')
            test_train_time(
                model=self._build_model().to(self.device), 
                dataloader=train_loader,
                criterion=self._select_criterion(),
                model_id=self.configs.model_id,
                dataset_name=self.configs.dataset_name,
                gpu=self.configs.gpu_id,
                seq_len=self.configs.seq_len,
                pred_len=self.configs.pred_len,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name,
                retain_graph=self.configs.retain_graph
            )
            exit(0)

        if self.configs.test_gpu_memory:
            self.configs.batch_size = 32
            logger.debug("batch_size automatically overwritten to 32.")
            train_data, train_loader = self._get_data(flag='train')
            batch = next(iter(train_loader))
            batch = {k: v.to(self.device) for k, v in batch.items()}
            model = self._build_model().to(self.device).train()
            test_gpu_memory(
                model=model,
                batch=batch,
                model_id=self.configs.model_id,
                dataset_name=self.configs.dataset_name,
                gpu=self.configs.gpu_id,
                seq_len=self.configs.seq_len,
                pred_len=self.configs.pred_len,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name
            )
            exit(0)

        if self.configs.test_dataset_statistics:
            _, data_loader = self._get_data(flag='test_all')
            n_observations_raw = 0
            n_observations_all = 0
            logger.info(f"""Testing Dataset '{self.configs.dataset_name}':
            - seq_len={self.configs.seq_len}
            - pred_len={self.configs.pred_len}
            - batch_size={self.configs.batch_size}
            - collate_fn='{self.configs.collate_fn}'""")
            logger.warning("Make sure seq_len and pred_len are correctly set.")
            for batch in tqdm(data_loader):
                n_observations_raw += np.sum(batch["x_mask"].detach().cpu().numpy())
                n_observations_raw += np.sum(batch["y_mask"].detach().cpu().numpy())
                n_observations_all += np.sum(np.ones_like(batch["x_mask"].detach().cpu().numpy()))
                n_observations_all += np.sum(np.ones_like(batch["y_mask"].detach().cpu().numpy()))

            logger.info(f"No. observations (raw): {n_observations_raw}")
            logger.info(f"No. observations (all): {n_observations_all}")
            exit(0)

        # test_all will test the model on all available sets (train, val, test). Needs to be supported by the dataset
        flag = "test_all" if self.configs.test_all else "test"
        test_data, test_loader = self._get_data(flag=flag)

        # find model checkpoint path
        checkpoint_location: Path = None
        actual_itrs = 1
        if self.configs.checkpoints_test is None:
            # by default, if checkpoints_test is not given, it tries to load the latest corresponding checkpoint
            checkpoint_location = self.configs.storage_path(with_subfolder=False, with_iter=False)
            try:
                # If subfolder_train is already set and the directory exists, use it directly.
                # This handles sweep mode (subfolder = hyperparam string) and post-training test.
                if self.configs.subfolder_train and (checkpoint_location / self.configs.subfolder_train).exists():
                    checkpoint_location = checkpoint_location / self.configs.subfolder_train
                else:
                    # Fall back to finding the latest folder by timestamp
                    child_folders = [(entry.name, entry) for entry in checkpoint_location.iterdir() if entry.is_dir()]
                    if len(child_folders) == 0:
                        logger.exception(f"No folder under '{checkpoint_location}' matches the model_id '{self.configs.model_id}'.", stack_info=True)
                        logger.exception(f"Tips: Failed to infer the latest checkpoint folder. Please manually provide the checkpoints_test argument pointing to the folder of checkpoint file")
                        exit(1)
                    latest_folder: str = sorted(child_folders, key=lambda item: datetime.datetime.strptime(item[0], "%Y_%m%d_%H%M"))[-1][1].name
                    checkpoint_location = checkpoint_location / latest_folder
                    self.configs.subfolder_train = latest_folder
                actual_itrs = len([entry.name for entry in checkpoint_location.iterdir() if entry.is_dir()])
            except Exception as e:
                logger.exception(f"{e}", stack_info=True)
                logger.exception(f"Tips: Failed to infer the latest checkpoint folder. Please manually provide the checkpoints_test argument pointing to the folder of checkpoint file")
                exit(1)

        # test on all iters' checkpoints
        for itr_i in range(actual_itrs):
            if self.configs.checkpoints_test is None:
                checkpoint_location_itr = checkpoint_location / f"iter{itr_i}"
            else:
                checkpoint_location_itr = Path(self.configs.checkpoints_test)

            model_test = self._build_model().eval()
            # load model checkpoint if load_checkpoints_test
            if self.configs.load_checkpoints_test:
                checkpoint_file = checkpoint_location_itr / "pytorch_model.bin"
                if checkpoint_file.exists():
                    try: 
                        # model state dict cannot be modified after accelerator.prepare
                        original_state_dict = self._get_state_dict(checkpoint_file)
                        load_result = model_test.load_state_dict(original_state_dict, strict=False)
                        if load_result.missing_keys or load_result.unexpected_keys:
                            logger.warning(f"""The following keys in checkpoint are not correctly loaded:
                            {load_result.missing_keys=}
                            {load_result.unexpected_keys=}

                            Results may be incorrect!
                            """)
                    except Exception as e:
                        logger.exception(f"{e}", stack_info=True)
                        logger.exception(f"Failed to load checkpoint file at {checkpoint_file}. Skipping it...")
                        continue
                else:
                    try:
                        # when weights are large (>10GB), they will be saved in several files
                        load_checkpoint_in_model(model_test, checkpoint_location_itr)
                    except Exception as e:
                        logger.exception(f"{e}", stack_info=True)
                        logger.exception(f"Failed to load checkpoint file at {checkpoint_file}. Skipping it...")
                        continue

            model_test, test_loader = accelerator.prepare(model_test, test_loader)
            if not self.configs.use_multi_gpu:
                model_test = model_test.to(self.device)

            # create folder for test results
            if self.configs.permute_feature_test_input:
                permute_prefix = "eval_col_permuted_"
            elif self.configs.permute_test_input:
                permute_prefix = "eval_permuted_"
            elif self.configs.randomize_test_input:
                permute_prefix = "eval_randomized_"
            else:
                permute_prefix = "eval_"
            # softmax head removed and simplex projection is unconditional; the
            # tag keeps its shape so existing result parsers still match.
            config_tag = f'loss{self.configs.loss}_softmax0_simplexproj1'
            subfolder_eval = f'{permute_prefix}{config_tag}_{datetime.datetime.now().strftime("%Y_%m%d_%H%M")}'
            folder_path = checkpoint_location_itr / subfolder_eval
            folder_path.mkdir(exist_ok=True)
            logger.info(f"Testing results will be saved under {folder_path}")

            # dictionary holding input and output data
            array_dict: dict[str, list[np.ndarray] | np.ndarray] = {}
            if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
                input_tensor_names = ["x", "y", "x_mask", "y_mask", "sample_ID"]
                output_tensor_names = ["pred"]
            elif self.configs.task_name in ["classification"]:
                input_tensor_names = ["x", "y_class", "x_mask", "y_mask", "sample_ID"]
                output_tensor_names = ["pred_class"]
            else:
                raise NotImplementedError()

            for tensor_name in input_tensor_names + output_tensor_names:
                array_dict[tensor_name] = []

            # try to recover from cache saved by save_cache_arrays, if any
            cache_folder = checkpoint_location_itr / "cache"
            n_cache_batches = 0
            if cache_folder.exists():
                logger.warning(f"Trying to recover the testing process using cache files in {cache_folder}")
                for tensor_name in output_tensor_names:
                    cache_file_path = cache_folder / f"output_{tensor_name}.npy"
                    if cache_file_path.exists():
                        cache_array = np.load(cache_file_path)
                        n_cache_samples = cache_array.shape[0]
                        # overwrite init content with cache
                        array_dict[tensor_name] = [cache_array[i:i + self.configs.batch_size] for i in range(0, n_cache_samples, self.configs.batch_size)] # ndarray -> list[ndarray]
                    else:
                        logger.error(f"Cache file for {tensor_name} not found. You may encounter unexpected error if proceed!")
                n_cache_batches = len(array_dict[tensor_name])

            
            with torch.no_grad():
                batch: dict[str, Tensor] # type hints
                for i, batch in tqdm(enumerate(test_loader), total=len(test_loader), leave=False, desc="Testing"):
                    if n_cache_batches > 0:
                        # recovering from cache. append input batch and skip it, such that model don't have to inference again.
                        batch_all: list[dict] = accelerator.gather_for_metrics([batch])
                        batch_all: dict = self._merge_gathered_dicts(batch_all)
                        for tensor_name in input_tensor_names:
                            if tensor_name in batch_all.keys():
                                array_dict[tensor_name].append(batch_all[tensor_name].detach().cpu().numpy())
                        n_cache_batches -= 1
                        continue
                    # warn if the size does not match
                    if batch[next(iter(batch))].shape[0] != self.configs.batch_size:
                        logger.warning(f"Exp_Main.test(): Batch No.{i} out of [0~{len(test_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                        # continue
                    if not self.configs.use_multi_gpu:
                        batch = {k: v.to(self.device) for k, v in batch.items()}

                    use_revin = self.configs.revin and self.configs.task_name != "classification"
                    model_batch = self._revin_norm_batch(batch) if use_revin else batch

                    outputs: dict[str, Tensor] = model_test(
                        **model_batch,
                        exp_stage="test"
                    )

                    if use_revin:
                        outputs = self._revin_denorm_outputs(outputs, batch)

                    # Simplex projection: clip negatives to 0 then L1-normalise
                    # to sum 1, before the metrics.
                    outputs = self._simplex_project_outputs(outputs)

                    # check model's outputs only in the first iteration
                    if i == 0 and itr_i == 0:
                        self._check_model_outputs(batch, outputs)

                    batch_all: list[dict] = accelerator.gather_for_metrics([batch])
                    batch_all: dict = self._merge_gathered_dicts(batch_all)
                    outputs_all: list[dict] = accelerator.gather_for_metrics([outputs])
                    outputs_all: dict = self._merge_gathered_dicts(outputs_all)

                    for tensor_name in input_tensor_names:
                        if tensor_name in batch_all.keys():
                            array_dict[tensor_name].append(batch_all[tensor_name].detach().cpu().numpy())
                    for tensor_name in output_tensor_names:
                        if tensor_name in outputs_all.keys():
                            array_dict[tensor_name].append(outputs_all[tensor_name].detach().cpu().numpy())

                    if self.configs.save_cache_arrays:
                        # save intermediate model outputs, to enable recovery from interruption
                        cache_folder.mkdir(exist_ok=True)
                        for tensor_name in output_tensor_names:
                            if len(array_dict[tensor_name]) > 0:
                                np.save(
                                    cache_folder / f"output_{tensor_name}.npy",
                                    np.concatenate(array_dict[tensor_name], axis=0)
                                )
                        logger.debug(f"Model outputs saved into cache folder {cache_folder}")

            for tensor_name in input_tensor_names + output_tensor_names:
                if len(array_dict[tensor_name]) > 0:
                    array_dict[tensor_name] = np.concatenate(array_dict[tensor_name], axis=0)
                else:
                    array_dict[tensor_name] = None # reset to default value for metric calculation

            metrics = None
            if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
                metrics = metric(**array_dict)
                if (self.configs.wandb and accelerator.is_main_process and self.configs.is_training) or self.configs.sweep:
                    import wandb
                    wandb.log({
                        "loss_test": np.mean(metrics["MSE"]),
                    })
            elif self.configs.task_name in ["classification"]:
                metrics = metric_classification(
                    **array_dict,
                    n_classes=self.configs.n_classes
                )
                if (self.configs.wandb and accelerator.is_main_process and self.configs.is_training) or self.configs.sweep:
                    import wandb
                    wandb.log({
                        "loss_test": np.mean(metrics["Accuracy"]),
                    })

            
            if metrics is not None:
                # convert to float before saving to json
                for key, value in metrics.items():
                    if isinstance(value, np.float32):
                        metrics[key] = float(value)
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, np.float32):
                                metrics[key] = [float(v) for v in value]
                                break
                logger.info("Metrics:\n%s", json.dumps(metrics, indent=4)) # log result in a readable way
                with open(folder_path / "metric.json", "w") as f:
                    json.dump(metrics, f, indent=2)

            if self.configs.save_arrays:
                for tensor_name in input_tensor_names:
                    if array_dict[tensor_name] is not None:
                        np.save(folder_path / f"input_{tensor_name}.npy", array_dict[tensor_name])
                for tensor_name in output_tensor_names:
                    if array_dict[tensor_name] is not None:
                        np.save(folder_path / f"output_{tensor_name}.npy", array_dict[tensor_name])

            # Save train and val predictions for full-trajectory plotting
            if self.configs.save_arrays and getattr(self.configs, 'save_split_arrays', 0):
                for split_flag in ['train', 'val']:
                    # Force drop_last=False so small val sets (< batch_size) are not silently dropped
                    _orig_drop_last = self.configs.train_val_loader_drop_last
                    self.configs.train_val_loader_drop_last = 0
                    _, split_loader = self._get_data(flag=split_flag)
                    self.configs.train_val_loader_drop_last = _orig_drop_last
                    split_pred_list, split_y_list, split_id_list, split_mask_list = [], [], [], []
                    with torch.no_grad():
                        for batch in tqdm(split_loader, leave=False, desc=f"Collecting {split_flag} preds"):
                            if not self.configs.use_multi_gpu:
                                batch = {k: v.to(self.device) for k, v in batch.items()}
                            use_revin = self.configs.revin and self.configs.task_name != "classification"
                            model_batch = self._revin_norm_batch(batch) if use_revin else batch
                            out = model_test(exp_stage="test", **model_batch)
                            if use_revin and "pred" in out:
                                out["pred"] = self.revin_layer(out["pred"], "denorm")
                            # Simplex projection (mirrors the test path).
                            out = self._simplex_project_outputs(out)
                            split_pred_list.append(out["pred"].detach().cpu().numpy())
                            if "y" in batch:
                                split_y_list.append(batch["y"].detach().cpu().numpy())
                            if "sample_ID" in batch:
                                split_id_list.append(batch["sample_ID"].detach().cpu().numpy())
                            if "x_mask" in batch:
                                split_mask_list.append(batch["x_mask"].detach().cpu().numpy())

                    split_pred = np.concatenate(split_pred_list, axis=0)
                    split_y    = np.concatenate(split_y_list,    axis=0) if split_y_list else None
                    np.save(folder_path / f"output_pred_{split_flag}.npy", split_pred)
                    if split_y is not None:
                        np.save(folder_path / f"input_y_{split_flag}.npy", split_y)
                    if split_id_list:
                        np.save(folder_path / f"input_sample_ID_{split_flag}.npy",
                                np.concatenate(split_id_list, axis=0))
                    if split_mask_list:
                        np.save(folder_path / f"input_x_mask_{split_flag}.npy",
                                np.concatenate(split_mask_list, axis=0))
                    logger.info(f"Saved {split_flag} predictions ({split_pred.shape}) to {folder_path}")

            # Figure generation disabled for the simplex-fix reruns: plotting is pure
            # overhead here and can be regenerated from the saved arrays afterwards.
            # if self.configs.save_arrays and accelerator.is_main_process:
            #     try:
            #         from visualize_feature_abundance import visualize as _visualize_feature_abundance
            #         _visualize_feature_abundance(str(folder_path))
            #     except Exception as e:
            #         logger.warning(f"Feature abundance visualization failed: {e}")
