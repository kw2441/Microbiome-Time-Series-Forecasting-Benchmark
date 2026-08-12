# Code from: https://github.com/Ladbaby/PyOmniTS
import datetime
import importlib
import pprint
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from exp.exp_main import Exp_Main
from utils.configs import get_configs
from utils.ExpConfigs import ExpConfigs
from utils.globals import accelerator, logger


class ExperimentRunner:
    """
    Invoke Exp_Main with automatic batch size reduction.
    Core functions:
    1. run_training(): train + val + test (when --is_training 1)
    2. run_test_only(): test (when --is_training 0)
    3. run_sweep(): To be invoked by SweepManager.run_sweep() (when --sweep 1)
    """
    
    def __init__(self, configs: ExpConfigs, hyperparameters_sweep: dict = None):
        self.configs = configs
        self.hyperparameters_sweep = hyperparameters_sweep
        self.exp = None
    
    def _setup_random_seeds(self, iteration: int):
        """Set random seeds for reproducibility."""
        seed = 2024 + iteration
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    def _create_output_path(self) -> Path:
        """Create and return the output path for checkpoints."""
        path = self.configs.storage_path()
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def _save_configs(self, path: Path):
        """
        Save training configuration to YAML file under the training directory.
        Note: YAML will also be updated under 'configs/' folder, which is done by get_configs() in utils/configs.py
        """
        with open(path / "configs.yaml", 'w', encoding='utf-8') as f:
            yaml.dump(asdict(self.configs), f, default_flow_style=False)
    
    def _init_wandb(self, path: Path | None):
        """
        Major logics:
        1. Initialize Weights & Biases tracking if enabled.
        2. Overwrite self.configs with hyperparameter settings when --sweep 1.
        3. In sweep mode, also set configs.subfolder_train from hyperparam values
           (call this before _create_output_path() so the path reflects the config).
        """
        if self.configs.wandb and accelerator.is_main_process:
            import wandb
            wandb.init(
                project="YOUR_PROJECT_NAME",
                config={
                    "model_name": self.configs.model_name,
                    "model_id": self.configs.model_id,
                    "dataset_name": self.configs.dataset_name,
                    "seq_len": self.configs.seq_len,
                    "pred_len": self.configs.pred_len,
                    "learning_rate": self.configs.learning_rate,
                    "batch_size": self.configs.batch_size
                },
                dir=path
            )

            # Overwrite hyperparameters when sweeping
            if self.configs.sweep:
                assert self.hyperparameters_sweep is not None, \
                    "Please provide 'hyperparameters_sweep' when using --sweep 1."
                for attr_name in self.hyperparameters_sweep.keys():
                    setattr(self.configs, attr_name, getattr(wandb.config, attr_name))
                # Name the storage folder after the chosen hyperparameter values
                self.configs.subfolder_train = "_".join(
                    f"{k}{getattr(self.configs, k)}"
                    for k in self.hyperparameters_sweep.keys()
                )
    
    def _run_with_batch_reduction(self, func, operation_name: str):
        """
        Execute a function with automatic batch size reduction on CUDA OOM.
        
        Args:
            func: Function to execute (should be train or test method)
            operation_name: Name of the operation (for logging)
        """
        original_batch_size = self.configs.batch_size
        
        if self.configs.use_gpu:
            torch.cuda.set_per_process_memory_fraction(0.95) # avoid speed slowdown caused by UVM
        while self.configs.batch_size >= 1:
            try:
                if self.configs.use_gpu and self.configs.batch_size == 1:
                    torch.cuda.set_per_process_memory_fraction(1.0) # allow using UVM only when batch size is 1
                return func()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                # Check if it's a CUDA OOM-related error
                is_oom = isinstance(e, torch.cuda.OutOfMemoryError)
                is_cublas_oom = isinstance(e, RuntimeError) and (
                    "CUBLAS_STATUS_ALLOC_FAILED" in str(e) or
                    "CUDA out of memory" in str(e)
                )
                
                if not (is_oom or is_cublas_oom):
                    # Not an OOM error, re-raise it
                    raise
                elif is_cublas_oom:
                    logger.warning(f"PyOmniTS has regarded the following error as CUDA OOM error: {e}")
                
                torch.cuda.empty_cache()
                
                if self.configs.batch_size == 1:
                    logger.exception(
                        f"CUDA OOM error during {operation_name} even with batch_size=1. "
                        f"Operation aborted."
                    )
                    exit(1)
                
                if not (self.configs.test_gpu_memory or self.configs.test_train_time):
                    new_batch_size = max(1, self.configs.batch_size // 2)
                    logger.error(
                        f"CUDA OOM error during {operation_name}! "
                        f"Reducing batch_size from {self.configs.batch_size} to {new_batch_size}"
                    )
                    self.configs.batch_size = new_batch_size
                else:
                    logger.exception(f"Test failed due to CUDA OOM error.")
                    exit(1)
        
        # Restore original batch size for subsequent operations
        self.configs.batch_size = original_batch_size
    
    def train(self) -> Exp_Main:
        """
        Train the model with automatic batch size reduction.
        Major logics:
        1. Invoke Exp_Main.train() once, which also calls Exp_Main.vali()
        In sweep mode, wandb is initialized first so hyperparameter values are
        available to name the storage folder before the path is created.
        """
        if self.configs.sweep:
            self._init_wandb(path=None)  # applies wandb.config and sets subfolder_train
            path = self._create_output_path()
        else:
            path = self._create_output_path()
            self._init_wandb(path)
        logger.info(f"Training iter{self.configs.itr_i} save to: {path}")

        self._save_configs(path)
        accelerator.project_configuration.set_directories(project_dir=path)
        
        self.exp = Exp_Main(self.configs)
        self._run_with_batch_reduction(self.exp.train, "training")
        return self.exp
    
    def test(self):
        """
        Test the model with automatic batch size reduction.
        Major logics:
        1. Invoke Exp_Main.test() once.
        """
        if self.exp is None:
            self.exp = Exp_Main(self.configs)
        
        if not self.configs.load_checkpoints_test:
            # for no-training cases like pretrained model
            self.configs.subfolder_train = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
            path = self._create_output_path()
            self._save_configs(path)
        self._run_with_batch_reduction(self.exp.test, "testing")
        torch.cuda.empty_cache()
    
    def run_sweep(self):
        """
        Run hyperparameter sweep.
        1. Force overwrite some configs.
        2. Invoke self.train() & self.test() once.
        Note: subfolder_train is set by _init_wandb() from hyperparam values, not a timestamp.
        """
        logger.info('>>>>>>> sweeping start <<<<<<<')

        self.configs.wandb = 1
        self.configs.itr = 1
        self.configs.itr_i = 0

        logger.debug('wandb=1: Weight & Bias logging is automatically enabled')
        logger.debug('itr=1: training iteration is automatically overwritten to 1')
        
        self._setup_random_seeds(0)
        self.train()
        self.test()
    
    def run_training(self):
        """
        Major logics:
        1. Run self.train() for 'configs.itr' times using different random seeds.
        2. Invoke self.test() once.
        """
        if not self.configs.subfolder_train:
            self.configs.subfolder_train = datetime.datetime.now().strftime("%Y_%m%d_%H%M")

        for i in range(self.configs.itr):
            self.configs.itr_i = i
            self._setup_random_seeds(i)
            self.train()
            torch.cuda.empty_cache()
        
        self.test()
    
    def run_test_only(self):
        """Run testing only."""
        self.test()


class SweepManager:
    """
    Major logics:
    1. Discover hyperparameters to be searched.
    2. SweepManager.run_sweep() -> ExperimentRunner.run_sweep()
    """
    
    def __init__(self, configs: ExpConfigs):
        self.configs = configs
        self.hyperparameters_sweep = {}
    
    def discover_hyperparameters(self) -> dict:
        """
        Discover which hyperparameters the model accesses, and get their search spaces from utils/ExpConfigs.py
        """
        from utils.ExpConfigs import ExpConfigsTracker
        
        configs_tracker = ExpConfigsTracker(self.configs)
        model_module = importlib.import_module("models." + self.configs.model_name)
        model = model_module.Model(configs_tracker)
        del model
        
        accessed_configs = configs_tracker.get_accessed_attributes()
        max_count = 1
        
        for accessed_config in accessed_configs:
            try:
                ref_values = self.configs.get_sweep_values(accessed_config)
                if ref_values and isinstance(ref_values, list):
                    self.hyperparameters_sweep[accessed_config] = {"values": ref_values}
                    max_count *= len(ref_values)
            except Exception:
                continue
        
        if not self.hyperparameters_sweep:
            logger.error("No hyperparameter to be searched, stopping now..")
            logger.debug(f"{self.configs.model_name} access these attributes in ExpConfigs:")
            configs_tracker.print_access_report()
            logger.debug(
                "Possible reasons: (1) The model does not access any hyperparameters; "
                "(2) The accessed hyperparameters have not set their metadata properly. "
                "Check the ExpConfigs class. Example: "
                "d_model: int = field(metadata={'sweep': [32, 64, 128, 256]})"
            )
            exit(0)
        
        return self.hyperparameters_sweep, max_count
    
    def create_sweep(self) -> str:
        """Create and return sweep ID."""
        hyperparameters, max_count = self.discover_hyperparameters()
        
        sweep_method = "grid" if max_count <= 16 else "bayes"
        max_count = min(max_count, 16)
        
        logger.info(
            f"{len(hyperparameters)} hyperparameters and {max_count} runs "
            f'using "{sweep_method}" as the sweep method:\n'
            f"{pprint.pformat(hyperparameters)}"
        )
        
        import wandb
        sweep_configuration = {
            "method": sweep_method,
            "metric": {"goal": "minimize", "name": "loss_val_best"},
            "parameters": hyperparameters
        }
        
        temp_file_path = Path("storage/tmp.txt")
        temp_file_path.parent.mkdir(parents=True, exist_ok=True)

        if accelerator.is_main_process:
            sweep_id = wandb.sweep(
                sweep=sweep_configuration, 
                project="YOUR_PROJECT_NAME"
            )
            temp_file_path.write_text(sweep_id, encoding="utf-8")

        accelerator.wait_for_everyone()

        sweep_id = temp_file_path.read_text(encoding="utf-8").strip()
        
        return sweep_id, max_count
    
    def _run_best_config(self, sweep_id: str, original_itr: int):
        """
        After sweep completes, find the best run via wandb API, apply its
        hyperparameters to configs, then run full multi-iteration training.
        """
        import wandb

        logger.info("Sweep complete. Querying wandb for best hyperparameter config...")
        api = wandb.Api()
        sweep = api.sweep(f"YOUR_PROJECT_NAME/{sweep_id}")

        valid_runs = [r for r in sweep.runs if "loss_val_best" in r.summary]
        if not valid_runs:
            logger.error("No completed sweep runs with 'loss_val_best' found. Skipping multi-iteration training.")
            return

        best_run = min(valid_runs, key=lambda r: r.summary["loss_val_best"])
        logger.info(f"Best sweep run: {best_run.id}, loss_val_best={best_run.summary['loss_val_best']:.6f}")

        for attr_name in self.hyperparameters_sweep.keys():
            if attr_name in best_run.config:
                setattr(self.configs, attr_name, best_run.config[attr_name])
                logger.info(f"  Best {attr_name} = {best_run.config[attr_name]}")

        self.configs.sweep = 0
        self.configs.is_training = 1
        self.configs.itr = original_itr
        self.configs.subfolder_train = "best_" + "_".join(
            f"{k}{getattr(self.configs, k)}"
            for k in self.hyperparameters_sweep.keys()
        )

        logger.info(f"Running {self.configs.itr} iteration(s) with best hyperparameters...")
        main(self.configs)

    def run_sweep(self):
        """
        Execute the hyperparameter sweep.
        Major logics:
        1. self.create_sweep() -> self.discover_hyperparameters()
        2. wandb.agent() -> ExperimentRunner.run_sweep()
        3. _run_best_config() -> multi-iteration training with best hyperparameters
        """
        sweep_id, max_count = self.create_sweep()
        original_itr = self.configs.itr

        def sweep_main():
            runner = ExperimentRunner(self.configs, self.hyperparameters_sweep)
            runner.run_sweep()

        import wandb
        wandb.agent(
            sweep_id,
            function=sweep_main,
            project="YOUR_PROJECT_NAME",
            count=max_count
        )

        self._run_best_config(sweep_id, original_itr)


def main(configs: ExpConfigs, hyperparameters_sweep: dict = None):
    """
    Major logics:
    ├── --is_training 1 -> ExperimentRunner.run_training(): train+val+test
    └── otherwise -> ExperimentRunner.run_test_only(): test
    """
    runner = ExperimentRunner(configs, hyperparameters_sweep)
    
    if configs.is_training:
        runner.run_training()
    else:
        runner.run_test_only()


if __name__ == "__main__":
    '''
    Major logics:
    ├── --sweep 1 -> SweepManager().run_sweep(): search hyperparameters
    └── otherwise -> main(): train/val/test
    '''
    configs: ExpConfigs = get_configs()
    
    try:
        if not configs.sweep:
            main(configs=configs)
        else:
            sweep_manager = SweepManager(configs)
            sweep_manager.run_sweep()
    
    except KeyboardInterrupt:
        if accelerator.is_main_process:
            print("\nProcess interrupted...")
    
    except Exception as e:
        if accelerator.is_main_process:
            logger.exception(f"{e}", stack_info=True)
            exit(1)