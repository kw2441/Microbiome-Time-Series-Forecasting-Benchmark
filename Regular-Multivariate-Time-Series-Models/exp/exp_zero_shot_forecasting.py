from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.simplex import simplex_project_np
from exp._zs_align import required_horizon, gather_targets
from utils.metrics import metric
from utils.losses import masked_mse_loss
import torch
import torch.nn as nn
from torch import optim
import json
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Zero_Shot_Forecast(Exp_Basic):
    def __init__(self, args):
        # Before super(): Exp_Basic.__init__ builds the model, and the wrappers size
        # their forecast by args.zs_horizon. Loading the splits here also lets
        # EastSound convert seq_len from hours to rows before Moirai reads it.
        flags = ['test'] + (['train', 'val'] if getattr(args, 'save_split_arrays', 0) else [])
        args.zs_horizon, self.zs_aligned = required_horizon(args, data_provider, flags)
        super(Exp_Zero_Shot_Forecast, self).__init__(args)

    def _select_outputs(self, outputs, batch):
        """Forecast steps to score: each target's own grid offset when aligned,
        otherwise the last pred_len steps (the pre-2026-09-23 rule)."""
        if self.zs_aligned and len(batch) > 5:
            return gather_targets(outputs, batch[5])
        return outputs[:, -self.args.pred_len:, :]

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        return masked_mse_loss()

    def test(self, setting, test=0):
        base_setting, ii = setting.rsplit('/', 1)
        iter_dir = f'iter{ii}'

        test_data, test_loader = self._get_data(flag='test')

        preds = []
        trues = []
        inputs = []
        folder_path = os.path.join(self.args.storage, base_setting, iter_dir, 'test_results') + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        gt_list = []
        pd_list = []

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                # batch is 5 elements from the microbiome loaders (5th = observed-row mask)
                # and 4 from every stock TSLib loader, so slice rather than unpack.
                batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Replace NaN with 0 in encoder input (no-op for clean datasets).
                # Under --impute none the NaN *is* the signal: Chronos2/Moirai/TiRex
                # each derive an observation mask from isnan, so zeroing it here would
                # silently turn "missing" into "observed zero". run.py restricts that
                # mode to those models.
                if self.args.impute != 'none':
                    batch_x = torch.nan_to_num(batch_x, nan=0.0)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                dec_inp = torch.nan_to_num(dec_inp, nan=0.0)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = self._select_outputs(outputs, batch)
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if getattr(test_data, 'scale', False) and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                inp = batch_x.detach().cpu().numpy()
                if getattr(test_data, 'scale', False) and self.args.inverse:
                    shape = inp.shape
                    inp = test_data.inverse_transform(inp.reshape(shape[0] * shape[1], -1)).reshape(shape)
                inputs.append(inp)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if getattr(test_data, 'scale', False) and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    last_feature_idx = -1
                    gt = np.concatenate((input[0, :, last_feature_idx], true[0, :, last_feature_idx]), axis=0)
                    pd = np.concatenate((input[0, :, last_feature_idx], pred[0, :, last_feature_idx]), axis=0)
                    gt_list.append(gt)
                    pd_list.append(pd)

        # Figure generation disabled for the simplex-fix reruns (see
        # exp_long_term_forecasting.py); regenerate from the saved arrays if needed.
        # if gt_list:
        #     visual(gt_list, pd_list, os.path.join(folder_path, 'all_samples.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = np.concatenate(inputs, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # Simplex projection: clip negatives and L1-normalise to compositional
        # (mirrors exp_long_term_forecasting.py so zero-shot preds match the
        # trained-model scoring; applied before metric() and before save)
        preds = simplex_project_np(preds)

        # result save
        folder_path = os.path.join(self.args.storage, base_setting, iter_dir) + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe, bc, pear, cos = metric(preds, trues)
        print('mse:{}, mae:{}, bray_curtis:{}, pearson:{}, cosine:{}, dtw:{}'.format(mse, mae, bc, pear, cos, dtw))
        f = open("result_zero_shot_forecast.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, bray_curtis:{}, pearson:{}, cosine:{}, dtw:{}'.format(mse, mae, bc, pear, cos, dtw))
        f.write('\n')
        f.write('\n')
        f.close()

        metrics_dict = {'mae': float(mae), 'mse': float(mse), 'rmse': float(rmse),
                        'mape': float(mape), 'mspe': float(mspe), 'bray_curtis': float(bc),
                        'pearson': float(pear), 'cosine': float(cos)}
        with open(folder_path + 'metric.json', 'w') as jf:
            json.dump(metrics_dict, jf, indent=2)
        # Kept out of metric.json so result parsers see no new keys.
        with open(folder_path + 'zs_alignment.json', 'w') as jf:
            json.dump({'zs_align_targets': bool(self.zs_aligned),
                       'zs_horizon': int(self.args.zs_horizon),
                       'pred_len': int(self.args.pred_len)}, jf, indent=2)
        if self.zs_aligned:
            np.save(folder_path + 'target_offsets.npy', test_data.target_offsets)

        if getattr(self.args, 'save_arrays', 1):
            np.save(folder_path + 'output_pred.npy', preds)
            np.save(folder_path + 'input_y.npy', trues)
            np.save(folder_path + 'input_x.npy', inputs)

        # Save train and val predictions for full-trajectory plotting
        if getattr(self.args, 'save_arrays', 1) and getattr(self.args, 'save_split_arrays', 0):
            for split_flag in ['train', 'val']:
                _, split_loader = self._get_data(flag=split_flag)
                split_pred_list, split_y_list = [], []
                self.model.eval()
                with torch.no_grad():
                    for batch in split_loader:
                        # batch is 5 elements from the microbiome loaders (5th = observed-row mask)
                        # and 4 from every stock TSLib loader, so slice rather than unpack.
                        batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                        batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                        batch_x = batch_x.float().to(self.device)
                        batch_y = batch_y.float().to(self.device)
                        batch_x_mark = batch_x_mark.float().to(self.device)
                        batch_y_mark = batch_y_mark.float().to(self.device)
                        # See the corresponding comment in the test loop above.
                        if self.args.impute != 'none':
                            batch_x = torch.nan_to_num(batch_x, nan=0.0)
                        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                        dec_inp = torch.nan_to_num(dec_inp, nan=0.0)
                        out = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        out = self._select_outputs(out, batch).detach().cpu().numpy()
                        split_pred_list.append(out)
                        split_y_list.append(batch_y[:, -self.args.pred_len:, :].detach().cpu().numpy())
                split_pred = np.concatenate(split_pred_list, axis=0)
                split_y = np.concatenate(split_y_list, axis=0)
                split_pred = simplex_project_np(split_pred)
                np.save(folder_path + f'output_pred_{split_flag}.npy', split_pred)
                np.save(folder_path + f'input_y_{split_flag}.npy', split_y)

        return
