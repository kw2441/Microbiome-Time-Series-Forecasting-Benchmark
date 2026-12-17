# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.simplex import simplex_project_np, simplex_project_torch
from layers.StandardNorm import Normalize
from utils.metrics import metric
from utils.losses import masked_mse_loss, bray_curtis_loss
import torch
import torch.nn as nn
from torch import optim
import datetime
import json
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        # Set before super(): _build_model reads it for MC_prediction.
        self.use_mask_revin = bool(getattr(args, 'mask_revin', 0))
        # --mask_revin 1: observed-row statistics, unobserved rows set to the window mean.
        # --mask_revin 2: observed-row statistics only, the --impute value reaches the model.
        self.mask_rezero = int(getattr(args, 'mask_revin', 0)) == 1
        super(Exp_Long_Term_Forecast, self).__init__(args)
        # Parameter-free RevIN applied to every model at the experiment level.
        self.revin_layer = Normalize(args.enc_in, affine=False)
        # After super(), which may rewrite seq_len/label_len (hours -> rows).
        if self.use_mask_revin and args.label_len > args.seq_len:
            raise ValueError(
                f'--mask_revin 1 needs label_len <= seq_len (got {args.label_len} > '
                f'{args.seq_len}). The decoder label half is the tail of the encoder '
                f'window, which is where its observation mask comes from.')

    def _revin_norm(self, x, mask=None):
        """Normalise the encoder window; also return the stats for the decoder.

        Under --mask_revin, statistics use observed steps and unobserved steps become 0.
        """
        if not self.args.revin:
            return x, None, None
        x = self.revin_layer(x, 'norm', mask=(mask if self.use_mask_revin else None),
                             rezero=self.mask_rezero)
        model = getattr(self.model, 'module', self.model)             # DataParallel
        if hasattr(model, 'window_stats'):                            # Nonstationary_Transformer
            model.window_stats = (self.revin_layer.mean, self.revin_layer.stdev)
        return x, self.revin_layer.mean, self.revin_layer.stdev

    def _target_time(self, batch):
        """(B, pred_len) target times from the loader under --target_time 1, else None."""
        if not int(getattr(self.args, 'target_time', 0) or 0):
            return None
        if len(batch) < 6:
            raise ValueError('--target_time 1 needs a microbiome loader (target times as 6th element)')
        return batch[5].float().to(self.device)

    def _call_model(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, tau):
        if tau is None:
            return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, target_time=tau)

    def _revin_denorm(self, x):
        """Invert the normalisation applied by the matching _revin_norm call."""
        return self.revin_layer(x, 'denorm') if self.args.revin else x

    def _revin_norm_dec(self, dec_inp, means, stdev, x_mask=None):
        """Scale dec_inp's label half by the encoder-window statistics.

        The label half is the encoder window's tail, so it takes the tail of x_mask.
        """
        if not self.args.revin or self.args.label_len <= 0:
            return dec_inp
        L = self.args.label_len
        dec_inp[:, :L, :] = (dec_inp[:, :L, :] - means) / stdev
        if self.mask_rezero and x_mask is not None:
            dec_inp[:, :L, :] = dec_inp[:, :L, :] * x_mask[:, -L:, :]
        return dec_inp

    def _build_model(self):
        # Load the training data first: loaders may rewrite args (EastSound hours -> rows).
        train_data, _ = data_provider(self.args, 'train')
        if self.args.model == 'MC_prediction':
            # MC_prediction learns its adjacency at construction, so it needs the series now.
            self.args.mc_graph_train_data = self._mc_graph_series(train_data)
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _mc_graph_series(self, train_data):
        """Rows MC_prediction learns its adjacency from.

        'all': the full series, as the original does; 'train': up to the last training row.
        """
        source = getattr(self.args, 'mc_graph_source', 'train')
        if source in ('', 'none', 'None'):
            return None

        data_x = getattr(train_data, 'data_x', None)
        if data_x is None:
            print('[MC_prediction] train dataset exposes no data_x; '
                  'adjacency falls back to the identity/ones placeholder')
            return None
        data_x = np.asarray(data_x)

        # Under --mask_revin, learn the adjacency from observed rows only, so the graph
        # does not depend on --impute.
        row_mask = getattr(train_data, 'row_mask', None)
        if self.mask_rezero and row_mask is not None:
            data_x = data_x.copy()
            data_x[row_mask[:, 0] == 0] = np.nan
            n_obs = int((row_mask[:, 0] == 1).sum())
            print(f'[MC_prediction] --mask_revin: adjacency will be learned from the '
                  f'{n_obs} observed rows only ({len(data_x) - n_obs} imputed rows blanked)')

        if source == 'all':
            return data_x

        starts = getattr(train_data, 'window_starts', None)
        preds = getattr(train_data, 'pred_indices_per_window', None)
        end = 0
        if starts is not None and len(starts) > 0:
            end = int(np.max(starts)) + self.args.seq_len
            last_targets = [int(p[-1]) + 1 for p in (preds or []) if len(p) > 0]
            if last_targets:
                end = max(end, max(last_targets))
        if end <= 0:
            print('[MC_prediction] could not determine the training row range; '
                  'learning the adjacency on the full series instead')
            return data_x
        print(f'[MC_prediction] learning adjacency on training rows [0, {end}) '
              f'of {len(data_x)}')
        return data_x[:end]

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        loss_name = getattr(self.args, 'loss', 'MSE').lower()
        if loss_name == 'bray_curtis':
            return bray_curtis_loss
        return masked_mse_loss()
 

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(vali_loader):
                # Microbiome loaders yield 5 elements (5th = row mask), stock loaders 4.
                batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                tau = self._target_time(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Experiment-level RevIN; the window is already dense (--impute).
                batch_x, means, stdev = self._revin_norm(batch_x, batch_x_mask)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                dec_inp = self._revin_norm_dec(dec_inp, means, stdev, batch_x_mask)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                else:
                    outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                outputs = self._revin_denorm(outputs)
                outputs = outputs[:, :, f_dim:]
                outputs = simplex_project_torch(outputs)
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                loss = criterion(pred, true)

                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        base_setting, ii = setting.rsplit('/', 1)
        iter_dir = f'iter{ii}'

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.storage, base_setting, iter_dir)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, batch in enumerate(train_loader):
                # Microbiome loaders yield 5 elements (5th = row mask), stock loaders 4.
                batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                tau = self._target_time(batch)
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Experiment-level RevIN; the window is already dense (--impute).
                batch_x, means, stdev = self._revin_norm(batch_x, batch_x_mask)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                dec_inp = self._revin_norm_dec(dec_inp, means, stdev, batch_x_mask)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, :]
                        outputs = self._revin_denorm(outputs)
                        outputs = outputs[:, :, f_dim:]
                        outputs = simplex_project_torch(outputs)
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, :]
                    outputs = self._revin_denorm(outputs)
                    outputs = outputs[:, :, f_dim:]
                    outputs = simplex_project_torch(outputs)
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        base_setting, ii = setting.rsplit('/', 1)
        iter_dir = f'iter{ii}'

        # Eval subfolder tag (PyOmniTS convention); format kept for existing parsers.
        eval_ts = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        eval_dir = f"eval_loss{self.args.loss}_softmax0_simplexproj1_{eval_ts}"
        folder_path = os.path.join(self.args.storage, base_setting, iter_dir, eval_dir) + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(self.args.storage, base_setting, iter_dir, 'checkpoint.pth')))

        preds = []
        trues = []
        inputs = []

        gt_list = []
        pd_list = []

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                # Microbiome loaders yield 5 elements (5th = row mask), stock loaders 4.
                batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                tau = self._target_time(batch)
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # Experiment-level RevIN; the window is already dense (--impute).
                batch_x, means, stdev = self._revin_norm(batch_x, batch_x_mask)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                dec_inp = self._revin_norm_dec(dec_inp, means, stdev, batch_x_mask)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                else:
                    outputs = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                outputs = self._revin_denorm(outputs)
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

                    # DEBUG: Print data ranges to understand what's being visualized
                    if i == 0:
                        print(f"DEBUG - Visualization data check:")
                        print(f"  use_clr: {getattr(test_data, 'use_clr', 'not set')}")
                        print(f"  scale: {getattr(test_data, 'scale', False)}")
                        print(f"  inverse: {self.args.inverse}")
                        print(f"  input range: [{input.min():.6f}, {input.max():.6f}]")
                        print(f"  true range: [{true.min():.6f}, {true.max():.6f}]")
                        print(f"  pred range: [{pred.min():.6f}, {pred.max():.6f}]")
                        print(f"  input[0,:,{last_feature_idx}]: {input[0, :, last_feature_idx]}")
                        print(f"  true[0,:,{last_feature_idx}]: {true[0, :, last_feature_idx]}")

                    gt = np.concatenate((input[0, :, last_feature_idx], true[0, :, last_feature_idx]), axis=0)
                    pd = np.concatenate((input[0, :, last_feature_idx], pred[0, :, last_feature_idx]), axis=0)
                    gt_list.append(gt)
                    pd_list.append(pd)

        # Figure generation disabled; regenerate from the saved arrays if needed.

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = np.concatenate(inputs, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # Simplex projection: every reported prediction lies on the simplex.
        preds = simplex_project_np(preds)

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
        f = open("result_long_term_forecast.txt", 'a')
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
        if getattr(self.args, 'save_arrays', 1):
            np.save(folder_path + 'output_pred.npy', preds)
            np.save(folder_path + 'input_y.npy', trues)
            np.save(folder_path + 'input_x.npy', inputs)

        # Save train and val predictions for full-trajectory plotting
        if getattr(self.args, 'save_arrays', 1) and getattr(self.args, 'save_split_arrays', 0):
            # Test border1, for placing predictions in absolute time.
            np.save(folder_path + 'border1_test.npy', np.array([getattr(test_data, 'border1', 0)]))
            for split_flag in ['train', 'val']:
                split_data, split_loader = self._get_data(flag=split_flag)
                split_pred_list, split_y_list = [], []
                self.model.eval()
                with torch.no_grad():
                    for batch in split_loader:
                        # Microbiome loaders yield 5 elements (5th = row mask), stock loaders 4.
                        batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
                        batch_x_mask = batch[4].float().to(self.device) if len(batch) > 4 else None
                        tau = self._target_time(batch)
                        batch_x = batch_x.float().to(self.device)
                        batch_y = batch_y.float().to(self.device)
                        batch_x_mark = batch_x_mark.float().to(self.device)
                        batch_y_mark = batch_y_mark.float().to(self.device)
                        batch_x, means, stdev = self._revin_norm(batch_x, batch_x_mask)
                        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                        dec_inp = self._revin_norm_dec(dec_inp, means, stdev, batch_x_mask)
                        out = self._call_model(batch_x, batch_x_mark, dec_inp, batch_y_mark, tau)
                        out = out[:, -self.args.pred_len:, :]
                        out = self._revin_denorm(out)
                        out = out.detach().cpu().numpy()
                        split_pred_list.append(out)
                        split_y_list.append(batch_y[:, -self.args.pred_len:, :].detach().cpu().numpy())
                split_pred = np.concatenate(split_pred_list, axis=0)
                split_y = np.concatenate(split_y_list, axis=0)
                split_pred = simplex_project_np(split_pred)
                np.save(folder_path + f'output_pred_{split_flag}.npy', split_pred)
                np.save(folder_path + f'input_y_{split_flag}.npy', split_y)
                np.save(folder_path + f'border1_{split_flag}.npy', np.array([getattr(split_data, 'border1', 0)]))

        # Figure generation disabled; run visualize_feature_abundance.py on the saved arrays.

        return
