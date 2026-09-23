import argparse
import os
import datetime
import torch
import torch.backends
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_zero_shot_forecasting import Exp_Zero_Shot_Forecast
from utils.print_args import print_args
import random
import numpy as np


def main(args, Exp):
    fix_seed_list = range(2024, 2024 + args.itr)

    # Some loaders rewrite args.seq_len on their first construction to convert the
    # CLI value into row counts (Dataset_EastSound: hours -> rows, i.e. //4) and
    # guard against re-converting. build_setting must therefore pin the values the
    # run was launched with: reading args.seq_len per iteration puts iter0 under
    # e.g. 12_3/ and iters 1..N-1 under 3_3/, so only iter0 is picked up by
    # analyze_results.py -- and for seq_len=48 the mutated 12_* path collides with
    # a genuine 12_* run.
    launch_seq_len = args.seq_len
    launch_pred_len = args.pred_len

    def build_setting(subfolder, ii):
        # Clean nested storage layout, mirroring Irregular-Multivariate-Time-Series-Models:
        #   storage/{data}/{model_id}/{seq_len}_{pred_len}/{timestamp}/iter{ii}
        # The redundant {model_name}/flattened-hyperparam folder name was removed
        # (model_id already identifies model+dataset+variant); {timestamp} keeps
        # re-runs from overwriting. exp_*.py split off the trailing /{ii}.
        return '{}/{}/{}_{}/{}/{}'.format(
            args.data,
            args.model_id,
            launch_seq_len,
            launch_pred_len,
            subfolder,
            ii)

    def train_with_auto_batch_reduction(setting):
        """
        Create Exp and run training, automatically reducing batch size on CUDA OOM errors.
        """
        while args.batch_size >= 1:
            try:
                exp = Exp(args)
                exp.train(setting)
                return exp
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if args.batch_size == 1:
                    print("CUDA OOM error even with batch_size=1. Training aborted.")
                    exit(1)
                new_batch_size = max(1, args.batch_size // 2)
                print(f"CUDA OOM error! Reducing batch_size from {args.batch_size} to {new_batch_size} and retrying...")
                args.batch_size = new_batch_size

    def start_exp_train(subfolder, ii):
        random.seed(fix_seed_list[ii])
        torch.manual_seed(fix_seed_list[ii])
        np.random.seed(fix_seed_list[ii])
        setting = build_setting(subfolder, ii)
        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp = train_with_auto_batch_reduction(setting)
        return exp, setting

    def empty_cache():
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()

    if args.is_training:
        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        for ii in range(args.itr):
            exp, setting = start_exp_train(subfolder, ii)
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            empty_cache()
    else:
        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        for ii in range(args.itr):
            random.seed(fix_seed_list[ii])
            torch.manual_seed(fix_seed_list[ii])
            np.random.seed(fix_seed_list[ii])
            setting = build_setting(subfolder, ii)
            exp = Exp(args)
            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting, test=1)
            empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--storage', type=str, default='./storage/', help='location of model checkpoints')
    parser.add_argument('--use_clr', type=int, default=1, help='use Centered Log-Ratio transformation for microbiome data; True 1 False 0')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--impute', type=str, default='forward_fill',
                        choices=['forward_fill', 'backward_fill', 'zero_fill', 'mean_fill', 'none'],
                        help='how NaN rows in the micro datasets are filled, in data space, '
                             'before the model sees them; this is the only place missingness is handled. '
                             'mean_fill is window-local: each unobserved row of an input window is filled '
                             'with the mean of that window\'s observed rows, so the fill value changes '
                             'from window to window; the other three are decided once per series. '
                             'none performs NO fill: input windows keep their NaN so that models with '
                             'native missing-data handling (Chronos2, Moirai, TiRex all build an '
                             'isnan-derived observation mask) see the real missingness pattern instead '
                             'of an imputed value. Forecast targets are unaffected -- they are drawn '
                             'from observed rows only -- so metrics stay comparable across fills. '
                             'Only valid for zero_shot_forecast; see run.py validation below')
    parser.add_argument('--revin', type=int, default=1,
                        help='canonical RevIN (layers/StandardNorm.Normalize) at experiment level, '
                             'applied identically to every model; 0=off 1=on')
    parser.add_argument('--mask_revin', type=int, default=0,
                        help='mask-aware RevIN: take the window statistics from OBSERVED '
                             'timesteps only, and force unobserved timesteps to 0 in normalised '
                             'space (== mean-fill in data space), so the --impute fill value '
                             'never reaches the model. Requires --revin 1 and a microbiome '
                             'dataset; 0=off 1=on. Additive: --revin 1 alone is unchanged.')
    parser.add_argument('--save_arrays', type=int, default=1, help='save pred/true/input npy arrays after testing; True 1 False 0')
    parser.add_argument('--save_split_arrays', type=int, default=0, help='also save train/val split predictions after testing; True 1 False 0')
    parser.add_argument('--purge_split', type=int, default=0,
                        help='microbiome loaders: drop training windows whose targets reach the '
                             'first test target, so no observation is both a training target and a '
                             'test target (data_provider/micro_loader.py::compute_route_b_windows). '
                             'Test and validation windows are unchanged. 0=off 1=on.')
    parser.add_argument('--zs_align_targets', type=int, default=1,
                        help='zero_shot_forecast on the microbiome loaders: forecast out to the grid '
                             'offset of the furthest target and score each target at its own offset, '
                             'rather than scoring grid step k against the k-th next observation. '
                             'Route B targets are observations, so on a sparse grid (limony, 93%% '
                             'missing) step k and target k can be weeks apart. 1=on (default), '
                             '0=the pre-2026-09-23 behaviour.')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # MC_prediction (graph-based dilated TCN) params
    parser.add_argument('--kernel_size', type=int, default=3, help='MC_prediction: dilated conv kernel size')
    parser.add_argument('--n_layers', type=int, default=2, help='MC_prediction: dilated layers per block')
    parser.add_argument('--mc_gcn_order', type=int, default=1, help='MC_prediction: graph-conv hop order')
    parser.add_argument('--mc_cluster_mode', type=str, default=None,
                        help="MC_prediction: 'abund' for abundance clustering; None for joint/individual")
    parser.add_argument('--n_per_group', type=int, default=5,
                        help='MC_prediction: taxa per cluster when mc_cluster_mode=abund')
    parser.add_argument('--mc_graph_matrix_path', type=str, default=None,
                        help='MC_prediction: path to (V×V) .npy adjacency for joint mode (else identity)')
    parser.add_argument('--mc_use_timestamps', type=int, default=0,
                        help='MC_prediction: append first x_mark channel as a 2nd input channel; True 1 False 0')
    parser.add_argument('--mc_graph_source', type=str, default='train',
                        choices=['train', 'all', 'none'],
                        help="MC_prediction: series the graphical-lasso adjacency is learned from. "
                             "'train' (default) = training rows only, leakage-free; "
                             "'all' = full series, reproducing the original's find_best_graph; "
                             "'none' = identity (joint) / ones (abund) placeholder")

    # optimization
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    args = parser.parse_args()

    if args.mask_revin:
        # Only the microbiome loaders emit an observation mask (micro_loader.row_mask).
        _MASK_AWARE_DATA = {'EastSound', 'SPOT', 'Limony', 'MovingQiita',
                            'MC_Microbiome', 'Chrismas'}
        if not args.revin:
            parser.error('--mask_revin 1 requires --revin 1. Masked RevIN is a variant of '
                         'RevIN, not a replacement: with --revin 0 there is no normalised '
                         'space to re-zero the unobserved steps into. Refusing rather than '
                         'implying --revin 1, so the model_id cannot claim something the '
                         'run did not do.')
        if args.task_name != 'long_term_forecast':
            parser.error(f'--mask_revin 1 is only implemented for '
                         f'--task_name long_term_forecast (got {args.task_name!r}).')
        if args.data not in _MASK_AWARE_DATA:
            parser.error(f'--mask_revin 1 needs a loader that emits an observation mask; '
                         f'--data {args.data} does not. Supported: '
                         f'{sorted(_MASK_AWARE_DATA)}')

    if args.impute == 'none':
        # Models that handle raw NaN themselves, so it is signal rather than poison.
        # Chronos2/TiRex derive an isnan observation mask and feed it to the model;
        # Moirai (v2) flags observed steps and fills with CausalMeanImputation;
        # TimesFM 2.5 applies strip_leading_nans + linear_interpolation. The last two
        # are imputation-based rather than mask-based -- still the model's own
        # missing-data policy, which is what this arm compares against ours.
        _NATIVE_NAN_MODELS = {'Chronos2', 'Moirai', 'TiRex', 'TimesFM'}
        if args.task_name != 'zero_shot_forecast':
            parser.error(f'--impute none is only valid for --task_name '
                         f'zero_shot_forecast (got {args.task_name!r}). The trained path '
                         f'runs RevIN, whose masked reductions propagate NaN '
                         f'(NaN * 0 == NaN), so an unfilled window would surface as a '
                         f'NaN loss hours into the job.')
        if args.model not in _NATIVE_NAN_MODELS:
            parser.error(f'--impute none requires a model that handles NaN natively; '
                         f'{args.model} does not. Supported: '
                         f'{sorted(_NATIVE_NAN_MODELS)}. Sundial builds its patch mask as '
                         f'torch.ones_like(x) without checking isnan, and TimeMoE embeds '
                         f'each step through a plain Linear -- both would propagate NaN '
                         f'into the network and return NaN forecasts.')

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    elif args.task_name == 'zero_shot_forecast':
        Exp = Exp_Zero_Shot_Forecast
    else:
        Exp = Exp_Long_Term_Forecast

    try:
        main(args, Exp)
    except KeyboardInterrupt:
        print("\nProcess interrupted...")
    except Exception as e:
        raise
