# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
import os
import torch
from models import Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
    PatchTST, Crossformer, iTransformer, TSMixer, MambaSimple, TimeXer, Moirai, TiRex, \
    TimesFM, Chronos2, MicroProphet, MC_prediction


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'FEDformer': FEDformer,
            'PatchTST': PatchTST,
            'Crossformer': Crossformer,
            'iTransformer': iTransformer,
            'MambaSimple': MambaSimple,
            'TSMixer': TSMixer,
            'TimeXer': TimeXer,
            'Moirai': Moirai,
            'TiRex': TiRex,
            'TimesFM': TimesFM,
            'Chronos2': Chronos2,
            'MicroProphet': MicroProphet,
            'MC_prediction': MC_prediction,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda' and torch.cuda.is_available():
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
