# Adapted from https://github.com/thuml/Time-Series-Library (f56ef6d)
# Core models with stable dependencies
from . import Autoformer, Transformer, TimesNet, Nonstationary_Transformer
from . import DLinear, FEDformer, PatchTST, Crossformer, iTransformer
from . import TSMixer, TimeXer, MicroProphet, MC_prediction

# Optional models - gracefully skip if dependencies are missing
try:
    from . import MambaSimple
except ImportError:
    MambaSimple = None

try:
    from . import Moirai
except ImportError:
    Moirai = None

try:
    from . import TiRex
except ImportError:
    TiRex = None

try:
    from . import TimesFM
except ImportError:
    TimesFM = None

try:
    from . import Chronos2
except ImportError:
    Chronos2 = None

__all__ = [
    'Autoformer', 'Transformer', 'TimesNet', 'Nonstationary_Transformer',
    'DLinear', 'FEDformer', 'PatchTST', 'Crossformer', 'iTransformer',
    'TSMixer', 'TimeXer', 'MicroProphet', 'MC_prediction',
    'MambaSimple', 'Moirai', 'TiRex', 'TimesFM', 'Chronos2'
]
