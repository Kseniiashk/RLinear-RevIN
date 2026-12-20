from .dlinear import DLinear
from .patchtst import PatchTST
from .rlinear import RLinear
from .rmlp import RMLP
from .timesnet import TimesNet

MODELS = {cls.__name__: cls for cls in (RLinear, RMLP, DLinear, PatchTST, TimesNet)}
