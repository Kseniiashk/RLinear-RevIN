from .base import Forecaster, upstream


class DLinear(Forecaster):
    def build(self, cfg):
        return upstream("Linear", "DLinear")(cfg)
