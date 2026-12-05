from .base import Forecaster, upstream


class PatchTST(Forecaster):
    def build(self, cfg):
        cfg.revin = self.native
        return upstream("PatchTST/PatchTST_supervised", "PatchTST")(cfg)
