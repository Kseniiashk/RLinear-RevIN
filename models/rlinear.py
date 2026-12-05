from .base import Forecaster, upstream


class RLinear(Forecaster):
    def build(self, cfg):
        cfg.rev = self.native
        return upstream("RTSF", "RLinear")(cfg)

    def forecast(self, x, calendar):
        # RTSF computes an unused loss internally. Never pass real test targets.
        return self.net(x, x.new_zeros(x.size(0), self.h, 7))[0]
