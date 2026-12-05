from .base import Forecaster, upstream


class RMLP(Forecaster):
    def build(self, cfg):
        cfg.rev = self.native
        return upstream("RTSF", "RMLP")(cfg)

    def forecast(self, x, calendar):
        # The original x += temporal(x) can invalidate tensors saved by MPS autograd.
        m = self.net
        if self.native:
            x = m.rev(x, "norm")
        z = x.transpose(1, 2)
        pred = m.projection(z + m.temporal(z)).transpose(1, 2)
        return m.rev(pred, "denorm") if self.native else pred
