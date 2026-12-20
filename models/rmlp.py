from .base import upstream
from .rlinear import RLinear


class RMLP(RLinear):
    def build(self, cfg):
        cfg.rev = self.native
        return upstream("RTSF", "RMLP")(cfg)

    def forecast(self, x, calendar):
        # Upstream adds its residual in-place. Preserve overlapping window views.
        return super().forecast(x.clone(), calendar)
