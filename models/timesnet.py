from .base import Forecaster, upstream


class TimesNet(Forecaster):
    def build(self, cfg):
        return upstream("TSLib", "TimesNet")(cfg)

    def forecast(self, x, calendar):
        m = self.net
        if self.native:
            return m(x, calendar, None, None)
        # Reuse the upstream forecasting path between normalization and its inverse.
        features = m.enc_embedding(x, calendar)
        features = m.predict_linear(features.transpose(1, 2)).transpose(1, 2)
        for block in m.model:
            features = m.layer_norm(block(features))
        return m.projection(features)[:, -self.h :]
