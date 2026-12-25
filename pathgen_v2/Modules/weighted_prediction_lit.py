"""Independent weighted-head experiment reusing the established trainer behavior."""

from .prediction_lit import PredictionLit
from Models.weighted_prediction import WeightedLogitClassifier


class WeightedPredictionLit(PredictionLit):
    def __init__(
        self,
        generator_config,
        baseline=False,
        lr=1e-3,
        generator_sha="",
        training_source="synthetic",
        synthetic_cache_sha="",
        fusion_mode="weighted_logits",
    ):
        if (
            baseline
            or training_source != "synthetic"
            or fusion_mode != "weighted_logits"
        ):
            raise ValueError("Weighted logits require full synthetic-fusion training.")
        super().__init__(
            generator_config,
            baseline,
            lr,
            generator_sha,
            training_source,
            synthetic_cache_sha,
        )
        self.head = WeightedLogitClassifier()
        self.save_hyperparameters(
            dict(
                generator_config=generator_config,
                baseline=baseline,
                lr=lr,
                generator_sha=generator_sha,
                training_source=training_source,
                synthetic_cache_sha=synthetic_cache_sha,
                fusion_mode=fusion_mode,
            )
        )
