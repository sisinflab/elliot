from elliot.namespace.common import BaseConfig
from elliot.utils.folder import path_joiner


class OutputConfig(BaseConfig):
    """Output configuration: the folders an experiment writes to. Relative paths are
    resolved from the configuration file, and `{0}` is replaced with the dataset name.

    Attributes:
        recs (str): Recommendation lists (`meta.save_recs`). Defaults to
            `../results/{0}/recs`.
        weights (str): Model weights (`meta.save_weights`, `meta.save_pretrained`).
            Defaults to `../results/{0}/weights`.
        performance (str): Results and reports. Defaults to `../results/{0}/performance`.
    """

    recs: str = path_joiner("..", "results", "{0}", "recs")
    weights: str = path_joiner("..", "results", "{0}", "weights")
    performance: str = path_joiner("..", "results", "{0}", "performance")
