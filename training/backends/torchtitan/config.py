"""TorchTitan backend settings: every TORCHTITAN_* variable the backend reads. Both are the server's:
a model holds its training GPUs for its whole life, so no request may set them. Neither has a default;
a server started without them fails at startup."""
from pydantic import Field

from ...env_config import EnvConfig

BACKEND = "torchtitan"


class TorchtitanConfig(EnvConfig):
    train_gpus: int = Field(ge=1, description="FSDP ranks (one GPU each) of every model")
    pass_tokens: int = Field(ge=1, description="most tokens one rank takes in one pass; a request that "
                                                "needs more on a rank is refused")

    ENV = {"train_gpus": "TORCHTITAN_TRAIN_GPUS", "pass_tokens": "TORCHTITAN_PASS_TOKENS"}
