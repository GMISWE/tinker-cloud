# Find experiment checkpoints

SDK 0.39's experimental `RestClient.search_checkpoints()` finds saved checkpoints by exact `user_metadata`, checkpoint
type and base model. It returns the same checkpoint shape as the lists, including the stored base model. Set
`TINKER_BASE_URL` and `TINKER_API_KEY` to your server first:

```python
import os
import tinker
from tinker.types import CheckpointSearchRequest

rest = tinker.RestClient(
    base_url=os.environ["TINKER_BASE_URL"],
    api_key=os.environ["TINKER_API_KEY"],
)
query = CheckpointSearchRequest(
    user_metadata={"experiment": "nightly"},
    checkpoint_type="training",
    limit=50,
)
while True:
    page = rest.search_checkpoints(query).result()
    for checkpoint in page.checkpoints:
        print(checkpoint.tinker_path, checkpoint.base_model)
    if page.next_cursor is None:
        break
    query = query.model_copy(update={"cursor": page.next_cursor})
```

## What matches

- Every metadata pair must match exactly.
- `base_models=["org/model-a", "org/model-b"]` matches either model. An empty list matches none.
- `project_ids=None` searches every project. `project_ids=["default"]` searches that project. An empty list names no
  project, so it matches none. An unknown project is rejected by name.
- Types are `training`, `sampler` and `external`.

## Paging

Page sizes are 1 to 200, default 50. Results are newest first. A cursor breaks ties across runs and checkpoint
kinds. Pass `next_cursor` back unchanged. This is keyset paging, not a snapshot: a newer checkpoint inserted between
pages does not repeat checkpoints already seen.

## What it searches

Search uses the same persistent-record set as the lists. A checkpoint's `status` still reports pending, completed or
failed. Loads still enforce completion and expiry. Owners and projects follow the same single-owner policy as
session search (`urn:tinkercloud:owner:local`, project `default`). A run's base model is read once per run. A size
is the one measured when the save completed. Lists and search answer while an engine is down, and 503 while the state
server is.
