# Deploy and run a recipe

`scripts/deploy_tinkercloud.sh` deploys the server, the Tinker SDK and tinker-cookbook to one target. `--profile`
picks the backend and its base image (default `nemo_rl`); the script's header lists each profile's image, GPUs and
targets.

## 1. Deploy

```bash
# Onto a Kubernetes GPU cluster
HF_TOKEN_FILE=~/.hf_token ./scripts/deploy_tinkercloud.sh --source git --target k8s

# Onto a docker GPU box
HF_TOKEN_FILE=~/.hf_token ./scripts/deploy_tinkercloud.sh --source git --target docker

# As a Slurm job (pyxis + enroot) on a cluster described by a cluster file
SLURM_CLUSTER=~/my-cluster.yaml HF_TOKEN_FILE=~/.hf_token ./scripts/deploy_tinkercloud.sh --source git --target slurm

# Onto an Apple Silicon Mac over ssh (the MLX backend; no container, no Ray)
MAC_HOST=my-mac ./scripts/deploy_tinkercloud.sh --source git --profile mlx --target mac

# Redeploy code + restart the server on an existing pod, container or job
./scripts/deploy_tinkercloud.sh --source git --code-only
```

The server itself is `python -m training [--backend miles|nemo_rl|...]`; the deploy script runs it
behind a Ray head. Its settings: [configuration.md](configuration.md). It needs the state server (Valkey), which the
deploy starts beside it with `scripts/lib/state_server.sh`: data and unix socket in the target's `/data/state` (on a Mac
`MAC_DIR/data/state`). A redeploy and `scripts/pod_rotate_server.sh` leave it running, and restart it only when another
version of Valkey is installed; its data stays. The first release that keeps the
sessions here starts with none: restart every engine with the gateway, or the models of the old sessions keep their GPU
memory. An engine and a gateway of different releases do not work together: `save_weights_and_get_sampling_client` fails
or returns a sampler the gateway does not know, so an upgrade restarts both.
It holds at most 1 GiB and refuses a write past that. Two state servers
on one directory destroy the data. On Slurm the directory is in `data_dir`, which nodes may share: the deploy refuses a
`POD` that has a job, and of two deploys of one `POD` started together the second's job waits for the first's to end;
its deploy gives up after 10 minutes. A job's state server ends with the job. A Linux target must be x86_64: Valkey and the client package have no Linux arm64 build.

Common knobs:

| Var | Meaning |
|---|---|
| `HF_TOKEN_FILE` | Local file with the HuggingFace token (required on first deploy) |
| `API_KEY_FILE` | Local file with the server's API key: one line without whitespace (a comma list gives several keys; a client sends one of them). Unset, the target keeps the key it has; a target with none runs on the public `tml-dev-key`. The key lives under the target's `/data`: a target recreated on an empty `/data` needs `API_KEY_FILE` again. Also read by `scripts/pod_rotate_server.sh` |
| `GPUS` | GPUs to request / declare to Ray (the profile's default: 4 for `nemo_rl`) |
| `IMAGE` | Base image (the profile's default: `nvcr.io/nvidia/nemo-rl:v0.8.0` for `nemo_rl`, whose first deploy installs the NeMo RL fork's packages over the image's) |
| `TINKER_CLOUD_REF`, `RL_REF`, `TINKER_GMI_REF`, `COOKBOOK_REF` | Pinned git refs, default `main`, for `RL_REF` `001-dual-backend-support` (`*_REPO` to override URLs) |
| `KUBECONFIG`, `NS`, `POD`, `NODE` | k8s target placement: kubeconfig path, namespace, pod name, node name. `KUBECONFIG` and `NS` are required, and `DEFAULT_NODE` is the node when `NODE` is unset: each from the env, or from the site file `TINKERCLOUD_SITE` (default `~/.config/tinkercloud/site.env`, shell assignments, kept out of the repository), which may also set `TUNNEL_HINT`, the command the scripts name when the API server refuses the connection. Every pod script reads them the same way (`scripts/lib/cluster.sh`) |
| `SLURM_CLUSTER` | slurm target: the cluster file (YAML). Required keys `login` (the command that hands a script to a POSIX shell on a login node, e.g. `ssh login1`), `data_dir` (must exist on the compute nodes), `squash_dir` (the image cache), `time_limit` (quoted); optional `partition`, `account`, `hf_cache_dir`, `registry_credentials` (an enroot netrc; absent, the user's own enroot config on the node). Reading it needs `python3` with PyYAML on this machine. The job takes its node whole and is named `POD`; `scripts/lib/slurm.sh` holds the details |
| `MAC_HOST`, `MAC_DIR` | mac target: the Mac's ssh host, and the directory there that holds the code, the uv venv, the data and `server.log` (default `tinkercloud`, under the ssh user's home). The Mac needs `uv`, `python3` and `valkey` (`brew install valkey`). The server listens on `127.0.0.1:8000` of the Mac with the public `tml-dev-key`; `API_KEY_FILE` is refused. Every deploy stops the server it started (`server.pid` there names it), replaces the code and starts it again; one that fails in between leaves none running; a deploy is refused while another process answers on the port; `scripts/lib/mac.sh` holds the details |
| `CONTAINER`, `DATA_DIR`, `DOCKER` | docker target: container name, host data dir mounted at `/data`, docker command, which docker's arguments follow (`DOCKER="sudo docker"`). If your shell lacks the docker group, run the whole deploy under `sg`: `sg docker -c "./scripts/deploy_tinkercloud.sh --target docker"` |

k8s note: `GPUS` must fit the node's *unallocated* `nvidia.com/gpu` (idle pods
still hold their allocation), or kubelet rejects the pod.

miles note: the backend loads a base model from `$HF_HOME/<name>` and its Megatron checkpoint from
`$HF_HOME/<name>_torch_dist` beside it. The deploy makes neither; make both in the target before the first
`create_model`, and again after a target is recreated on an empty `/data`. For `Qwen/Qwen2.5-0.5B`:

```bash
export HF_HOME=/data/.cache/huggingface HF_TOKEN=$(cat /tmp/hf_token.txt)
M=$HF_HOME/Qwen2.5-0.5B
ln -sfn "$(python3 -c 'from huggingface_hub import snapshot_download as d; print(d("Qwen/Qwen2.5-0.5B"))')" $M
cd /root/miles && source scripts/models/qwen2.5-0.5B.sh   # sets MODEL_ARGS; one file per model
PYTHONPATH=/root/Megatron-LM torchrun --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint $M --save ${M}_torch_dist
```

Only the API port checks a key: the vLLM servers behind it answer whoever reaches them, so the network has to keep
others off the remaining ports.

- **k8s:** the deploy applies a NetworkPolicy that admits other pods on the API port alone. It holds only where the
  cluster's CNI enforces NetworkPolicy. The deploy ends with `scripts/pod_ports_check.sh <pod>`, which tries the ports
  from another tinkercloud pod of the namespace and warns when one answers, or when there is no pod to ask from.
- **docker:** only the API port is published, which keeps other machines off. The box itself and containers on the same
  docker network still reach the others.
- **slurm:** the container shares its node's network and nothing closes a port. Run it only where everyone who can
  reach the compute nodes may use the server.

## 2. Run a recipe

```bash
# a target deployed with API_KEY_FILE: TINKER_API_KEY=$(cut -d, -f1 /data/tinkercloud_api_key) instead
# docker target (k8s: same command via kubectl -n <namespace> exec <pod> -- bash -c '...')
docker exec -d tinkercloud-nemorl bash -c '
export TINKER_API_KEY=tml-dev-key TINKER_BASE_URL=http://localhost:8000
python -m tinker_cookbook.recipes.math_rl.train \
  model_name=meta-llama/Llama-3.2-1B \
  group_size=16 \
  groups_per_batch=8 \
  learning_rate=1e-4 \
  loss_fn=importance_sampling \
  log_path=/data/trajectories/math_rl
'
```

`loss_fn` is set because the recipe's default, `stable_reinforce`, is
[not served](../release/README.md#training).

Which recipes have run on which backend: [release/README.md](../release/README.md#recipes).
