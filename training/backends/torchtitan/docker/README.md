# torchtitan image

Two builds, on the node, with BuildKit attached to the cluster's containerd so the image lands where kubelet
pulls from (`k8s.io` namespace, no registry; `scripts/node_install_buildkit.sh` installs BuildKit once per node):

```bash
# 1. TorchTitan's CI image, by its own script, in a checkout of pytorch/torchtitan at tag v0.4.0.
#    The script calls `docker build`; with nerdctl, put a `docker` on PATH that runs `sudo nerdctl -n k8s.io`
#    and drops `--shm-size`, which nerdctl's build does not take.
(cd torchtitan/.ci/docker && ./build.sh torchtitan-ubuntu-22.04-clang12 -t torchtitan-ci:v0.4.0)
# 2. this directory's Dockerfile over it
sudo nerdctl -n k8s.io build --build-arg CI_IMAGE=torchtitan-ci:v0.4.0 -t torchtitan:v0.4.0 training/backends/torchtitan/docker
```

`scripts/deploy_tinkercloud.sh --profile torchtitan` uses `torchtitan:v0.4.0` (IfNotPresent: no pull); `IMAGE=`
names another build. The image's default user is `ci-user`; the profile runs the container as root.
