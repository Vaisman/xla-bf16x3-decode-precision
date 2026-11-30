#!/usr/bin/env bash
# Build jax-cuda12-pjrt 0.12.1 against XLA 97b8433b3ed8 + #52822, on the GPU VM.
set -euxo pipefail
# usage: bash build_plugin_with_fix.sh PATH/TO/pr52822-on-97b8433.patch   (needs sudo for bazelisk/clang)
PATCH="$(realpath "${1:?patch file}")"
cd ~
XLA_REV=97b8433b3ed82b78b742f751d2c7f510e5d78d25
die() { echo "ERROR: $*" >&2; exit 1; }
[ -d jax ] || git clone -q --depth 1 --branch jax-v0.12.1 https://github.com/jax-ml/jax.git
# an existing ~/jax must be exactly jax-v0.12.1 and clean
[ "$(git -C jax rev-parse HEAD)" = "$(git -C jax rev-parse 'jax-v0.12.1^{commit}' 2>/dev/null)" ] \
  || die "~/jax is not at tag jax-v0.12.1; remove it or check it out"
[ -z "$(git -C jax status --porcelain --untracked-files=no)" ] || die "~/jax has local changes"
if [ ! -d xla-fix ]; then
  mkdir xla-fix && cd xla-fix && git init -q && git remote add origin https://github.com/openxla/xla.git
  git fetch -q --depth 1 origin 97b8433b3ed82b78b742f751d2c7f510e5d78d25 && git checkout -q FETCH_HEAD
  git apply "$PATCH" && git -c user.name=x -c user.email=x@x commit -qam "PR52822" && cd ~
fi
command -v bazelisk >/dev/null || { curl -sSL -o /tmp/bazelisk https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64 && chmod +x /tmp/bazelisk && sudo -n mv /tmp/bazelisk /usr/local/bin/bazelisk && sudo -n ln -sf /usr/local/bin/bazelisk /usr/local/bin/bazel; }
# an existing ~/xla-fix must be XLA_REV plus exactly the patch, with no other changes
[ "$(git -C xla-fix rev-parse HEAD^)" = "$XLA_REV" ] || die "~/xla-fix is not $XLA_REV + one commit; remove it"
expected_tree=$(cd xla-fix && export GIT_INDEX_FILE="$(mktemp)" && git read-tree "$XLA_REV" \
  && git apply --cached "$PATCH" && git write-tree; rm -f "$GIT_INDEX_FILE")
[ "$(git -C xla-fix rev-parse 'HEAD^{tree}')" = "$expected_tree" ] \
  || die "~/xla-fix HEAD is not exactly $XLA_REV + the patch; remove it"
[ -z "$(git -C xla-fix status --porcelain --untracked-files=no)" ] || die "~/xla-fix has local changes"
{ command -v clang && command -v ld.lld; } >/dev/null || sudo -n apt-get install -y -qq clang lld >/dev/null
{ command -v clang && command -v ld.lld; } >/dev/null || die "clang and lld are required"
cd ~/jax
python3 build/build.py build --wheels=jax-cuda-pjrt --local_xla_path="$HOME/xla-fix" \
  --build_cuda_with_clang --cuda_version=12.9.1 --cuda_compute_capabilities=sm_90 --bazel_options=--jobs=16 --bazel_options=--copt=-Wno-unused-command-line-argument --bazel_options=--host_copt=-Wno-unused-command-line-argument \
  --output_path="$HOME/wheels-fix"
ls -la ~/wheels-fix
