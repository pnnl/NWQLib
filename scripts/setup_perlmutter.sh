#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/setup_perlmutter.sh PREFIX TARGET
Install NWQLib with Qiskit and build one NWQ-Sim runner in an existing Perlmutter allocation.
TARGET: cpu-sv | mpi-sv | cpu-dm | nvgpu-sv | nvgpu-dm | nvgpu-mpi-sv
Use a dedicated installation directory on a shared filesystem. Repeat with another target to add it.
Python: PREFIX/env/bin/python     Runner: PREFIX/bin/nwqlib-TARGET
HELP
}
if [[ $# == 1 && $1 == --help ]]; then usage; exit 0; fi
if [[ $# != 2 || -z $1 || $1 == -* ]]; then usage >&2; exit 2; fi
target=$2
case "$target" in
    cpu-sv|cpu-dm) backend=CPU; modules=(cpu); flags=(--compiler g++);;
    mpi-sv) backend=MPI; modules=(cpu); flags=(--compiler CC);;
    nvgpu-sv|nvgpu-dm) backend=NVGPU; modules=(gpu cudatoolkit/13.2); flags=(--compiler nvcc);;
    nvgpu-mpi-sv) backend=NVGPU_MPI; modules=(gpu nvshmem/3.2.5-1); flags=(--cuda-arch sm_80);;
    *) usage >&2; exit 2;;
esac
case "$target" in *-sv) method=SV;; *-dm) method=DM;; esac
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
revision=$(git -C "$project" rev-parse HEAD)
sim_revision=17f5b5366b22fcce95b282bf42339098f0956fa2
module load python/3.14-26.11.0 "${modules[@]}"
set -u
site_python=${CONDA_PREFIX:?Load the NERSC Python module}/bin/python
"$site_python" -I -c 'import platform,sys; sys.exit(0 if platform.python_version() == sys.argv[1] else "Unexpected Python version: " + sys.version)' "$(cat "$project/.python-version")"

mkdir -p -- "$1"
prefix=$(cd -- "$1" && pwd -P)
busy="$prefix/.nwqlib-setup-in-progress"
if ! mkdir "$busy"; then
    echo "A setup may be active. If it was interrupted, remove the empty directory $busy and retry." >&2
    exit 1
fi
trap 'rmdir -- "$busy"' EXIT
marker="$prefix/.nwqlib-perlmutter"
if [[ ! -f "$marker" && ( -e "$prefix/env" || -e "$prefix/bin/nwqlib-$target" ) ]]; then
    echo "This prefix already contains an installation. Choose a separate directory." >&2
    exit 1
fi
touch "$marker"
mkdir -p "$prefix/bin" "$prefix/libexec"
tmp=$(mktemp -d "$prefix/.setup.XXXXXXXX")
trap 'rm -r -- "$tmp"; rmdir -- "$busy"' EXIT
env_python="$prefix/env/bin/python"
lock="$project/docs/ENVIRONMENT_LOCK.txt"
if [[ ! -x "$env_python" || ! -f "$prefix/env/pyvenv.cfg" ]]; then
    (
        bootstrap=$(mktemp -d "${TMPDIR:-/tmp}/nwqlib-venv.XXXXXXXX")
        trap 'rm -r -- "$bootstrap"' EXIT
        "$site_python" -I -m pip install --target "$bootstrap/packages" virtualenv
        PYTHONPATH="$bootstrap/packages" "$site_python" -m virtualenv --no-seed --app-data "$bootstrap/data" "$prefix/env"
    )
    : > "$marker"
fi
dirty=$(git -C "$project" status --porcelain -- src pyproject.toml docs/ENVIRONMENT_LOCK.txt)
if [[ -n "$dirty" || $(cat "$marker") != "$revision" ]]; then
    "$site_python" -I -m pip --python "$env_python" install -c "$lock" --upgrade pip
    "$env_python" -I -m pip install -c "$lock" --build-constraint "$lock" "$project[qiskit]"
    "$env_python" -I -m pip check
    if [[ -z "$dirty" ]]; then printf '%s\n' "$revision" > "$marker"; else : > "$marker"; fi
fi

sim="$prefix/NWQ-Sim-$sim_revision"
if [[ ! -d "$sim" ]]; then
    git clone --single-branch --branch nlibdev --filter=blob:none --no-checkout \
        https://github.com/pnnl/NWQ-Sim.git "$tmp/source"
    git -C "$tmp/source" sparse-checkout set include
    git -C "$tmp/source" checkout --detach "$sim_revision"
    mv "$tmp/source" "$sim"
fi
if [[ $(git -C "$sim" rev-parse HEAD) != "$sim_revision" ||
      -n $(git -C "$sim" status --porcelain --untracked-files=no) ||
      -n $(git -C "$sim" ls-files --others -- include) ]]; then
    echo "Expected a clean NWQ-Sim $sim_revision in $sim." >&2; exit 1
fi
name="nwqlib-$target"
build_id="$revision-$sim_revision"
if [[ -n "$dirty" ]]; then build_id+="-working-tree"; fi
build="$prefix/libexec/$build_id"
mkdir -p "$build"
if [[ ! -x "$build/$name" || -n "$dirty" ]]; then
    if [[ "$backend" == NVGPU ]]; then export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} -arch=sm_80"; fi
    "$env_python" -I -m nwqlib.backends.nwqsim "$sim" "$tmp/runner" \
        --backend "$backend" --method "$method" "${flags[@]}"
    "$tmp/runner" --describe > /dev/null
    mv -f -- "$tmp/runner" "$build/$name"
fi
relative="../libexec/$build_id/$name"
if [[ "$backend" == NVGPU_MPI ]]; then
    cat > "$tmp/entry" <<WRAPPER
#!/usr/bin/env bash
export MPICH_GPU_SUPPORT_ENABLED=0 NVSHMEM_BOOTSTRAP=MPI
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi NVSHMEM_DISABLE_CUDA_VMM=1
export FI_CXI_OPTIMIZED_MRS=false
exec "\$(dirname -- "\$0")/$relative" "\$@"
WRAPPER
    chmod +x "$tmp/entry"
else
    ln -s "$relative" "$tmp/entry"
fi
mv -fT -- "$tmp/entry" "$prefix/bin/$name"
"$env_python" -I -c 'import nwqlib, qiskit; print("NWQLib",nwqlib.__version__, "Qiskit",qiskit.__version__)'
printf 'Python: %s\nRunner: %s\nRuntime modules: %s\n' "$env_python" "$prefix/bin/$name" "${modules[*]}"
"$prefix/bin/$name" --describe
