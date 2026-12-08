#!/usr/bin/env bash
# Install for the Debian/Ubuntu system interpreter. Build and check as the calling user.
set -euo pipefail
umask 022

usage() {
    cat <<'EOF'
Usage: ./install.sh [--python PYTHON [--editable]] [--user] [--wheelhouse DIR] [--destdir DIR]
  Default          Install the SDK and NumPy for /usr/bin/python3 under /usr/local.
  --python PYTHON  Install into the specified virtualenv/Conda interpreter via pip.
  --editable       With --python, install in editable development mode (-e).
  --user           Install/upgrade in the current user's site-packages without sudo.
  --wheelhouse DIR Read wheels for this interpreter, including build tools, from DIR offline.
  --destdir DIR    Stage the /usr/local installation under DIR without sudo (for packaging).
EOF
}

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=/usr/bin/python3
custom_python=
editable=0
user_mode=0
wheelhouse=
destdir=
while (($#)); do
    case "$1" in
        --python)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            custom_python=$2
            shift 2 ;;
        --editable|-e)
            editable=1
            shift ;;
        --user)
            user_mode=1
            shift ;;
        --wheelhouse|--destdir)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            if [[ $1 == --wheelhouse ]]; then wheelhouse=$(realpath -e -- "$2")
            else destdir=$(realpath -m -- "$2"); fi
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ $destdir == / ]]; then echo "Omit --destdir for a system installation." >&2; exit 2; fi
if ((editable)) && [[ -z $custom_python ]]; then
    echo "--editable requires --python <venv-or-conda-python>." >&2
    exit 2
fi
if ((user_mode)) && [[ -n $custom_python || -n $destdir ]]; then
    echo "--user cannot be combined with --python or --destdir." >&2
    exit 2
fi

if [[ -n $custom_python ]] || ((user_mode)); then
    target_py=${custom_python:-$python}
    pip_args=(install --upgrade)
    if [[ -n $wheelhouse ]]; then
        pip_args+=(--no-index --find-links "$wheelhouse")
    fi
    if ((user_mode)); then
        pip_args+=(--user "$repo")
    elif ((editable)); then
        pip_args+=(-e "$repo")
    else
        pip_args+=("$repo")
    fi
    "$target_py" -m pip "${pip_args[@]}"
    "$target_py" -c 'import openloong; cfg = openloong.Configs.load(); print(f"{openloong.__version__}  model={cfg.model}  SDK={openloong.__file__}")'
    exit 0
fi
site=$("$python" -I - <<'PY'
from pathlib import Path
import site, sys
if sys.version_info < (3, 10):
    sys.exit("OpenLoong SDK requires /usr/bin/python3 version 3.10 or later.")
for path in site.getsitepackages():
    if Path(path).is_relative_to("/usr/local") and path in sys.path:
        print(path)
        break
else:
    sys.exit("This installer requires a Debian/Ubuntu system Python with a /usr/local site directory.")
PY
)

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd -- "$tmp"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
pip_cmd=("$python" -m pip)
if [[ -n $wheelhouse ]]; then
    export PIP_NO_INDEX=1
    PIP_FIND_LINKS=$("$python" -I -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$wheelhouse")
    export PIP_FIND_LINKS
fi
if ! "${pip_cmd[@]}" --version >/dev/null 2>&1; then
    # Bootstrap only inside the temporary build directory. The OS Python needs no pip installation.
    if [[ -n $wheelhouse ]]; then
        shopt -s nullglob
        pip_wheels=("$wheelhouse"/pip-*.whl)
        if ((${#pip_wheels[@]} != 1)); then echo "Provide one compatible pip wheel in $wheelhouse." >&2; exit 1; fi
        pip_wheel=${pip_wheels[0]}
    else
        pip_wheel="$tmp/pip.whl"
        # A pinned, self-contained PyPI wheel also works on minimal Ubuntu images
        # where neither ensurepip nor the Python 3.10 distutils add-on is installed.
        "$python" -I - "$pip_wheel" <<'PYTHON'
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

url = ("https://files.pythonhosted.org/packages/07/25/"
       "ee8c38ae72d66b844ce8eb9711ba905dba21ca1a8a0c960057c41cd23337/pip-26.3-py3-none-any.whl")
with urlopen(url, timeout=60) as response:
    wheel = response.read()
if sha256(wheel).hexdigest() != "f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13":
    sys.exit("pip bootstrap wheel checksum mismatch")
Path(sys.argv[1]).write_bytes(wheel)
PYTHON
    fi
    "$python" -I -m zipfile -e "$pip_wheel" "$tmp/pip"
    export PYTHONPATH="$tmp/pip"
fi

# Some build backends write files alongside the source. Use a private build copy.
mkdir source
cp -R -- "$repo"/{pyproject.toml,setup.py,MANIFEST.in,README.md,LICENSE,NOTICE,src,configs} source/
"${pip_cmd[@]}" --disable-pip-version-check install --no-compile --no-warn-script-location \
    --target "$tmp/bundle" --only-binary=:all: ./source

cat > "$tmp/check.py" <<'PYTHON'
from pathlib import Path
import site, sys
expected, directory = sys.argv[1:]
if directory:
    site.addsitedir(directory)
import numpy, openloong
from openloong import Configs
for module in (openloong, numpy):
    if not Path(module.__file__).resolve().is_relative_to(Path(expected).resolve()):
        sys.exit(
            f"Another {module.__name__} installation takes precedence: {module.__file__}\n"
            f"Tip: if it is in ~/.local, run 'python3 -m pip uninstall openloong-sdk' or './install.sh --user'."
        )
cfg = Configs.load()
plan = f"{cfg.teleop.plan_key}/{cfg.teleop.plan_name}" if cfg.teleop is not None else "offline"
print(f"{openloong.__version__}  numpy={numpy.__version__}  model={cfg.model}  joints={len(cfg.joint_order)}  plan={plan}")
print(f"SDK: {openloong.__file__}")
PYTHON
"$python" -I -S -B "$tmp/check.py" "$tmp/bundle" "$tmp/bundle"

admin=()
if [[ -z $destdir && $EUID != 0 ]]; then admin=(sudo); fi
# Each deployment has its own complete dependency tree. Switch the .pth pointer only
# after copying succeeds, leaving unrelated packages under /usr and /usr/local alone.
"${admin[@]}" "$python" -I -S - "$destdir$site" "$tmp" "$destdir" <<'PY'
from pathlib import Path
import fcntl, os, pwd, re, shutil, subprocess, sys, tempfile
site, work = map(Path, sys.argv[1:3])
staged = sys.argv[3]
bundle = work / "bundle"
managed = site / "openloong-sdk-runtime"
managed.mkdir(parents=True, exist_ok=True)
pointer = site / "openloong_sdk.pth"


def publish(relative_path):
    with tempfile.NamedTemporaryFile(mode="w", dir=managed, delete=False) as out:
        out.write(relative_path + "\n")
    os.chmod(out.name, 0o644)
    os.replace(out.name, pointer)


with (managed / ".install.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = pointer.read_text().strip() if pointer.exists() else ""
    if previous and not re.fullmatch(r"openloong-sdk-runtime/release-[a-zA-Z0-9_-]+", previous):
        sys.exit(f"Existing {pointer} belongs to a different installation.")
    release = Path(tempfile.mkdtemp(prefix="release-", dir=managed))
    try:
        shutil.copytree(bundle, release, dirs_exist_ok=True)
        release.chmod(0o755)
        publish(str(release.relative_to(site)))
        # Verify the real system search order as the invoking user. Staging emulates
        # only the destination site directory so an existing host install cannot mask it.
        flags = ["-I", "-S", "-B"] if staged else ["-E", "-B"]
        identity = {}
        if os.geteuid() == 0 and "SUDO_UID" in os.environ:
            uid = int(os.environ["SUDO_UID"])
            identity = dict(user=uid, group=int(os.environ["SUDO_GID"]), extra_groups=[],
                            env={**os.environ, "HOME": pwd.getpwuid(uid).pw_dir})
        subprocess.run([sys.executable, *flags, "-c", (work / "check.py").read_text(), str(release),
                        str(site) if staged else ""], cwd="/", check=True, **identity)
    except BaseException:
        if previous:
            publish(previous)
        else:
            pointer.unlink(missing_ok=True)
        shutil.rmtree(release)
        raise
    if previous:
        shutil.rmtree(site / previous, ignore_errors=True)
PY
echo "Installed for $python in $destdir$site"
