"""Bundle authoritative robot resources into wheels without source copies."""
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Install model resources from robot/<model> as private package data."""

    def run(self):
        build_root = Path(self.build_lib).resolve()
        source_root = (Path(__file__).parent / self.get_package_dir("openloong")).resolve()
        # openloong maps directly to src/. Reject every overlap before deleting
        # stale output, including build_lib=src and build_lib=src/control.
        if (build_root == source_root or source_root in build_root.parents
                or build_root in source_root.parents):
            raise RuntimeError("build_lib must not overlap the source root")
        package_output = Path(self.build_lib) / "openloong"
        # setuptools otherwise leaves removed Python packages in an existing
        # build/lib tree, which can silently reintroduce them into a new wheel.
        if package_output.is_symlink():
            package_output.unlink()
        elif package_output.exists():
            shutil.rmtree(package_output)
        # Earlier releases used these separate top-level Python namespaces.
        # install_lib copies the whole build tree, including stale siblings.
        for name in ("linglong_sdk", "linglong_l_sdk", "linglong_h_sdk",
                     "control", "kinematics", "service", "src"):
            retired = Path(self.build_lib) / name
            if retired.is_symlink():
                retired.unlink()
            elif retired.exists():
                shutil.rmtree(retired)
        super().run()
        source = Path(__file__).parent / "robot"
        destination = package_output / "_robots"
        for model in sorted(source.iterdir()):
            if model.is_dir() and any((model / name).is_file()
                                      for name in ("model.json", "layout.json")):
                shutil.copytree(model, destination / model.name,
                                ignore=shutil.ignore_patterns(
                                    "__pycache__", "*.pyc", "*.onnx", "*.pt", "*.pth", "*.ckpt"))

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        destination = Path(self.build_lib) / "openloong" / "_robots"
        if destination.is_dir():
            outputs.extend(str(path) for path in sorted(destination.rglob("*"))
                           if path.is_file())
        return outputs


setup(cmdclass={"build_py": BuildPy}, license_files=("LICENSE", "NOTICE"))
