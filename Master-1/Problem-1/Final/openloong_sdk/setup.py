"""Bundle the robot configuration pairs used by the host SDK."""
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Install each robot's param.json and robot.urdf alongside the SDK."""

    def run(self):
        build_root = Path(self.build_lib).resolve()
        source_root = (Path(__file__).parent / self.get_package_dir("openloong")).resolve()
        project = Path(__file__).resolve().parent
        configs = project / "configs"
        for root in (source_root, configs):
            if build_root.is_relative_to(root) or root.is_relative_to(build_root):
                raise RuntimeError("build_lib must not overlap the source root or configs")
        # install_lib copies the whole build tree. Clear the package and its
        # historical sibling namespaces so deleted modules stay out of the wheel.
        for name in ("openloong", "linglong_sdk", "linglong_l_sdk", "linglong_h_sdk",
                     "control", "kinematics", "service", "src", "resources", "configs"):
            output = build_root / name
            if output.is_symlink():
                output.unlink()
            elif output.exists():
                shutil.rmtree(output)
        super().run()
        for model in sorted((configs / "robots").iterdir()):
            if model.is_dir():
                target = build_root / "openloong" / "configs" / "robots" / model.name
                target.mkdir(parents=True)
                for filename in ("param.json", "robot.urdf"):
                    shutil.copy2(model / filename, target / filename)
                calibration = model / "joint_map.ini"
                if calibration.is_file():
                    shutil.copy2(calibration, target / calibration.name)

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        destination = Path(self.build_lib) / "openloong" / "configs"
        outputs.extend(str(path) for path in sorted(destination.rglob("*")) if path.is_file())
        return outputs


setup(cmdclass={"build_py": BuildPy}, license_files=("LICENSE", "NOTICE"))
