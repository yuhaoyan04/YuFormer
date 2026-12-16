from pathlib import Path

from yuformer_rl_ext import rl_production_launcher


def test_full152_factory_import_uses_production_launcher_overlay_target():
    assert Path(rl_production_launcher.__file__).name == "rl_production_launcher.py"
    assert rl_production_launcher._FULL152_NATIVE_FACTORY == (
        "yuformer_rl_ext.full152_native_config:build_config")
