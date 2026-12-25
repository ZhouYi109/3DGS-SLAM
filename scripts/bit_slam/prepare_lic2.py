"""Prepare APRIL-ZJU/Gaussian-LIC 793b9bc with the workspace's build fixes."""
from pathlib import Path
import shutil
import sys


def prepare(source, patched, dest):
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".git", "build", "result"))
    for name in ("CMakeLists.txt", "package.xml", "src/tensor_utils.h"):
        shutil.copyfile(patched / name, dest / name)
    header = dest / "src/gaussian.h"
    text = header.read_text()
    start = text.index("is_keyframe_current_(false),")
    end = text.index("{}", start) + 2
    text = text[:start] + '''is_keyframe_current_(false) {
        if (depth_completion_)
            throw std::runtime_error("This build requires depth_completion: false");
    }''' + text[end:]
    text = text.replace('#include "depth_completer.h"', '#include <stdexcept>')
    header.write_text(text.replace("    DepthCompleter depth_completer_;", ""))
    cpp = dest / "src/gaussian.cpp"
    text = cpp.read_text()
    start = text.index("        if (depth_completion_)")
    end = text.index("\n        }", start) + len("\n        }")
    assert "depth_completer_.complete" in text[start:end]
    cpp.write_text(text[:start] + text[end:])
    config = dest / "config/r3live.yaml"
    config.write_text(config.read_text().replace("depth_completion: true", "depth_completion: false"))


if __name__ == "__main__":
    prepare(*(Path(arg) for arg in sys.argv[1:]))
