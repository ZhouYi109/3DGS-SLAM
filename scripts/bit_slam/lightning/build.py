"""Build the headless Livox entry point with the existing Lightning-LM Ninja flags."""
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
build = root / 'build'
target = 'run_frontend_offline'
commands = subprocess.check_output(['ninja', '-t', 'commands', target], cwd=build, text=True)
compile_cmd, link_cmd = [line for line in commands.splitlines() if target in line]
cc = shlex.split(compile_cmd)
source = Path(__file__).with_name('mid360_frontend.cc').resolve()
obj = 'mid360_frontend.cc.o'
old = cc[cc.index('-o') + 1]
cc = cc[:cc.index('-MD')] + ['-o', obj, '-c', str(source)]
subprocess.run(cc, cwd=build, check=True)
ld = shlex.split(link_cmd.split('&&')[1])
ld[ld.index(old)] = obj
ld[ld.index('-o') + 1] = str(root / 'bin/mid360_frontend')
subprocess.run(ld, cwd=build, check=True)
