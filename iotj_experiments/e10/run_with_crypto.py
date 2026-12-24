"""Run a script with the project .venv, appending the system dist-packages (cryptography 41.0.7) last."""
import runpy, sys
sys.path.append("/usr/lib/python3/dist-packages")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
