from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent/'code/main_experiment/cli.py'),run_name='__main__')
