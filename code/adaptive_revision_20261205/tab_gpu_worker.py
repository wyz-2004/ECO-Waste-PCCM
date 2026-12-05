"""New-study worker entry: validate metadata/owned cap before importing Torch."""
from pathlib import Path
import argparse,importlib.util,sys
sys.dont_write_bytecode=True
p=Path(__file__).resolve().with_name('tab_gpu.py')
s=importlib.util.spec_from_file_location('_adaptive_tab_worker_adapter',p)
adapter=importlib.util.module_from_spec(s);sys.modules[s.name]=adapter;s.loader.exec_module(adapter)
if __name__=='__main__':
    ap=argparse.ArgumentParser();group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--request',type=Path);group.add_argument('--check-dependencies',action='store_true')
    args=ap.parse_args()
    if args.check_dependencies:print(__import__('json').dumps(adapter.metadata_check()))
    else:adapter.worker(args.request)
