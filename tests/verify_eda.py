"""Run both EDA notebooks without replacing project data or saved outputs."""
import asyncio
import os
from pathlib import Path
import shutil
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def execute(root, name, env):
    folder = root / 'notebooks'
    notebook = nbformat.read(folder / name, as_version=4)
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == 'code']
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        f'import sys\nassert sys.prefix == {sys.prefix!r}, sys.executable'
    ))
    client = NotebookClient(notebook, kernel_name='python3', timeout=180)
    client.execute(cwd=str(folder), env=env)
    if not cells or not all(c.execution_count for c in cells):
        raise RuntimeError(f'Incomplete execution of {name}')
    print(f'OK {name} ({len(cells)} code cells)', flush=True)


def verify():
    from test_synthetic import write_fixture, generate_synthetic_hotel_history

    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('TIMEPAD_TOKEN', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', '')
    execute(ROOT, 'eda_demo.ipynb', env)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='test_eda_') as tmp:
        root = Path(tmp)
        write_fixture(root)
        start, end = '2024-01-01', '2024-12-31'
        generate_synthetic_hotel_history(project_root=root, start=start, end=end)
        shutil.copytree(ROOT / 'src', root / 'src', ignore=shutil.ignore_patterns('__pycache__'))
        (root / 'notebooks').mkdir()
        shutil.copy(ROOT / 'notebooks/eda.ipynb', root / 'notebooks')
        env.update(PROJECT_START=start, PROJECT_END=end)
        execute(root, 'eda.ipynb', env)


if __name__ == '__main__':
    if sys.platform == 'win32' and sys.version_info < (3, 14):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    verify()
