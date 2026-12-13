"""Verifica el índice, enlaces locales y cuadernos; --ejecutar repite las soluciones."""
import argparse
import re
from pathlib import Path
import nbformat
import yaml
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--ejecutar', action='store_true')
args = parser.parse_args()
config = yaml.safe_load((ROOT/'myst.yml').read_text(encoding='utf-8'))

def recorrer(items):
    for item in items:
        if 'file' in item:
            p = ROOT / item['file']
            assert p.is_file(), f'Falta: {p}'
            yield p
        yield from recorrer(item.get('children', []))

pages = list(recorrer(config['project']['toc']))
assert len(pages) == len(set(pages)), 'Páginas repetidas en el índice'
for p in pages:
    if p.suffix == '.md':
        for target in re.findall(r'\]\(([^)\s]+)\)',p.read_text(encoding='utf-8')):
            if target.startswith(('http:','https:','#','mailto:')): continue
            path = p.parent / target.split('#')[0]
            assert path.exists(), f'Enlace roto: {p.name} -> {target}'
    elif p.suffix == '.ipynb':
        n = nbformat.read(p, as_version=4)
        nbformat.validate(n)
        for cell in n.cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(p), 'exec')
                assert not any(o.output_type=='error' for o in cell.get('outputs',[])), f'Error guardado: {p}'
        if args.ejecutar and p.stem != 'ejercicios':
            NotebookClient(n, timeout=120, kernel_name='python3', resources={'metadata':{'path':str(p.parent)}}).execute()
            print('Ejecutado:',p.relative_to(ROOT))
print(f'OK: {len(pages)} páginas del índice; {sum(p.suffix==".ipynb" for p in pages)} notebooks; enlaces y sintaxis comprobados.')
