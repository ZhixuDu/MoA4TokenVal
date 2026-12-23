"""Export Matplotlib geometry with the manuscript's actual LaTeX fonts.

Tectonic supplies batched text metrics to Matplotlib's PGF backend, then compiles
its vector output. This retains the plotting code/layout without substituting a
look-alike system font. Requires Matplotlib, Tectonic, and PyMuPDF for PNG previews.
"""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import fitz
import matplotlib as mpl
from matplotlib.backends import backend_pgf
from matplotlib.text import Text

PREAMBLE = r'\usepackage[T1]{fontenc}\usepackage{times,amsmath,amssymb,pgf}'


def tectonic():
    executable = os.environ.get('TECTONIC') or shutil.which('tectonic')
    if executable:
        return executable
    local = Path.home() / '.local/bin/tectonic'
    if local.is_file():
        return str(local)
    raise RuntimeError('Install Tectonic or set TECTONIC to its executable.')


def compile_tex(path):
    result = subprocess.run([tectonic(), '--keep-logs', path.name], cwd=path.parent,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'TeX figure build failed for {path}:\n{result.stdout}')


class TectonicMetrics:
    """The narrow metric interface used by RendererPgf."""
    def __init__(self):
        self.cache = {}

    def measure(self, strings):
        pending = sorted(set(strings) - self.cache.keys())
        if not pending:
            return
        boxes = []
        for i, string in enumerate(pending):
            boxes.append(r'\setbox0=\hbox{' + string + '}\n' +
                         rf'\typeout{{FIGMETRIC:{i}:\the\wd0:\the\ht0:\the\dp0}}')
        source = ('\\documentclass{article}\n' + PREAMBLE +
                  '\n\\begin{document}\n' + '\n'.join(boxes) +
                  '\n\\null\n\\end{document}\n')
        with tempfile.TemporaryDirectory(prefix='moa-figure-metrics-') as temp:
            path = Path(temp) / 'metrics.tex'
            path.write_text(source)
            compile_tex(path)
            log = path.with_suffix('.log').read_text()
        found = re.findall(r'FIGMETRIC:(\d+):([-\d.]+)pt:([-\d.]+)pt:([-\d.]+)pt',log)
        if len(found) != len(pending):
            raise RuntimeError('Incomplete LaTeX text metrics.')
        for i, w, h, d in found:
            self.cache[pending[int(i)]] = (float(w), float(h)+float(d), float(d))

    def get_width_height_descent(self, text, prop):
        string = backend_pgf._escape_and_apply_props(text, prop)
        self.measure([string])
        return self.cache[string]


def save_figure(fig, output, name):
    output = Path(output)
    pgf = output / f'{name}.pgf'
    metrics = TectonicMetrics()
    # Populate automatic ticks before collecting their text properties.
    fig.canvas.draw()
    strings = []
    for text in fig.findobj(Text):
        for string in [text.get_text(), 'lp']:
            if string:
                strings.append(backend_pgf._escape_and_apply_props(string,text.get_fontproperties()))
    metrics.measure(strings)
    settings = {'pgf.texsystem':'pdflatex', 'pgf.rcfonts':False,
                'pgf.preamble':PREAMBLE, 'font.family':'serif'}
    with mpl.rc_context(settings), patch.object(backend_pgf.LatexManager,
                                                '_get_cached_or_new',return_value=metrics):
        fig.savefig(pgf, backend='pgf')
    wrapper = output / f'{name}.tex'
    wrapper.write_text('\\documentclass[border=0pt]{standalone}\n' + PREAMBLE +
                       '\n\\begin{document}\n\\input{' + pgf.name +
                       '}\n\\end{document}\n')
    compile_tex(wrapper)
    doc = fitz.open(output / f'{name}.pdf')
    doc[0].get_pixmap(matrix=fitz.Matrix(220/72,220/72)).save(output/f'{name}.png')
