"""IPython syntax transformation for notebook grammar validation."""

from IPython.core.interactiveshell import InteractiveShell


class IPythonCellTransformer:
    """Translate IPython cell syntax into Python source without executing the cell."""

    def __call__(self, source: str, /) -> str:
        return InteractiveShell.instance().transform_cell(source)
