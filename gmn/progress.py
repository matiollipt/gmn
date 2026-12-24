"""Opt-in progress reporting shared by notebook workflow helpers."""
from contextvars import ContextVar
from tqdm.std import tqdm as text_tqdm

_ENABLED = ContextVar("gmn_progress_enabled", default=False)


def configure_progress(*, enabled=True):
    """Enable notebook-aware bars (text fallback when widgets are unavailable)."""
    _ENABLED.set(enabled)


def _progress_backend():
    """Use widgets only in a notebook kernel with widget support installed."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None and getattr(shell, "kernel", None) is not None:
            from tqdm.notebook import IProgress, tqdm as notebook_tqdm
            if IProgress is not None:
                return notebook_tqdm
    except ImportError:
        pass
    return text_tqdm


def progress(iterable, *, desc, unit="batch", total=None, metrics=None, item_label=None):
    """Advance after completed work and close bars on errors or interruption.

    ``metrics`` may be a mutable dictionary updated by the loop. ``item_label``
    names the item currently being processed; counts reflect completed items.
    """
    tqdm = _progress_backend() if _ENABLED.get() else text_tqdm
    with tqdm(iterable, desc=desc, unit=unit, total=total,
              disable=not _ENABLED.get(), dynamic_ncols=True, mininterval=0.25,
              leave=False, bar_format="{desc}: {percentage:3.0f}%|{bar}| "
              "{n_fmt}/{total_fmt} {unit} [{elapsed}<{remaining}, {rate_fmt}{postfix}]") as bar:
        for item in bar:
            if item_label is not None:
                bar.set_postfix_str(str(item_label(item)), refresh=False)
            yield item
            if metrics is not None:
                bar.set_postfix(metrics, refresh=False)
