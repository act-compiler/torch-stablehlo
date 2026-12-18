"""The warning for a choice the export makes, such as a storage dtype or a decomposition."""

import warnings


def assume(what, choice):
    """Warn of the export's `choice` for `what`, as the `UserWarning` `<what>: <choice>`."""
    warnings.warn(f'{what}: {choice}', stacklevel=2)
