"""A closed terminal, or an SSH session that dropped, ends FunUI the way Ctrl+C does."""

import os
import signal


def hang_up_is_stop() -> bool:
    """Its signal (SIGHUP) would end the process on the spot, with nothing written down. A process started with nohup is told to ignore it,
    and stays that way. -> whether a hang-up now stops this process."""
    hup = getattr(signal, "SIGHUP", None)                    # Windows has none
    if hup is None:
        return False
    try:
        if signal.getsignal(hup) == signal.SIG_IGN:
            return False
        signal.signal(hup, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    except (ValueError, OSError):                            # not the main thread
        return False
    return True
