"""Only one bot (or one dashboard) at a time: hold a localhost port as a lock.
The OS frees it automatically if the process dies, so there is no stale lock file."""
import socket

BOT_PORT = 47217


class AlreadyRunning(RuntimeError):
    pass


def single_instance(port: int = BOT_PORT) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):          # Windows: forbid sharing the port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        raise AlreadyRunning(f"another copy is already running (port {port} in use)") from None
    sock.listen(1)
    return sock


def keep_awake(on: bool = True) -> None:
    """Ask Windows not to sleep while the bot runs (screen may still turn off).
    Released automatically when the process exits."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except (AttributeError, OSError):
        pass   # not Windows
