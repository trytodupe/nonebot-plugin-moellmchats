from contextlib import contextmanager
from contextvars import ContextVar

_model_reply = ContextVar("moellmchats_model_reply", default=False)


def is_model_reply() -> bool:
    return _model_reply.get()


@contextmanager
def model_reply():
    token = _model_reply.set(True)
    try:
        yield
    finally:
        _model_reply.reset(token)
