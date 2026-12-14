import pytest
from live.lock import single_instance, AlreadyRunning


def test_second_instance_refused():
    first = single_instance(47299)
    try:
        with pytest.raises(AlreadyRunning):
            single_instance(47299)
    finally:
        first.close()


def test_lock_released_after_close():
    single_instance(47298).close()
    single_instance(47298).close()   # no error
