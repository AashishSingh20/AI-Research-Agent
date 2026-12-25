from frontend.execution_guard import get_execution_lock

def test_execution_lock_is_shared():
    """Verify that repeated calls return the same lock."""

    first_lock = get_execution_lock()
    second_lock = get_execution_lock()

    assert first_lock is second_lock


def test_execution_lock_prevents_overlapping_acquisition():
    """Verify that an acquired lock rejects another acquisition."""

    lock = get_execution_lock()

    assert lock.acquire(blocking=False)

    try:
        assert lock.acquire(blocking=False) is False

    finally:
        lock.release()


def test_execution_lock_can_be_reused():
    """Verify that the lock can be acquired after release."""

    lock = get_execution_lock()

    assert lock.acquire(blocking=False)
    lock.release()

    assert lock.acquire(blocking=False)

    try:
        assert lock.locked()

    finally:
        lock.release()

