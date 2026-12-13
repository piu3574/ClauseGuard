import pytest

from run_server import get_server_target


def test_assigned_port_binds_all_interfaces():
    assert get_server_target({"PORT": "18432"}) == ("0.0.0.0", 18432)


def test_local_default_preserves_loopback_port():
    assert get_server_target({}) == ("127.0.0.1", 8002)


def test_local_port_can_be_overridden_without_changing_host():
    assert get_server_target({"CLAUSEGUARD_PORT": "8004"}) == ("127.0.0.1", 8004)


@pytest.mark.parametrize("value", ["0", "65536", "not-a-port"])
def test_invalid_assigned_port_fails_clearly(value):
    with pytest.raises(ValueError, match="PORT must be an integer"):
        get_server_target({"PORT": value})
