from backend.supervisor import DIRECT_PORT, direct_address


def test_the_direct_door_is_found_from_the_rental_providers_own_variables():
    assert direct_address({}) == ""
    assert direct_address({"PUBLIC_IPADDR": "1.2.3.4", f"VAST_TCP_PORT_{DIRECT_PORT}": "41234"}) == "1.2.3.4:41234"
    assert direct_address({"RUNPOD_PUBLIC_IP": "5.6.7.8", f"RUNPOD_TCP_PORT_{DIRECT_PORT}": "10001"}) == "5.6.7.8:10001"
    assert direct_address({"PUBLIC_IPADDR": "1.2.3.4"}) == ""                       # an address but no forwarded door: nothing
    assert direct_address({"FUNUI_DIRECT_ADDRESS": "host:99", "PUBLIC_IPADDR": "1.2.3.4", f"VAST_TCP_PORT_{DIRECT_PORT}": "1"}) == "host:99"


def test_any_forwarded_port_can_be_the_door_8191_first_and_never_ssh():
    from backend.supervisor import direct_doors
    env = {"PUBLIC_IPADDR": "1.2.3.4", "VAST_TCP_PORT_22": "40022", "VAST_TCP_PORT_8080": "40080", "VAST_TCP_PORT_6006": "40006",
           f"VAST_TCP_PORT_{DIRECT_PORT}": "40191"}
    assert direct_doors(env) == [(DIRECT_PORT, "1.2.3.4:40191"), (6006, "1.2.3.4:40006"), (8080, "1.2.3.4:40080")]
    assert direct_doors({"PUBLIC_IPADDR": "1.2.3.4", "VAST_TCP_PORT_6006": "40006"}) == [(6006, "1.2.3.4:40006")]


def test_a_taken_port_is_skipped_for_the_next():
    import asyncio
    import socket
    from backend.supervisor import Supervisor
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    taken = busy.getsockname()[1]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]

    async def go():
        sup = object.__new__(Supervisor)
        sup.key, sup.direct_site, sup.direct = "k" * 40, None, ""
        assert not await sup.open_direct("127.0.0.1", taken, "a:1")
        assert await sup.open_direct("127.0.0.1", free, "b:2") and sup.direct == "b:2"
        await sup.direct_site.cleanup()
    try:
        asyncio.run(go())
    finally:
        busy.close()
