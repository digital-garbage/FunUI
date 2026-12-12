from backend.supervisor import DIRECT_PORT, direct_address


def test_the_direct_door_is_found_from_the_rental_providers_own_variables():
    assert direct_address({}) == ""
    assert direct_address({"PUBLIC_IPADDR": "1.2.3.4", f"VAST_TCP_PORT_{DIRECT_PORT}": "41234"}) == "1.2.3.4:41234"
    assert direct_address({"RUNPOD_PUBLIC_IP": "5.6.7.8", f"RUNPOD_TCP_PORT_{DIRECT_PORT}": "10001"}) == "5.6.7.8:10001"
    assert direct_address({"PUBLIC_IPADDR": "1.2.3.4"}) == ""                       # an address but no forwarded door: nothing
    assert direct_address({"FUNUI_DIRECT_ADDRESS": "host:99", "PUBLIC_IPADDR": "1.2.3.4", f"VAST_TCP_PORT_{DIRECT_PORT}": "1"}) == "host:99"
