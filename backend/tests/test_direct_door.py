from backend.supervisor import DIRECT_PORT


def test_any_forwarded_port_can_be_the_door_8191_first_and_never_ssh():
    from backend.supervisor import direct_doors
    env = {"PUBLIC_IPADDR": "1.2.3.4", "VAST_TCP_PORT_22": "40022", "VAST_TCP_PORT_8080": "40080", "VAST_TCP_PORT_6006": "40006",
           f"VAST_TCP_PORT_{DIRECT_PORT}": "40191"}
    assert direct_doors(env) == [(DIRECT_PORT, "1.2.3.4:40191"), (6006, "1.2.3.4:40006"), (8080, "1.2.3.4:40080")]
    assert direct_doors({"PUBLIC_IPADDR": "1.2.3.4", "VAST_TCP_PORT_6006": "40006"}) == [(6006, "1.2.3.4:40006")]


def test_a_taken_port_is_skipped_for_the_next(tmp_path):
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
        sup.key, sup.direct_site, sup.direct, sup.root, sup.direct_why, sup.direct_cert = "k" * 40, None, "", tmp_path, "", ""
        assert not await sup.open_direct("127.0.0.1", taken, "a:1")
        assert await sup.open_direct("127.0.0.1", free, "b:2") and sup.direct == "b:2"
        await sup.direct_site.cleanup()
    try:
        asyncio.run(go())
    finally:
        busy.close()


def test_the_door_is_off_unless_asked_for():
    from backend.supervisor import direct_wanted
    assert not direct_wanted({}) and not direct_wanted({"FUNUI_DIRECT": "0"})
    assert direct_wanted({"FUNUI_DIRECT": "1"}) and direct_wanted({"FUNUI_DIRECT": "On"})


def test_the_door_is_encrypted_and_only_the_certificate_given_over_ssh_is_trusted(tmp_path):
    import asyncio
    import socket
    from backend.supervisor import Supervisor
    from client.connection import Connection, ServerError
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    seen = {}

    async def go():
        sup = object.__new__(Supervisor)
        sup.key, sup.direct_site, sup.direct, sup.root, sup.direct_why, sup.direct_cert = "k" * 40, None, "", tmp_path, "", ""
        assert await sup.open_direct("127.0.0.1", port, f"127.0.0.1:{port}")
        base = f"https://127.0.0.1:{port}"

        def probes():
            good = Connection("http://127.0.0.1:1")
            good.add_lane(base, key=sup.key, certificate=sup.direct_cert)
            seen["good"] = good._request("GET", "/api/direct/ping", base=base, timeout=5)[0]
            other = Connection("http://127.0.0.1:1")                    # trusts some other certificate: refused
            from backend.supervisor import direct_certificate
            _c, _k, stranger, _f = direct_certificate(tmp_path / "elsewhere")
            other.add_lane(base, key=sup.key, certificate=stranger)
            try:
                other._request("GET", "/api/direct/ping", base=base, timeout=5)
                seen["other"] = "answered"
            except ServerError:
                seen["other"] = "refused"
            plain = Connection("http://127.0.0.1:1")
            try:
                plain._request("GET", "/api/direct/ping", base=f"http://127.0.0.1:{port}", timeout=5)
                seen["plain"] = "answered"
            except Exception:  # noqa: BLE001
                seen["plain"] = "refused"
        await asyncio.to_thread(probes)
        await sup.direct_site.cleanup()
    asyncio.run(go())
    assert seen == {"good": 200, "other": "refused", "plain": "refused"}


def test_a_key_that_does_not_match_its_certificate_is_made_again_and_a_locked_folder_is_said(tmp_path):
    import asyncio
    from backend.supervisor import Supervisor, direct_certificate
    cert, key, _pem, fp = direct_certificate(tmp_path)
    assert direct_certificate(tmp_path)[3] == fp                     # kept while it fits
    other = tmp_path / "other"
    direct_certificate(other)
    key.write_bytes((other / "direct.key").read_bytes())             # a key from another pair
    assert direct_certificate(tmp_path)[3] != fp                     # made again, so the door can start

    async def go(root):
        sup = object.__new__(Supervisor)
        sup.key, sup.direct_site, sup.direct, sup.root, sup.direct_why, sup.direct_cert = "k" * 40, None, "", root, "", ""
        ok = await sup.open_direct("127.0.0.1", 0, "a:1")
        return ok, sup.direct_why
    blocker = tmp_path / "file"
    blocker.write_text("x")
    ok, why = asyncio.run(go(blocker))                                # state/ cannot be made under a file
    assert not ok and "could not start" in why
