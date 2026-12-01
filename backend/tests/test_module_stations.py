"""Every module offers a function named like its station: the plan calls it by that name."""
import importlib
import pkgutil

import engine.modules as modules


def test_every_module_has_a_function_for_its_station():
    missing = []
    for info in pkgutil.iter_modules(modules.__path__):
        decl = importlib.import_module(f"engine.modules.{info.name}")
        if decl.SIDE == "client":
            continue                                   # a client module never joins a job: it has no station and no server
        server = importlib.import_module(f"engine.modules.{info.name}.server")
        if not callable(getattr(server, decl.STATION, None)):
            missing.append(f"{info.name} ({decl.STATION})")
    assert not missing, missing
