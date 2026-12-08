"""Big learned things travel once as a file named by content and are read back in by the runner."""

import json

from backend.assets import Assets
from backend.runner import Runner


def test_open_learned_reads_asset_back(tmp_path):
    assets = Assets(tmp_path)
    bank = {"neg": [{"latent": {"data": "AAAA"}}], "pos": []}
    sha = assets.put(json.dumps(bank, separators=(",", ":"), sort_keys=True).encode())
    runner = Runner.__new__(Runner)
    runner.assets = assets
    manifest = {"learned": {"echoshift": {"bank": {"asset": sha}}, "other": {"x": 1}}}
    opened = runner._open_learned(manifest)
    assert opened["learned"]["echoshift"]["bank"] == bank
    assert opened["learned"]["other"] == {"x": 1}
    assert manifest["learned"]["echoshift"]["bank"] == {"asset": sha}


def test_plain_manifest_is_untouched(tmp_path):
    runner = Runner.__new__(Runner)
    runner.assets = Assets(tmp_path)
    manifest = {"learned": {"echoshift": {"bank": {"neg": [], "pos": []}}}}
    assert runner._open_learned(manifest) is manifest
