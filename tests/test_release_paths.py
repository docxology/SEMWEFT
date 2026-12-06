from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from verify_release import checked_file


def test_release_inventory_is_bound_to_regular_files_in_checkout(tmp_path):
    raw=tmp_path/"evidence"
    raw.mkdir()
    (raw/"value.json").write_text("{}")
    (tmp_path/"alias").symlink_to(raw,target_is_directory=True)
    assert checked_file(tmp_path,"evidence/value.json")==raw/"value.json"
    for invalid in ("../value.json","evidence//value.json","alias/value.json","evidence/",str(raw/"value.json")):
        with pytest.raises(ValueError):
            checked_file(tmp_path,invalid)
