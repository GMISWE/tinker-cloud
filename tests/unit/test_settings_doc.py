"""docs/configuration.md's settings tables are what `training.settings_doc.render()` gives from the config models.
Catches a setting added, renamed, re-defaulted or re-described in a `config.py` without the reference following."""
from tinkercloud.training import settings_doc


def test_settings_tables_match_the_config_models():
    text = settings_doc.DOC.read_text()
    _, sep, rest = text.partition(settings_doc.BEGIN)
    block, sep_end, _ = rest.partition(settings_doc.END)
    assert sep and sep_end, f"{settings_doc.DOC} lacks its markers"
    assert block == "\n" + settings_doc.render() + "\n", \
        "docs/configuration.md is stale: run `python -m training.settings_doc`"
