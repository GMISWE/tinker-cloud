"""The settings tables of docs/configuration.md, rendered from the config models: TrainingConfig's settings, then
each backend's. tests/unit/test_settings_doc.py fails while the file's tables differ from `render()`;
`python -m training.settings_doc` writes them into the file."""
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Callable, List, Optional, Type

from pydantic import TypeAdapter
from pydantic.fields import FieldInfo

from .config import BACKEND_CLASSES, TrainingConfig
from .env_config import EnvConfig, _section

DOC = Path(__file__).resolve().parents[1] / "docs" / "configuration.md"
BEGIN = "<!-- settings tables: `python -m training.settings_doc` writes from here to the end marker -->"
END = "<!-- settings tables end -->"


def _code(text: str) -> str:
    return f"`{text}`" if text else ""


def _default(field: FieldInfo) -> str:
    if field.is_required():
        return "required"
    value = field.get_default(call_default_factory=True)
    if value is None:
        return "unset"
    dumped = TypeAdapter(field.annotation).dump_python(value, mode="json")
    text = dumped if isinstance(dumped, str) else json.dumps(dumped)
    return _code(text) if text else "empty"


def _table(config: Type[EnvConfig], key_title: str, key: Callable[[str], Optional[str]], every_field: bool) -> List[str]:
    """One row per setting of `config`: its variable, its `key` column, default and description. A field with
    neither variable nor key is left out unless `every_field`; a field without a description is a doc defect."""
    rows = [f"| Variable | {key_title} | Default | Meaning |", "|---|---|---|---|"]
    for name, field in config.model_fields.items():
        if _section(field.annotation) is not None:
            continue
        var, k = config.ENV.get(name), key(name)
        if var is None and k is None and not every_field:
            continue
        if not field.description:
            raise ValueError(f"{config.__name__}.{name} has no description: the settings reference needs one")
        meaning = field.description.replace("|", "\\|")
        rows.append(f"| {_code(var or '')} | {_code(k or '')} | {_default(field)} | {meaning} |")
    return rows


def _backend_config(backend: str) -> Optional[Type[EnvConfig]]:
    """The EnvConfig class of `backend`'s config module; None for a backend that has no such module."""
    module_name = f"{__package__}.backends.{backend}.config"
    if importlib.util.find_spec(module_name) is None:
        return None
    module = importlib.import_module(module_name)
    found = [v for v in vars(module).values()
             if isinstance(v, type) and issubclass(v, EnvConfig) and v.__module__ == module_name]
    if len(found) != 1:
        raise ValueError(f"{module_name} defines {len(found)} EnvConfig classes, not one")
    return found[0]


def render() -> str:
    """The text between the markers: the server's tables, then one per backend that has settings."""
    out = ["", "### Deployment-wide", ""]
    out += _table(TrainingConfig, "Flag", TrainingConfig.FLAGS.get, every_field=False)
    for name, field in TrainingConfig.model_fields.items():
        section = _section(field.annotation)
        if section is None:
            continue
        out += ["", f"### {field.description} (`{name}`)", ""]
        out += _table(section, "Flag", section.FLAGS.get, every_field=False)
    for backend in BACKEND_CLASSES:
        config = _backend_config(backend)
        if config is None:
            continue
        out += ["", f"### Backend `{backend}`", ""]
        out += _table(config, "Override key", lambda name: name, every_field=True)
    return "\n".join(out) + "\n"


def write() -> None:
    """Replace the text between the markers of docs/configuration.md with `render()`."""
    text = DOC.read_text()
    head, sep, rest = text.partition(BEGIN)
    _, sep_end, tail = rest.partition(END)
    if not sep or not sep_end:
        raise ValueError(f"{DOC} lacks the markers {BEGIN!r} and {END!r}")
    DOC.write_text(head + BEGIN + "\n" + render() + "\n" + END + tail)


if __name__ == "__main__":
    write()
