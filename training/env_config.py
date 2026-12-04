"""
Typed, explicit configuration (Constitution P3): the one way a setting reaches the server.

A config model declares its settings as fields, with type and default. `ENV` names the environment variable of a
field and `FLAGS` its command-line flag; a field may have either, both or neither. `from_env` fills a field from,
in order: the command line or a backend override (`overrides`), the environment, the field's default. Every value
passes the model's validation, whatever its source. A field whose type is itself an `EnvConfig` is a section, filled
the same way from `overrides[name]`. An empty environment variable counts as unset. `describe` gives each value
with its source; a backend's configuration is logged with it at startup.
"""
import argparse
import os
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ConfigDict, PrivateAttr


T = TypeVar("T", bound="EnvConfig")


def _section(annotation: Any) -> Optional[Type["EnvConfig"]]:
    """The EnvConfig type of a section field, else None."""
    if isinstance(annotation, type) and issubclass(annotation, EnvConfig):
        return annotation
    return None


class EnvConfig(BaseModel):
    """Base for config models. Subclasses set ENV (field -> variable) and FLAGS (field -> flag)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    ENV: ClassVar[Dict[str, str]] = {}
    FLAGS: ClassVar[Dict[str, str]] = {}

    _sources: Dict[str, str] = PrivateAttr(default_factory=dict)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """ENV and FLAGS name fields: a key that is none (a field renamed, a typo) would leave its variable or flag
        read by nothing, so the class refuses to exist."""
        super().__pydantic_init_subclass__(**kwargs)
        for table in ("ENV", "FLAGS"):
            stray = sorted(set(getattr(cls, table)) - set(cls.model_fields))
            if stray:
                raise TypeError(f"{cls.__name__}.{table} names no field: {stray}")

    @classmethod
    def from_env(cls: Type[T], overrides: Optional[Dict[str, Any]] = None,
                 environ: Optional[Mapping[str, str]] = None) -> T:
        env = os.environ if environ is None else environ
        overrides = dict(overrides or {})
        values: Dict[str, Any] = {}
        sources: Dict[str, str] = {}
        for name, field in cls.model_fields.items():
            section = _section(field.annotation)
            if section is not None:
                values[name] = section.from_env(overrides.pop(name, None), env)
                sources[name] = "section"
        for field, var in cls.ENV.items():
            raw = env.get(var, "")
            if raw.strip() != "":
                values[field] = raw
                sources[field] = f"env {var}"
        for key, val in overrides.items():
            values[key] = val
            sources[key] = f"flag {cls.FLAGS[key]}" if key in cls.FLAGS else "override"
        cfg = cls.model_validate(values)
        cfg._sources = sources
        return cfg

    @classmethod
    def add_flags(cls, parser: argparse.ArgumentParser, prefix: str = "") -> None:
        """One argument per FLAGS entry, here and in every section; dest `<section>.<field>`. A flag left out is
        None, so `from_env` falls through to the environment; pydantic parses the string as it parses an env
        value."""
        for name, field in cls.model_fields.items():
            section = _section(field.annotation)
            if section is not None:
                section.add_flags(parser, f"{prefix}{name}.")
        for name, flag in cls.FLAGS.items():
            var = cls.ENV.get(name)
            help_text = cls.model_fields[name].description or name
            parser.add_argument(flag, dest=f"{prefix}{name}", default=None,
                                help=f"{help_text} (default: {var}, else the built-in)" if var else help_text)

    @staticmethod
    def flag_overrides(flags: Mapping[str, Any]) -> Dict[str, Any]:
        """The flags given on the command line (`add_flags` dests to values), nested by section, as `from_env`
        takes them."""
        nested: Dict[str, Any] = {}
        for dest, value in flags.items():
            if value is None:
                continue
            *path, leaf = dest.split(".")
            node = nested
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = value
        return nested

    def source_of(self, field: str) -> str:
        return self._sources.get(field, "default")

    def describe(self, indent: str = "  ") -> str:
        """One line per field: name=value (source); a section's fields under it."""
        lines: List[str] = []
        for name, field in type(self).model_fields.items():
            value = getattr(self, name)
            if isinstance(value, EnvConfig):
                lines.append(f"{indent}{name}:")
                lines.append(value.describe(indent + "  "))
            else:
                lines.append(f"{indent}{name}={value!r} ({self.source_of(name)})")
        return "\n".join(lines)

    def replace(self: T, path: Tuple[str, ...], value: Any) -> T:
        """A copy with the field at `path` (section names, then a field) set to `value`, validated again; the
        original is unchanged. For a value only the entry point knows: a bound socket, a derived name."""
        head, *rest = path
        new = getattr(self, head).replace(tuple(rest), value) if rest else value
        data = {name: getattr(self, name) for name in type(self).model_fields}
        data[head] = new
        copy = type(self).model_validate(data)
        copy._sources = {**self._sources, head: self._sources.get(head, "default") if rest else "set at startup"}
        return copy
