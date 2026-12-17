"""Versioned canonical publisher registry and deterministic matching."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml

from services.jurisdiction.constants import CANONICAL_JURISDICTION_CODES


DEFAULT_REGISTRY_PATH = Path(__file__).with_name("registry_v1.yaml")


def normalize_publisher_name(value: str | None) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", normalized).split())


def normalize_domain(value: str | None) -> str:
    value = (value or "").strip().casefold()
    if value.startswith(("http://", "https://")):
        value = urlparse(value).hostname or ""
    return value.removeprefix("www.").rstrip(".")


@dataclass(frozen=True)
class PublisherDefinition:
    key: str
    display_name: str
    jurisdiction_code: str | None
    aliases: tuple[str, ...]
    domains: tuple[str, ...]


@dataclass(frozen=True)
class PublisherResolution:
    publisher_key: str | None
    display_name: str | None
    method: str
    rule_version: str
    domain_candidates: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.publisher_key is not None


class PublisherRegistry:
    def __init__(
        self,
        *,
        version: str,
        publishers: tuple[PublisherDefinition, ...],
        digest: str,
    ) -> None:
        self.version = version
        self.publishers = publishers
        self.digest = digest
        self.by_key = {publisher.key: publisher for publisher in publishers}
        self.alias_to_key: dict[str, str] = {}
        self.domain_to_keys: dict[str, set[str]] = {}

        if len(self.by_key) != len(publishers):
            raise ValueError("Publisher registry contains duplicate keys")

        display_names: set[str] = set()
        for publisher in publishers:
            if (
                publisher.jurisdiction_code is not None
                and publisher.jurisdiction_code not in CANONICAL_JURISDICTION_CODES
            ):
                raise ValueError(
                    f"Publisher {publisher.key} has invalid jurisdiction "
                    f"{publisher.jurisdiction_code}"
                )
            display_key = normalize_publisher_name(publisher.display_name)
            if display_key in display_names:
                raise ValueError("Publisher registry contains duplicate display names")
            display_names.add(display_key)

            for alias in publisher.aliases:
                normalized = normalize_publisher_name(alias)
                if not normalized:
                    raise ValueError(f"Publisher {publisher.key} has a blank alias")
                existing = self.alias_to_key.get(normalized)
                if existing and existing != publisher.key:
                    raise ValueError(
                        f"Publisher alias {alias!r} maps to both {existing} "
                        f"and {publisher.key}"
                    )
                self.alias_to_key[normalized] = publisher.key

            for domain in publisher.domains:
                normalized_domain = normalize_domain(domain)
                if not normalized_domain:
                    raise ValueError(f"Publisher {publisher.key} has a blank domain")
                self.domain_to_keys.setdefault(normalized_domain, set()).add(
                    publisher.key
                )

    def resolve(
        self,
        raw_name: str | None,
        source_url: str | None = None,
    ) -> PublisherResolution:
        domain_candidates = self.candidates_for_url(source_url)
        normalized = normalize_publisher_name(raw_name)
        publisher_key = self.alias_to_key.get(normalized)
        if publisher_key:
            publisher = self.by_key[publisher_key]
            return PublisherResolution(
                publisher_key=publisher.key,
                display_name=publisher.display_name,
                method="registry_alias",
                rule_version=self.version,
                domain_candidates=domain_candidates,
            )

        return PublisherResolution(
            publisher_key=None,
            display_name=None,
            method="domain_candidate" if domain_candidates else "unresolved",
            rule_version=self.version,
            domain_candidates=domain_candidates,
        )

    def candidates_for_url(self, source_url: str | None) -> tuple[str, ...]:
        domain = normalize_domain(source_url)
        candidates: set[str] = set()
        if domain:
            for configured_domain, keys in self.domain_to_keys.items():
                if domain == configured_domain or domain.endswith(
                    f".{configured_domain}"
                ):
                    candidates.update(keys)
        return tuple(sorted(candidates))


def load_publisher_registry(
    path: Path | str = DEFAULT_REGISTRY_PATH,
) -> PublisherRegistry:
    registry_path = Path(path)
    raw_bytes = registry_path.read_bytes()
    payload = yaml.safe_load(raw_bytes) or {}
    version = str(payload.get("version") or "").strip()
    if not version:
        raise ValueError("Publisher registry version is required")

    definitions: list[PublisherDefinition] = []
    for item in payload.get("publishers") or []:
        aliases = tuple(str(alias).strip() for alias in item.get("aliases") or [])
        display_name = str(item.get("display_name") or "").strip()
        if display_name and display_name not in aliases:
            aliases = (display_name, *aliases)
        definitions.append(
            PublisherDefinition(
                key=str(item.get("key") or "").strip(),
                display_name=display_name,
                jurisdiction_code=(
                    str(item.get("jurisdiction_code")).strip().upper()
                    if item.get("jurisdiction_code")
                    else None
                ),
                aliases=aliases,
                domains=tuple(
                    normalize_domain(str(domain))
                    for domain in item.get("domains") or []
                ),
            )
        )
    if any(not definition.key or not definition.display_name for definition in definitions):
        raise ValueError("Every publisher requires a key and display name")

    semantic_payload = {
        "version": version,
        "publishers": [
            {
                "key": definition.key,
                "display_name": definition.display_name,
                "jurisdiction_code": definition.jurisdiction_code,
                "aliases": list(definition.aliases),
                "domains": list(definition.domains),
            }
            for definition in definitions
        ],
    }
    digest = hashlib.sha256(
        json.dumps(
            semantic_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    return PublisherRegistry(
        version=version,
        publishers=tuple(definitions),
        digest=digest,
    )
