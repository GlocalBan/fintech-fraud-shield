"""Validate the contract files and internal or allowlisted references."""
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return unique(self.construct_pairs(node, deep=deep))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid_constant)


def invalid_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_refs(node, local, documents):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref":
                file, marker, pointer = value.partition("#")
                require(marker and (not pointer or pointer.startswith("/")), f"Invalid pointer: {value}")
                target = documents[file] if file else local
                for item in pointer.split("/")[1:]:
                    target = target[item.replace("~1", "/").replace("~0", "~")]
            else:
                check_refs(value, local, documents)
    elif isinstance(node, list):
        for value in node:
            check_refs(value, local, documents)


def validate_policy(spec):
    sys.path.insert(0, str(ROOT))
    try:
        from shared.decision_policy import validate_policy as validate
        validate(spec)
    finally:
        sys.path.pop(0)


def main():
    feature = load_json(CONTRACTS / "feature-contract.json")
    policy = load_json(CONTRACTS / "decision-policy.json")
    api = yaml.load((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"), Loader=UniqueLoader)
    documents = {"feature-contract.json": feature, "decision-policy.json": policy}
    for document in [feature, policy, api]:
        check_refs(document, document, documents)
    Draft202012Validator.check_schema(feature)
    Draft202012Validator.check_schema(policy["hard_rules"]["rule_schema"])
    for rule in policy["hard_rules"]["rules"]:
        Draft202012Validator(policy["hard_rules"]["rule_schema"]).validate(rule)
    for schema in api["components"]["schemas"].values():
        Draft202012Validator.check_schema(schema)

    expected = feature.pop("schema_hash")
    require(expected == "0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140", "Frozen feature hash")
    canonical = json.dumps(feature, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    require(hashlib.sha256(canonical.encode("utf-8")).hexdigest() == expected, "Feature schema hash drift")
    order = feature["x-model-feature-order"]
    require(order == feature["required"] and len(order) == len(set(order))
            and set(order) == feature["properties"].keys(), "Feature vector order does not match its schema")
    names = [entry["name"] for entry in feature["x-velocity"]["features"]]
    require(len(order) == 16 and len(names) == 11 and order[5:] == names, "Expected eleven ordered velocity features")
    require(api["openapi"] == "3.1.0", "Expected OpenAPI 3.1.0")
    require(api["components"]["securitySchemes"]["AdminTokenAuth"] ==
            {"type": "apiKey", "in": "header", "name": "X-Admin-Token"}, "Invalid admin auth scheme")
    for route, verb in (("/v1/rules", "get"), ("/v1/rules/{rule_id}", "put"),
                        ("/v1/models/{version}/promote", "post"), ("/v1/models/{version}/rollback", "post")):
        op = api["paths"][route][verb]
        require(op["security"] == [{"AdminTokenAuth": []}], f"Admin auth missing on {route}")
        for code, name in (("401", "Unauthorized"), ("403", "Forbidden")):
            require(op["responses"][code] == {"$ref": f"#/components/responses/{name}"},
                    f"Invalid {code} on {route}")
    for path in api["paths"].values():
        for method, operation in path.items():
            if method in {"get", "post", "put", "patch", "delete"}:
                require({"200", "400", "409", "422", "503"} <= operation["responses"].keys(),
                        f"Missing response contract for {operation['operationId']}")
    machines = ["review-case-state.json", "model-lifecycle.json"]
    for name in machines:
        machine = load_json(CONTRACTS / "state-machines" / name)
        states = set(machine["states"])
        terminal = set(machine["terminal"])
        require(machine["initial"] in states - terminal and terminal <= states, f"Invalid initial or terminal states in {name}")
        keys = set()
        for transition in machine["transitions"]:
            key = (transition["from"], transition["event"])
            require(key not in keys and key[0] in states - terminal and transition["to"] in states,
                    f"Invalid transition in {name}: {key}")
            keys.add(key)
    require((CONTRACTS / "events-and-locks.md").read_text(encoding="utf-8").strip(), "Missing events contract")
    validate_policy(policy)
    require(feature["version"] == "2.0" and api["info"]["version"] == "1.1.0",
            "Unexpected contract version")

    hooks_path = ROOT / ".codex" / "hooks.json"
    if hooks_path.exists():
        hooks = load_json(hooks_path)["hooks"]
        require(hooks.keys() == {"PreToolUse", "PostToolUse", "PreCompact"}, "Missing or unexpected hook events")
        for groups in hooks.values():
            require(len(groups) == 1 and len(groups[0]["hooks"]) == 1, "Expected one local handler per event")
            hook = groups[0]["hooks"][0]
            require(hook["type"] == "command" and hook["command"] == "python .codex/lifecycle.py"
                    and hook["timeout"] > 0, "Invalid lifecycle hook command")
        config = tomllib.loads((hooks_path.parent / "config.toml").read_text(encoding="utf-8"))
        require(config["sandbox_mode"] == "workspace-write" and "default_permissions" not in config, "Conflicting sandbox")
        print("Codex hooks JSON and config TOML validated.")
    print(f"v2.0 features, v1.1.0 API and v1.1 policy validated, schema_hash={expected}")


if __name__ == "__main__":
    main()
