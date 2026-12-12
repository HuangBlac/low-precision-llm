"""Build supplemental birth-city probes from a 40M rare-facts run (requires tokenizers)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryFile

from tokenizers import Tokenizer


def training_templates(run):
    # Reading the literal avoids importing mix.py, whose module body rebuilds the corpus.
    for node in ast.parse((run / "mix.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "phrases" for target in node.targets
        ):
            return [value.replace("{}", "{name}") for value in ast.literal_eval(node.value)[0]]
    raise ValueError("Cannot find birth-city training templates in mix.py")


def build(run, template_file, output):
    corpus = run / "corpus"
    manifest = json.loads((run / "mixed-manifest.json").read_text())
    for filename, field in [("facts.json", "probe_sha256"), ("tokenizer.json", "tokenizer_sha256")]:
        if hashlib.sha256((corpus / filename).read_bytes()).hexdigest() != manifest[field]:
            raise ValueError(f"Frozen manifest mismatch: {filename}")
    facts = json.loads((corpus / "facts.json").read_text())
    tokenizer = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    train = training_templates(run)
    templates = json.loads(template_file.read_text())["selected_templates"]
    if not templates or len(set(templates)) != len(templates):
        raise ValueError("Empty or duplicate template list")
    for template in templates:
        if template in train or template.count("{name}") != 1 or template != template.strip():
            raise ValueError(f"Invalid supplemental template: {template!r}")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if not facts or len({row["id"] for row in facts}) != len(facts):
        raise ValueError("Missing facts or duplicate fact IDs")
    with TemporaryFile(mode="w+", encoding="utf-8") as tmp:
        for row in facts:
            if encode(train[0].format(name=row["name"])) != row["prompt"]:
                raise ValueError(f"Original prompt mismatch for fact {row['id']}")
            answer = tokenizer.decode([row["target"]], skip_special_tokens=False)
            for index, template in enumerate(templates):
                text = template.format(name=row["name"])
                prompt = encode(text)
                if len(prompt) >= 512 or encode(text + answer) != prompt + [row["target"]]:
                    raise ValueError(f"Answer boundary changed for fact {row['id']}, template {index}")
                record = dict(row, prompt=prompt, template_id=index, template=template)
                tmp.write(json.dumps(record) + "\n")
        tmp.seek(0)
        with output.open("x", encoding="utf-8") as out:
            for line in tmp:
                out.write(line)
    print(f"{len(facts)} facts x {len(templates)} templates = {len(facts) * len(templates)} probes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="40M run containing mix.py and corpus/")
    parser.add_argument("output", type=Path, help="New JSONL file")
    parser.add_argument("--templates", type=Path, default=Path(__file__).with_name("step_birth_city_templates.json"))
    args = parser.parse_args()
    build(args.run, args.templates, args.output)
