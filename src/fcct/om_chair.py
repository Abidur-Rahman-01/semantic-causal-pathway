"""CHAIR (Rohrbach et al., 2018) for MSCOCO captions, ported from the original Python 2 code.

Source: github.com/LisaAnne/Hallucination @ 6e4d33c4bedf6dfcd24c61bf527f40714717be47, utils/chair.py
(sha256 b05f701c...) and data/synonyms.txt (sha256 b685537b...), stored in data/fcct/sources/chair_dl/.

The synonym parsing, double-word rules, toilet-seat rule, and ground truth (segmentation categories plus
objects named in the reference captions) follow the original line by line. Two dependencies are
replaced: ``nltk.word_tokenize`` by a regex word tokenizer, and ``pattern.en.singularize`` (not
installable on Python 3.12) by a rule-based singularizer with the irregular plurals that occur for the
CHAIR vocabulary. Only words whose singular form is in the vocabulary can affect the metric.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

IRREGULAR = {"men": "man", "women": "woman", "children": "child", "people": "people", "teeth": "tooth",
             "feet": "foot", "mice": "mouse", "geese": "goose", "oxen": "oxen", "knives": "knife", "wives": "wife",
             "loaves": "loaf", "leaves": "leaf", "calves": "calf", "halves": "half", "shelves": "shelf",
             "policemen": "policeman", "gentlemen": "gentleman", "servicemen": "serviceman", "grandchildren": "grandchild",
             "buses": "bus", "glasses": "glass", "dishes": "dish", "benches": "bench", "couches": "couch",
             "sandwiches": "sandwich", "boxes": "box", "foxes": "fox", "ponies": "pony", "puppies": "puppy",
             "skis": "ski", "taxis": "taxi", "monies": "money", "wolves": "wolf", "scarves": "scarf",
             "thieves": "thief", "lives": "life"}
UNINFLECTED = {"sheep", "fish", "deer", "cattle", "scissors", "series", "species", "bus", "glass", "grass", "bass",
               "chess", "dress", "goose", "moose", "news", "pants", "trousers", "jeans", "shorts",
               "this", "is", "was", "has", "his", "its", "us", "yes", "as", "always", "perhaps", "across", "less",
               "class", "gas", "boss", "cross", "mattress", "canvas", "atlas", "lens", "bonus", "cactus", "octopus",
               "plus", "status", "virus", "walrus", "iris", "tennis", "species", "ceramics", "physics"}
WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def singularize(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word in UNINFLECTED or len(word) <= 2:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if word.endswith("oes") and word not in ("shoes", "canoes", "toes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(caption: str) -> list[str]:
    return WORD.findall(caption.lower())


class CHAIR:
    def __init__(self, synonyms_path: Path):
        synonyms = [s.strip().split(", ") for s in Path(synonyms_path).read_text(encoding="utf-8").splitlines()]
        synonyms = [s for s in synonyms if s != [""]]
        self.mscoco_objects, self.inverse_synonym_dict = [], {}
        for synonym in synonyms:
            self.mscoco_objects.extend(synonym)
            for s in synonym:
                self.inverse_synonym_dict[s] = synonym[0]
        self.vocabulary = set(self.mscoco_objects)
        coco_double_words = ["motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal",
                             "stop light", "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball",
                             "baseball bat", "baseball glove", "tennis racket", "wine glass", "hot dog", "cell phone",
                             "mobile phone", "teddy bear", "hair drier", "potted plant", "bow tie", "laptop computer",
                             "stove top oven", "hot dog", "teddy bear", "home plate", "train track"]
        animal_words = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub"]
        vehicle_words = ["jet", "train"]
        self.double_word_dict = {w: w for w in coco_double_words}
        for a in animal_words:
            self.double_word_dict[f"baby {a}"] = a
            self.double_word_dict[f"adult {a}"] = a
        for v in vehicle_words:
            self.double_word_dict[f"passenger {v}"] = v
        self.double_word_dict["bow tie"] = "tie"
        self.double_word_dict["toilet seat"] = "toilet"
        self.double_word_dict["wine glas"] = "wine glass"

    def caption_to_words(self, caption: str):
        """(words, node_words) of the MSCOCO objects mentioned, as in the original."""
        words = [singularize(w) for w in tokenize(caption)]
        i, merged = 0, []
        while i < len(words):
            double = " ".join(words[i:i + 2])
            if double in self.double_word_dict:
                merged.append(self.double_word_dict[double])
                i += 2
            else:
                merged.append(words[i])
                i += 1
        words = merged
        if "toilet" in words and "seat" in words:
            words = [w for w in words if w != "seat"]
        words = [w for w in words if w in self.vocabulary]
        return words, [self.inverse_synonym_dict[w] for w in words]

    def ground_truth(self, instances: dict, captions: dict, image_ids) -> dict:
        """image_id -> node words from segmentation categories and from the reference captions."""
        wanted = set(image_ids)
        names = {c["id"]: c["name"] for c in instances["categories"]}
        objects = defaultdict(set)
        for a in instances["annotations"]:
            if a["image_id"] in wanted:
                objects[a["image_id"]].add(self.inverse_synonym_dict[names[a["category_id"]]])
        for a in captions["annotations"]:
            if a["image_id"] in wanted:
                objects[a["image_id"]].update(self.caption_to_words(a["caption"])[1])
        return {i: objects[i] for i in wanted}

    def score(self, captions: dict, ground_truth: dict) -> dict:
        """captions: image_id -> generated caption. Returns CHAIR_s, CHAIR_i and per-image details."""
        n_caps = n_hall_caps = n_hall_words = n_words = 0
        per_image = {}
        for image_id, caption in captions.items():
            words, nodes = self.caption_to_words(caption)
            gt = ground_truth[image_id]
            hallucinated = [n for n in nodes if n not in gt]
            n_words += len(nodes)
            n_hall_words += len(hallucinated)
            n_caps += 1
            n_hall_caps += bool(hallucinated)
            per_image[image_id] = {"mentioned": sorted(set(nodes)), "hallucinated": hallucinated}
        return {"CHAIR_s": 100 * n_hall_caps / n_caps, "CHAIR_i": 100 * n_hall_words / max(1, n_words),
                "n_captions": n_caps, "n_object_mentions": n_words, "per_image": per_image}
