"""Match workflow questions to existing goals and recorded page sequences on CPU."""
import os
import re
from functools import lru_cache
from pathlib import Path

from mlg.methods.base import token_encoder
from mlg.methods.focused import FocusedIndex, _lines
from mlg.methods.hybrid import HybridMethod, _stem
from mlg.methods.transitions import _STOP, _terms


@lru_cache(maxsize=1)
def _encoder():
    from transformers import AutoModel, AutoTokenizer
    path = Path(os.environ["WORKFLOW_ENCODER"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
    return tokenizer, model.eval()


def embed(texts):
    import torch
    tokenizer, model = _encoder()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(texts), 12):
            batch = tokenizer(texts[i:i+12], truncation=True, max_length=256,
                              padding=True, return_tensors="pt")
            vectors = model(**batch).last_hidden_state[:, 0]
            chunks.append(torch.nn.functional.normalize(vectors))
    return torch.cat(chunks).numpy()


def _card(node, steps):
    goal = node.value.partition("Goal:")[2].split("\n")[0].strip()
    pages, actions = {}, {}
    for step in steps:
        _, _, rest = step.partition(" | ")
        action, _, page = rest.partition(" | ")
        if page:
            pages[page.removeprefix("RootWebArea ").split(", focused")[0].strip("'")] = None
        if '" ' in action and action.split('" ', 1)[1].strip():
            actions[action.split('" ', 1)[1].strip()] = None
    return goal, " / ".join([goal, *pages, *actions])


class SemanticIndex(FocusedIndex):
    def _workflows(self, question):
        import numpy as np

        tids = list(self.goals)
        if not hasattr(self, "vectors"):
            goals, cards = zip(*(_card(self.goals[t], self.traces[t]) for t in tids))
            self.vectors = np.split(embed([*goals, *cards]), 2)
        task = re.sub(r"^I am (?:using|working with) [^.]{1,95}\.\s*", "", _stem(question), flags=re.I)
        q = embed(["Represent this sentence for searching relevant passages: " + task])[0]
        goals, actions = self.vectors
        # Blend ranks, since lexical scores and dense similarities differ in scale.
        scores = np.zeros(len(tids))
        for vectors, weight in ((goals, 1), (actions, 1.3)):
            order = (-(vectors @ q)).argsort(kind="stable")
            scores[order] += weight / (4 + np.arange(len(tids)))
        for rank, (node, _) in enumerate(super()._workflows(question)):
            tid = self.graph.nodes[node].metadata["trajectory_id"]
            scores[tids.index(tid)] += .85 / (4 + rank)
        seen = set()
        for i in (-scores).argsort(kind="stable"):
            tid = tids[i]
            parent = self.goals[tid]
            goal, _ = _card(parent, self.traces[tid])
            key = re.sub(r"\d+", "#", goal.lower())
            if key and key in seen:
                continue
            seen.add(key)
            steps = "\n".join(self.traces[tid])
            yield parent.node_id, (f"[{parent.node_id}] {parent.value}\n"
                                   f"State | recorded action and target | resulting page\n{steps}")

    def retrieve(self, question, cap=12_000):
        if self.router(question) != "workflow":
            return super().retrieve(question, min(cap, 6400))
        return super().retrieve(question, cap)


class SemanticMethod(HybridMethod):
    name = "ours_semantic"
    index_type = SemanticIndex


def _articles(states):
    """Read help articles directly from observed UI trees and retain their provenance."""
    documents = {}
    for node, tid, _, rows, delta in states:
        if not any("Article metadata." in s for s in rows):
            continue
        title = next((s for s in rows if s.startswith("heading ")), "")
        if not title:
            continue
        lines = [s for s, _ in _lines(rows, delta)]
        start = next((j for j, s in enumerate(lines) if "Article metadata." in s), 0)
        body = []
        for line in lines[start+1:]:
            if line.startswith("button 'Copy Permalink'"):
                break
            if line.startswith(("heading ", "link ")) or (body and not line.startswith(
                    ("ListMarker ", "separator ", "button ", "time "))):
                body.append(line)
        text = f"[{node}] trajectory_id={tid} | recorded knowledge article\n{title}\n" + "\n".join(body)
        if body and (title not in documents or len(documents[title][1]) < len(text)):
            documents[title] = (node, text)
    return list(documents.values())


class ManualIndex(SemanticIndex):
    def retrieve(self, question, cap=12_000):
        result = super().retrieve(question, cap)
        if self.router(question) != "workflow":
            return result
        if not hasattr(self, "docs"):
            self.docs = _articles(self.states)
            if self.docs:
                self.doc_vectors = embed([s.partition("\n")[2] for _, s in self.docs])
        if not self.docs:
            return result
        vector = embed(["Represent this sentence for searching relevant passages: " + _stem(question)])[0]
        order = (-(self.doc_vectors @ vector)).argsort(kind="stable")
        encode = token_encoder().encode_ordinary
        evidence, remaining = {}, cap
        terms = set(_terms(_stem(question))) - _STOP
        primary = next(iter(result.values()), "")
        for i in order[:2]:
            node, article = self.docs[i]
            title = article.splitlines()[1].removeprefix("heading ").strip("'")
            subject = title.split(" - ")[-1]
            if subject.lower() not in primary.lower() and not terms.intersection(_terms(subject)):
                continue
            cost = len(encode(article)) + 2
            if cost <= remaining - cap*3//4:
                evidence[node] = article
                remaining -= cost
        if not evidence:
            return result
        for node, block in result.items():
            if node in evidence or ("Article metadata." in block and any(
                    doc.splitlines()[1] in block for doc in evidence.values() if "recorded knowledge article" in doc)):
                continue
            cost = len(encode(block)) + 2
            if cost <= remaining:
                evidence[node] = block
                remaining -= cost
        return evidence


class ManualMethod(HybridMethod):
    name = "ours_manual"
    index_type = ManualIndex
