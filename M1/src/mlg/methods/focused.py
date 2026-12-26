"""Compact graph reader: evidence from task traces, page structure and local changes."""
import re
from collections import Counter

from mlg.methods.base import token_encoder
from mlg.methods.hybrid import HybridIndex, HybridMethod, _stem, action_step, route
from mlg.methods.transitions import _terms


def intent(question):
    stem = _stem(question).lower()
    if re.search(r"\b(in order to|process|throughout|protocol|applications? do i|"
                 r"need to (?:go|perform|take)|(?:first|next|last) action|in what order|"
                 r"modules? (?:do|should|must)|logical order|order of|in sequence)\b", stem):
        return "workflow"
    return route(question)


def _lines(rows, delta):
    """Suppress accessibility noise while preserving label order, flags and values."""
    result = []
    previous = ""
    for row in rows:
        if row.startswith(("RootWebArea", "generic,", "listitem,", "LineBreak ")):
            continue
        label = re.sub(r", (?:live|relevant|describedby|autocomplete)='[^']*'|, atomic\b", "", row)
        if label.startswith("StaticText "):
            label = label[11:].strip("'")
            if label and f"'{label}'" in previous:
                continue
        if not label or label == previous:
            continue
        result.append((label, row in delta))
        previous = label
    return result


def _excerpt(lines, weights, seen, budget, encode):
    scores = []
    for line, fresh in lines:
        words = _terms(line)
        keys = words + [a+" "+b for a,b in zip(words, words[1:])]
        score = sum(weights.get(k, 0) for k in dict.fromkeys(keys))
        scores.append((score + (1.0 if fresh else 0.1)) * (0.08 if line in seen else 1))
    chosen = set()
    for j in sorted(range(len(lines)), key=scores.__getitem__, reverse=True):
        if budget < 12:
            break
        # Reserve the matching row before expanding its neighbors.
        for off in (0, 1, -1, 2, -2, 3, -3, 4, 5, 6):
            k = j + off
            if k in chosen or not 0 <= k < len(lines):
                continue
            cost = len(encode(lines[k][0])) + 3
            if cost <= budget:
                chosen.add(k)
                budget -= cost
    out = []
    for j in sorted(chosen):
        if j and j - 1 not in chosen:
            out.append("...")
        line, fresh = lines[j]
        out.append(("+ " if fresh else "  ") + line)
    if lines and len(lines)-1 not in chosen:
        out.append("...")
    return "\n".join(out), {lines[j][0] for j in chosen}


class FocusedIndex(HybridIndex):
    router = staticmethod(intent)

    def __init__(self, history, *, graph):
        super().__init__(history, graph=graph)
        self.headers = [action_step(head) for _, _, head, _, _ in self.states]
        self.controls = self.v.transform(self.headers).tocsc()

    def _traces(self, question, budget, encode):
        blocks = {}
        for node, block in self._workflows(question):
            if budget < 240:
                break
            parts = block.splitlines()
            lines, page = [], ""
            for line in parts:
                if re.match(r"^\d+ \| ", line):
                    act, _, title = line.rpartition(" | ")
                    line = act if title == page else line
                    page = title
                if not line.startswith("Start URL:"):
                    lines.append(line)
            text = "\n".join(lines)
            tokens = encode(text)
            if len(tokens) + 2 > budget:
                text = token_encoder().decode(tokens[:budget-8]).rsplit("\n", 1)[0] + "\n..."
            blocks[node] = text
            budget -= len(encode(text)) + 2
        return blocks

    def retrieve(self, question, cap=6400):
        import numpy as np

        mode = self.router(question)
        encode = token_encoder().encode_ordinary
        evidence = self._traces(question, cap // 2, encode) if mode == "workflow" else {}
        remaining = cap - sum(len(encode(s)) + 2 for s in evidence.values())
        parents = [self.graph.nodes[n].metadata["trajectory_id"] for n in evidence]
        weights, event, page, change, lengths = self._matches(question)
        keys = [self.v.vocabulary_[k] for k in weights]
        stem = set(self.v.build_analyzer()(_stem(question)))
        focus = np.array([1 if k in stem else .32 for k in weights])
        local = {k: w*f for (k, w), f in zip(weights.items(), focus)}
        controls = self.controls[:, keys].toarray()
        gain = 1.0 if mode == "transition" else .45
        hits = (.65*event + 1.35*controls + (page + gain*change)/(1+lengths[:, None]/1500))*focus
        scores = hits.sum(axis=1)
        docs = set()
        if parents:
            for i, (_, tid, _, rows, _) in enumerate(self.states):
                if tid in parents:
                    scores[i] *= 1 + .5/(parents.index(tid)+1)
                    if (re.search(r"protocol|knowledge|guide|manual|policy|article", self.headers[i], re.I)
                            and any(s.startswith("StaticText ") and len(s) > 70 for s in rows)):
                        docs.add(i)
                        scores[i] *= 2
        seen, counts = set(), Counter()
        while len(scores) and remaining > 180:
            i = scores.argmax()
            if scores[i] <= 0:
                break
            scores[i] = 0
            node, tid, head, rows, delta = self.states[i]
            if counts[tid] >= 3:
                continue
            lines = _lines(rows, delta)
            novel = sum(line not in seen for line, _ in lines)
            if not novel or (novel < .08*len(lines) and not any(f and s not in seen for s,f in lines)):
                continue
            prefix = f"[{node}] {head.splitlines()[0]}\nState | action and target | resulting page\n{self.headers[i]}\n"
            limit = min(remaining, 1350 if i in docs or not seen else 880)
            section, shown = _excerpt(lines, local, seen, limit-len(encode(prefix))-6, encode)
            block = prefix + section
            cost = len(encode(block)) + 2
            if cost <= remaining and shown - seen:
                evidence[node] = block
                remaining -= cost
                seen.update(shown)
                counts[tid] += 1
                overlap = np.minimum(hits, hits[i]).sum(axis=1) / max(hits[i].sum(), 1)
                scores *= 1 - .4*overlap
        return evidence


class FocusedMethod(HybridMethod):
    name = "ours_focused"
    index_type = FocusedIndex
