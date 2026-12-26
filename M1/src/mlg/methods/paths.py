"""Retrieve complete action paths and exact control labels for procedural queries."""
import re
from collections import defaultdict
from itertools import chain, islice

from mlg.methods.base import token_encoder
from mlg.methods.focused import intent
from mlg.methods.hybrid import HybridMethod, _stem
from mlg.methods.semantic import ManualIndex
from mlg.methods.transitions import _STOP, _terms


_CONTROL = re.compile(r"^(?:link|button|textbox|combobox|radio|tab|menuitem|checkbox|option|"
                      r"spinbutton|heading|LabelText) '(.{2,84}?)'(?:,| value=|$)")


def _words(text):
    return {re.sub(r"(?:ing|ed)$", "", t) for t in _terms(text) if len(t) > 2 and t not in _STOP}


def _parts(question):
    """Separate compared tasks and short option names without parsing benchmark metadata."""
    stem = _stem(question)
    if not re.search(r"\b(compare|versus|both|each|vs|which .+ (?:more|fewer|most|least))\b", stem, re.I):
        return []
    topics = re.split(r"\s+(?:and|versus|vs\.?|or)\s+", stem.split(":")[-1], flags=re.I)
    options = re.findall(r"(?m)^[A-Z][.)]\s+([^\n]{2,55})$", question)
    parts = [s for s in topics + options if 3 < len(s) < 140]
    return list(dict.fromkeys(s for s in parts if s != stem))[:10]


def path_route(question):
    stem = _stem(question)
    if re.search(r"\b(?:how many (?:buttons?|links?|menus?)|(?:should|must|do|can) I click|"
                 r"I (?:should|have to|need to) (?:click|interact|fill)|"
                 r"(?:next|following) (?:\w+ )?(?:links?|controls?|actions?)|"
                 r"what (?:do|should) I (?:press|select)|what order)\b", stem, re.I):
        return "workflow"
    return intent(question)


def _path(block):
    """Keep the action sequence and page transitions. Drop waits, URLs, IDs and duplicate titles."""
    lines, last = [], ""
    for line in block.splitlines():
        if line.startswith(("Start URL:", "Domain:", "Environment:")):
            continue
        if not re.match(r"^\d+ \| .* \| ", line):
            lines.append(line)
            continue
        step, op, page = line.split(" | ", 2)
        page = page.removeprefix("RootWebArea ").removesuffix(", focused").strip("'")
        if page == last and op.startswith(('"noop(', '"wait(')):
            continue
        op = re.sub(r'^"(\w+)\([\'"][a-z]*\d+[\'"](?:, )?', r'\1(', op)
        op = op.replace('()" ', ' ').replace(')" ', ') ').strip('" ')
        op = re.sub(r", (?:describedby|controls)='[^']*'", "", op)
        lines.append(f"{step} {op}" + (f" -> {page}" if page and page != last else ""))
        last = page
    return "\n".join(lines)


class PathIndex(ManualIndex):
    router = staticmethod(path_route)

    def _traces(self, question, budget, encode):
        # Cover both sides before spending the remaining budget on similar runs.
        ranked = self._workflows(question)
        candidates = list(islice(ranked, 2))
        for topic in _parts(question):
            candidates.append(next(self._workflows(topic), None))
        blocks = {}
        for entry in chain(candidates, islice(ranked, 15)):
            if not entry or entry[0] in blocks:
                continue
            node, block = entry
            text = _path(block)
            cost = len(encode(text)) + 2
            if cost <= budget:
                blocks[node] = text
                budget -= cost
            if budget < 180 or len(blocks) >= 8:
                break
        return blocks

    def _labels(self, question, primary):
        if not hasattr(self, "catalog"):
            self.catalog = defaultdict(list)
            self.targets = defaultdict(set)
            for i, (_, tid, head, rows, delta) in enumerate(self.states):
                for row in delta:
                    match = _CONTROL.match(row)
                    if match:
                        self.catalog[match[1]].append(i)
                target = next((s[15:] for s in head.splitlines() if s.startswith("Action target: ")), "")
                match = _CONTROL.match(target)
                if match:
                    self.targets[match[1]].add(tid)
            self.words = {name: _words(name) for name in self.catalog}
        stem = _words(_stem(question))
        query = " " + re.sub(r"\W+", " ", question.lower()) + " "
        scores = {}
        for name, words in self.words.items():
            if not words:
                continue
            exact = " " + re.sub(r"\W+", " ", name.lower()).strip() + " " in query
            overlap = len(stem & words)
            if not exact and not overlap:
                continue
            score = (3*exact + 1.7*overlap) / len(words)**.4
            scores[name] = score * (1 + .5*bool(primary & self.targets.get(name, set())))
        selected = defaultdict(list)
        for name in sorted(scores, key=lambda k: (-scores[k], k))[:45]:
            # Prefer controls on a related trajectory and a matching page.
            def rank(i):
                return (self.states[i][1] in primary, len(stem & _words(self.headers[i])))
            selected[max(self.catalog[name], key=rank)].append(name)
        for i, names in selected.items():
            node, tid, _, rows, _ = self.states[i]
            labels = [m[1] for row in rows if (m := _CONTROL.match(row))]
            positions = [labels.index(n) for n in names]
            nearby = []
            last = -1
            for j in sorted({k for p in positions for k in range(max(p-3, 0), min(p+5, len(labels)))}):
                if last >= 0 and j > last + 1:
                    nearby.append("...")
                nearby.append(labels[j])
                last = j
            nearby = " | ".join(nearby)
            yield node, f"[{node}] {tid} {self.headers[i]}\nNearby controls in page order: {nearby}"

    def retrieve(self, question, cap=12_000):
        evidence = super().retrieve(question, cap)
        if self.router(question) != "workflow" or cap < 2000:
            return evidence
        tids = {self.graph.nodes[n].metadata["trajectory_id"] for n in list(evidence)[:5]}
        encode = token_encoder().encode_ordinary
        remaining, blocks = cap, {}
        for node, block in self._labels(question, tids):
            cost = len(encode(block)) + 2
            if cost > remaining - cap * .83:
                break
            blocks[node] = block
            remaining -= cost
        for node, block in evidence.items():
            previous = blocks.get(node)
            if previous:
                block += "\n" + previous
            cost = len(encode(block)) + 2 - (len(encode(previous)) + 2 if previous else 0)
            if cost <= remaining:
                blocks[node] = block
                remaining -= cost
        return blocks


class PathMethod(HybridMethod):
    name = "ours_paths"
    index_type = PathIndex


def count_actions(question):
    """Distinguish counts of operations from counts of items visible on a screen."""
    stem = _stem(question)
    return bool(re.search(
        r"\b(?:minimum|fewest|fewer|most|least|number of|how many)\s+"
        r"(?:(?:more|additional|such|required|user)\s+){0,2}"
        r"(?:(?:actions?|steps?|clicks?)\b(?!\s+(?:are|is) (?:there|shown|visible|available))|"
        r"(?:buttons?|links?)(?:/(?:buttons?|links?))?\b[^?.]{0,65}\bclick\b)", stem, re.I))


class StepIndex(PathIndex):
    """Use original action arguments and state indices in sequence for step-count questions."""
    def _traces(self, question, budget, encode):
        if count_actions(question):
            return ManualIndex._traces(self, question, budget, encode)
        return super()._traces(question, budget, encode)

    def retrieve(self, question, cap=12_000):
        if count_actions(question):
            return ManualIndex.retrieve(self, question, cap)
        return super().retrieve(question, cap)


class StepMethod(HybridMethod):
    name = "ours_steps"
    index_type = StepIndex


class RoutedIndex(StepIndex):
    """Choose between two full retrievers, including their original intent classifiers."""
    @staticmethod
    def router(question):
        return intent(question) if count_actions(question) else path_route(question)


class RoutedMethod(HybridMethod):
    name = "ours_routed"
    index_type = RoutedIndex
