import math
from collections import Counter

def entropy_calc(examples: list[dict], target_attr: str) -> float:
    attr_vals = [example[target_attr] for example in examples]
    counts = Counter(attr_vals)
    total = len(examples)
    return sum((-c/total) * math.log2(c/total) for c in counts.values())

def info_gain(examples, attr, target):
    total_entropy = entropy_calc(examples, target)
    total = len(examples)

    subsets = {}
    for ex in examples:
        subsets.setdefault(ex[attr], []).append(ex)

    weighted_entropy = sum((len(sub)/total) * entropy_calc(sub, target) for sub in subsets.values())
    return total_entropy - weighted_entropy

def most_common_value(examples, target):
    values = [ex[target] for ex in examples]
    return Counter(values).most_common(1)[0][0]

def learn_decision_tree(examples, attributes, target):
    results = [ex[target] for ex in examples]

    if len(set(results)) == 1:
        return results[0]

    if not attributes:
        return most_common_value(examples, target)

    best = max(attributes, key=lambda attr: info_gain(examples, attr, target))
    tree = {best: {}}
    values = set(ex[best] for ex in examples)

    for val in values:
        subset = [ex for ex in examples if ex[best] == val]
        if not subset:
            tree[best][val] = most_common_value(examples, target)
        else:
            remaining = [a for a in attributes if a != best]
            tree[best][val] = learn_decision_tree(subset, remaining, target)

    return tree
