"""词级编辑距离（Levenshtein：插入、删除、替换代价均为 1）。

实现只依赖标准库，且完全确定：相同输入在任何机器、任何调用顺序下
都得到相同整数结果，供校准损失中的调整代价使用。
"""

from collections.abc import Sequence


def word_edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """返回两个词序列之间的词级编辑距离。

    词是不可拆分的单位（整词替换记一次替换），因此与字符级编辑距离不同。
    采用滚动行 DP，空间复杂度为 O(min(|left|, |right|))。
    """
    a = tuple(left)
    b = tuple(right)
    # 让列方向更短，减少滚动行长度；距离对称，交换不改变结果。
    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))
    for i, word_a in enumerate(a, start=1):
        current = [i]
        for j, word_b in enumerate(b, start=1):
            replace = previous[j - 1] + (0 if word_a == word_b else 1)
            delete = previous[j] + 1
            insert = current[j - 1] + 1
            current.append(min(replace, delete, insert))
        previous = current
    return previous[-1]
