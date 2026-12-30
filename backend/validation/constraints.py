"""Conservative checks on successful SQLite results. No inferred plan is authoritative."""
import re

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError


_WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
_WORDS.update(zip("一二三四五六七八九十", range(1, 11)))
_WORDS["两"] = 2
_NUM = (r"(?:[1-9][0-9]{0,5}(?![0-9])|(?:one|two|three|four|five|six|seven|eight|nine|ten)\b"
        r"|[一二三四五六七八九十两](?![一二三四五六七八九十百千万]))")
_TOP = re.compile(rf"(?:\b(?:top|bottom)(?:[ -]+|(?=\d))|前\s*)({_NUM})"
                  r"(?!\s*(?:[%％]|percent|days?\b|months?\b|years?\b|[年月日天周]|小时|分钟))")
_ROWS = re.compile(rf"(?:\b(?:at most|up to|first|limit to)\s+|最多(?:返回|显示)?\s*)"
                   rf"({_NUM})\s*(?:rows?\b|results?\b|records?\b|行|条)")
_NON_GLOBAL = re.compile(
    r"\b(?:per|each|every|within|(?:including|with|include|keep|all|allow) (?:all )?(?:ties|tied))\b"
    r"|每|各|分组|含并列|包括并列|包含并列|保留并列|允许并列|并列[也全都]|含同分")
_ORDER = re.compile(r"\b(?:sort(?:ed)? by|order(?:ed)? by|alphabetically|ascending|descending|"
                    r"(?:earliest|latest|highest|lowest|smallest|largest|cheapest) first)\b|排序|升序|降序")
_NO_ORDER = re.compile(r"\b(?:no need to sort|no sorting|any order|do not sort|unordered|"
                       r"without sorting|no order|don't sort|order does not matter)\b"
                       r"|(?:不必|无需|不要|不用|不要求|不需要)[^，。]{0,12}(?:排序|升序|降序)|顺序不限")
_PREVIEW = re.compile(r"\bpreview\b|预览|只看样例")
_NO_PREVIEW = re.compile(r"\b(?:no|not|without|avoid|don't|never)\b.*\bpreview\b"
                         r"|不.{0,6}预览|非预览|完整结果|全部结果|\b(?:all rows|full results?)\b")


def _value(match):
    n = match.group(1)
    return int(n) if n.isdigit() else _WORDS[n]


def _row_limit(text):
    if _NON_GLOBAL.search(text):
        return None
    bounds = [*_ROWS.finditer(text), *_TOP.finditer(text)]
    if len(bounds) == 1:
        return _value(bounds[0])
    return None


def _check_columns(text, columns):
    # Restrict width checks to explicit column counts or a delimited list.
    count = re.search(rf"(?:\b(?:return|show|give|output)(?: only| exactly)?\s+|"
                      rf"(?:返回|输出|显示)(?:以下)?\s*)({_NUM})\s*(?:columns?\b|fields?\b|列|个字段)", text)
    if count and _value(count) != len(columns):
        return "column_count"
    names = re.search(r"(?:\b(?:columns|fields)|输出列|返回列|字段)\s*[:：]\s*"
                      r"(\w+(?:\s*[,，、]\s*\w+)+)\s*(?:[.。;；!?？]|$)", text)
    if names:
        requested = re.split(r"\s*[,，、]\s*", names.group(1))
        actual = [name.casefold() for name in columns]
        if len(requested) != len(actual):
            return "column_count"
        # Aliases or translations alone cannot prove the wrong projection.
        if sorted(requested) == sorted(actual) and requested != actual:
            return "column_order"
    return None


def _suspicious_join(tree):
    # Compare identifiers in the actual ON predicates. Differently named IDs
    # can be legitimate keys, so this only asks the judge to review them.
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if on is None:
            continue
        for condition in on.find_all(exp.EQ):
            a, b = condition.left, condition.right
            if isinstance(a, exp.Column) and isinstance(b, exp.Column):
                left, right = (c.name.casefold().replace("_", "") for c in (a, b))
                if left != right and left.endswith("id") and right.endswith("id"):
                    return True
    return False


def check_result(query, sql, result, *, plan=None):
    """Evaluate visible constraints before semantic judging. Accept only means no blocker found."""
    columns, rows = result.get("columns"), result.get("rows")
    if (result.get("success") is not True or result.get("error") or result.get("error_code")
            or not isinstance(columns, list) or not columns or not all(isinstance(c, str) for c in columns)
            or not isinstance(rows, list) or result.get("row_count") != len(rows)
            or not isinstance(result.get("truncated"), bool)
            or not all(isinstance(row, (list, tuple)) and len(row) == len(columns) for row in rows)):
        return dict(action="reject", reasons=["invalid_result"], warnings=[])

    # Exclude quoted literal names from imperative cues.
    text = re.sub(r"""(?<!\w)'[^']*'|"[^"]*"|“[^”]*”|‘[^’]*’""", " ", query.casefold())
    text = " ".join(text.split())
    reasons, warnings = [], []
    if result["truncated"]:
        if _PREVIEW.search(text) and not _NO_PREVIEW.search(text):
            warnings.append("partial_preview")
        else:
            reasons.append("truncated")
    limit = _row_limit(text)
    if limit is not None and len(rows) > limit:
        reasons.append("row_limit")
    shape = _check_columns(text, columns)
    if shape:
        reasons.append(shape)
    try:
        tree = parse_one(sql, read="sqlite", error_message_context=0)
    except (SqlglotError, RecursionError):
        # The policy and executor are independent and remain mandatory.
        warnings.append("sql_review")
    else:
        if (len(rows) > 1 and _ORDER.search(text) and not _NO_ORDER.search(text)
                and tree.args.get("order") is None):
            reasons.append("missing_order")
        if _suspicious_join(tree):
            warnings.append("join_key_review")
        if (re.search(r"\bboth\b|\bintersection\b|交集|同时属于", text)
                and tree.find(exp.In, exp.Union, exp.Or)
                and not tree.find(exp.Intersect, exp.Having)):
            warnings.append("set_operation_review")

    action = "reject" if reasons else "preview" if result["truncated"] else "accept"
    return dict(action=action, reasons=reasons, warnings=warnings)
