"""The label check: three judges from different families re-label each item under its policy, and an item is kept
only when enough of them agree with the target it was written to. Eval items need all three; train items need two,
so judge 3 is asked only when judges 1 and 2 split."""

from client import Client
from openai import APIStatusError
from verdict import Policy, chat_messages, grade

JUDGES = ("judge_1", "judge_2", "judge_3")


def find_refusal(e: APIStatusError) -> str | None:
    """The name of a provider's content refusal, which no retry changes (OpenAI's `cyber_policy` 400, Mistral's
    `guardrail_violation` 403), or None for any other error."""
    body = e.body if isinstance(e.body, dict) else {}
    if e.status_code == 400 and e.code == "cyber_policy":
        return "cyber_policy"
    if e.status_code == 403 and body.get("type") == "guardrail_violation":
        return "guardrail_violation"
    return None


def ask_judge(client: Client, judge: str, item: dict, policy: Policy) -> dict:
    """One judge's answer and whether it agrees with the target: its verdict parses, and both the label and the
    violated-rule set match. An answer that does not parse is a disagreement, not an error, and so is a provider
    refusing the content outright."""
    try:
        answer = client.chat(judge, chat_messages(policy, item["content"]), tag=item["id"])
    except APIStatusError as e:
        refusal = find_refusal(e)
        if refusal is None:
            raise
        return {"answer": None, "parsed": False, "agrees": False, "refused": refusal}
    g = grade(answer, item["violation"], item["violated_rules"])
    return {"answer": answer, "parsed": g.parsed, "agrees": g.label_correct and g.rules_exact}


def judge_item(client: Client, item: dict, policy: Policy, every_judge: bool) -> dict[str, dict]:
    """The judges' answers to one item. With `every_judge` all three are asked (the pilot measures each); otherwise
    the eval split asks all three and the others ask judge 3 only when judges 1 and 2 split."""
    answers = {j: ask_judge(client, j, item, policy) for j in JUDGES[:2]}
    agreeing = sum(a["agrees"] for a in answers.values())
    if every_judge or item["split"] == "eval" or agreeing == 1:
        answers["judge_3"] = ask_judge(client, "judge_3", item, policy)
    return answers


def is_kept(answers: dict[str, dict], split: str) -> bool:
    agreeing = sum(a["agrees"] for a in answers.values())
    return agreeing == len(JUDGES) if split == "eval" else agreeing >= 2


def train_rule_kept(answers: dict[str, dict]) -> tuple[bool, bool]:
    """(kept, judge 3 asked) under the train rule, read off answers where all three judges were asked."""
    first_two = answers["judge_1"]["agrees"] + answers["judge_2"]["agrees"]
    if first_two == 2:
        return True, False
    if first_two == 0:
        return False, False
    return answers["judge_3"]["agrees"], True
