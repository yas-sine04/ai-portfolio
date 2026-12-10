from analyst import agent, schema
from analyst.db import connect
from analyst.llm import Completion


def test_rich_schema_and_descriptions(shop_db):
    s = schema.load_schema(connect(shop_db), "shop", shop_db.parent / "database_description")
    txt = s.rich()
    assert 'Table "customer" (3 rows)' in txt
    assert '"segment" TEXT -- customer segment; values: Consumer, Small Business' in txt
    assert '"customer_id" INTEGER, references customer.id' in txt
    assert "e.g. 'Paris', 'Lyon'" in txt
    assert s.table_names == {"customer", "order"} and "CREATE TABLE" in s.ddl


def test_value_index_finds_cited_values(shop_db, tmp_path):
    con = connect(shop_db)
    vi = schema.ValueIndex.build(con, schema.load_schema(con, "shop"))
    hits = vi.find("How much did small business customers from paris spend?")
    assert ("customer", "segment", "Small Business") in hits and ("customer", "city", "Paris") in hits
    vi.save(tmp_path / "i.json")
    assert schema.ValueIndex.load(tmp_path / "i.json").find("chloe") == [("customer", "name", "Chloé")]


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, max_tokens=800, temperature=0.0):
        self.seen.append([m["content"] for m in messages])
        return Completion(self.replies.pop(0), 100, 20)


def test_agent_corrects_error_then_empty_result(shop_db):
    llm = ScriptedLLM([
        "```sql\nSELECT nme FROM customer\n```",                                # colonne inconnue
        "```sql\nSELECT name FROM customer WHERE city = 'paris'\n```",          # mauvaise casse : vide
        "```sql\nSELECT name FROM customer WHERE city = 'Paris' ORDER BY id\n```"])
    a = agent.Analyst(shop_db, llm=llm)
    ans = a.ask("Which customers live in Paris?")
    assert ans.ok and ans.result.rows == [("Alice",), ("Chloé",)] and ans.llm_calls == 3
    assert "no such column" in ans.attempts[0].error and ans.attempts[1].n_rows == 0
    assert "returned no rows" in llm.seen[2][-1]
    assert "customer.city = 'Paris'" in llm.seen[0][0]          # valeur de la base injectée dans le prompt


def test_agent_refuses_writes_and_reports_failure(shop_db):
    llm = ScriptedLLM(["```sql\nDELETE FROM customer\n```"] * 3)
    ans = agent.Analyst(shop_db, llm=llm, use_values=False).ask("Delete everything")
    assert not ans.ok and "only read-only" in ans.error and ans.llm_calls == 3


def test_agent_accepts_confirmed_empty_result(shop_db):
    q = "```sql\nSELECT name FROM customer WHERE city = 'Nice'\n```"
    ans = agent.Analyst(shop_db, llm=ScriptedLLM([q, q]), use_values=False).ask("Customers in Nice?")
    assert ans.ok and ans.result.rows == [] and ans.llm_calls == 2


def test_prompt_versions_differ_only_by_extra_rules(shop_db):
    v1 = agent.Analyst(shop_db, llm=ScriptedLLM([]), use_values=False, prompt_version="v1").prompt("How many?")[0]
    v2 = agent.Analyst(shop_db, llm=ScriptedLLM([]), use_values=False, prompt_version="v2").prompt("How many?")[0]
    assert "EXISTS" not in v1 and "EXISTS" in v2
    assert v2.replace(agent.RULES_V2, "") == v1
