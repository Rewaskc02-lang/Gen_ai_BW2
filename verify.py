"""Offline checks. Simulate model selection without making API calls."""
import re
from unittest.mock import patch
from advisor import advise, pages, ROOT

questions = re.findall(r"\['[^']+','([^']+)'\]", (ROOT / "index.html").read_text())
assert len(questions) == 6 and len(pages) == 50
with patch("advisor.generate", side_effect=lambda question, passage: passage):
    for question, page in zip(questions, [7,24,None,38,None,3]):
        result = advise(question)
        assert result["page"] == page
        print(question[:26], result["page"])
    for rate, marks in [(59,0),(60,4),(72,4),(75,6),(80,8),(90,10)]:
        answer = advise(f"{rate}% attendance")["answer"]
        assert f"{marks} marks" in answer and ("ineligible" in answer) == (rate < 75)
