from urllib.request import urlopen, Request
import json
import re
base = "http://127.0.0.1:8765"
html = urlopen(base).read().decode()
assert urlopen(base+"/handbook.pdf").read().startswith(b"%PDF")
questions = re.findall(r"\['[^']+','([^']+)'\]", html)
assert len(questions) == 6
checks = [(7, ["4 marks","75%", "ineligible","medical"]),
          (24, ["7 days","Campus Manager","NOT be accepted","unauthorized"]),
          (None, ["not in my documents"]),
          (38, ["40%", "Faculty Coordinator", "initial review"]),
          (None, ["not in my documents"])]
for question, (page, terms) in zip(questions, checks):
    req = Request(base+"/ask",json.dumps({"question":question}).encode(),{"Content-Type":"application/json"})
    result = json.load(urlopen(req))
    print(page,result["mode"])
    assert all(term in result["answer"] for term in terms)
    assert result["page"] == page
    if page is None:
        assert result["answer"] == "not in my documents"
