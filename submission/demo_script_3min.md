# SL5-Verify three-minute demo

Open `submission/demo_explorer.html` in a browser. It runs offline.

## 0:00 to 0:35 — Why dependencies matter

A facility plan can name a security control while leaving out one of the things
that makes it work. The missing prerequisite may belong to another team.
SL5-Verify turns an explicit set of rules into checks that reviewers can rerun
as the design changes.

## 0:35 to 1:40 — Walk through one recorded finding

Click **Open dependency example**. The simulated input is case `MUT-E4`; claim
`cl_04` cites control `SC-28(3)`. The graph connects the claim to the verifier's
direct prerequisites. Click `SC-12`, then `SC-13`. The detail panel shows their
absence from the model's control declarations and points to the saved
prerequisite finding, `INV-13`.

Turn on **Compare revised model**. During the build, the existing verifier was
rerun on a copy of the fixture with those two declarations restored. The
revised model passes. In a real review, ask the control owner for implementation
evidence before accepting either declaration.

## 1:40 to 2:25 — What we measured

The deterministic checker classified all 36 simulated cases correctly, including
30 modified cases and six clean cases. The strongest LLM judge that completed
the full benchmark, Gemini 2.5 Pro, classified 35 correctly across its full
run. The one-case difference does not establish an accuracy advantage.
The saved verifier run averaged 18.1 ms per structured input.
A document review also takes time to prepare the input and confirm the evidence.

## 2:25 to 3:00 — Where a reviewer could use it

The graph is designed for a reviewer who needs to find the rule behind a
finding and see where to look in the plan. Start with one workflow in a
sanitized design and compare confirmed findings, false alarms, and end-to-end
review time against a manual review.
