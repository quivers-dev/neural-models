# Bounded reasoning

A learner should be credited for an answer that several different sequences of steps would reach. A reasoning task defines which actions may be taken in
a state and how a chosen action changes it, and a policy scores those actions. The
[control module](reasoning/control.qvr.md) enumerates the resulting
paths under explicit limits. The [trace module](reasoning/traces.qvr.md)
keeps the scores used by the behavior policy and compares them to a
later scoring pass. [Verification](reasoning/verification.qvr.md)
attaches privileged judgments after answering. The
[objective module](reasoning/objectives.qvr.md) computes losses from
traces, answers and verifier rewards. This root module declares nothing of its own: the four modules address separate concerns, and a client imports the one that defines what it uses.
