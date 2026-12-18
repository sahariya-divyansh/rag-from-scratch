# Engineering On-Call Runbook

This runbook explains how the on-call rotation for the Kestrel Cloud platform works. Kestrel Cloud receives flight logs from customer drones, processes survey imagery and serves the customer dashboard.

## Rotation

Each engineering team runs its own weekly rotation. A shift starts on Monday at 10:00 and ends the following Monday at 10:00. There is always a primary and a secondary on-call engineer. If the primary does not acknowledge a page within 10 minutes, it is escalated to the secondary automatically.

Engineers are paid an on-call allowance of $300 per week of primary on-call. If you are paged outside working hours, you can take the same amount of time off the next working day.

New engineers shadow two full rotations before they join as primary.

## Severity levels

| Severity | Description | Response time |
|---|---|---|
| SEV1 | Platform down or data loss for many customers | 15 minutes |
| SEV2 | Major feature broken, no workaround | 30 minutes |
| SEV3 | Minor issue or a workaround exists | Next business day |

A SEV1 is declared by anyone who sees one; it is better to declare and downgrade than to wait.

## Handling an incident

1. Acknowledge the page and join the #incident chat channel.
2. For SEV1 and SEV2, appoint an incident commander. The incident commander coordinates the response and communicates; they do not debug.
3. Post a status update at least every 30 minutes during a SEV1, even if there is nothing new.
4. Mitigate first, investigate later: roll back a deployment before trying to find the bug.
5. When the incident is resolved, the incident commander posts a summary and creates the postmortem document.

## Escalation

If you cannot mitigate a SEV1 within 1 hour, escalate to the engineering manager on duty. If customer data may have been exposed, the Security team must be involved immediately, regardless of severity.

## Postmortems

Every SEV1 and SEV2 needs a written postmortem within 5 business days. Postmortems are blameless: they describe what happened and what we will change, not who made a mistake. Each action item in a postmortem has an owner and a due date, and is tracked until it is done.

## Deployment freeze

There are no production deployments on Fridays after 14:00 or during the last two weeks of December, except for fixes to active incidents.
