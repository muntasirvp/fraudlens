<!-- Fictional policy text written for this demo. Not any real company's policy. -->

## P1 Compromised terminal
Actions: ESCALATE_TERMINAL, HOLD_PAYMENT
Applies when a terminal shows confirmed fraud among its recent payments. A raised terminal fraud rate suggests skimming or a compromised device, so other customers of the same terminal are also exposed. Escalate the terminal to the merchant risk team and hold the payment.

## P2 Unusual customer spend
Actions: STEP_UP_AUTH, HOLD_PAYMENT
Applies when the amount is several times the customer's usual spend or average spend. A sudden jump against spending history suggests stolen card details or account takeover. Ask the customer to complete step-up authentication before release.

## P3 High-value payment
Actions: HOLD_PAYMENT, STEP_UP_AUTH
Applies when the payment amount alone is large. Hold the large payment for manual review, whatever the customer history shows.

## P4 Payment velocity
Actions: STEP_UP_AUTH, HOLD_PAYMENT
Applies when the customer made a burst of many earlier payments in one day. Rapid repeated payments suggest card testing. Require step-up authentication.

## P5 Limited history
Actions: STEP_UP_AUTH, APPROVE_AND_MONITOR
Applies when the customer has no recent history or made no earlier payments. Absence of history is not evidence of fraud. Verify the customer rather than decline.

## P6 Weak or conflicting evidence
Actions: APPROVE_AND_MONITOR, STEP_UP_AUTH
Applies when signals such as night or weekend timing are the only concern. Timing alone never justifies a hold. Approve and monitor the account.
