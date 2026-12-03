# Safety and scope

## This repository stops before electronic attack

This codebase implements the RF-GPT pipeline **up to and including** AI-assisted
analysis and an operator-facing recommendation. It contains **no transmit, jamming,
or other electronic-attack functionality**, by design. The furthest action any tool
takes is `recommend_response`, which records a recommendation for a human and returns
`"transmit": false`.

## Why

- **Legal.** Operating a jammer or transmitting to disrupt communications is illegal
  on open spectrum in essentially every jurisdiction. In the United States, jamming
  is prohibited for non-federal users, and federal/military transmission is permitted
  only under managed spectrum authorization.
- **Safety.** Uncontrolled transmission can interfere with aviation, maritime,
  emergency, and other critical services.
- **Good engineering.** Transmit capability belongs in a separate, access-controlled
  system with hardware interlocks — not in a general-purpose source repository.

## If/when you extend to electronic attack

Any transmit work must be done by your team under your institution's authority, and:

1. Obtain explicit spectrum authorization through your organization's spectrum
   manager before radiating anything.
2. Keep all emissions inside a **conducted** (cabled, attenuated, terminated) or
   **enclosed** (anechoic / Faraday) environment. Do not radiate into open air.
3. Keep a human in the loop: no automated system, and certainly no LLM, should key a
   transmitter without a person authorizing that specific action.
4. Implement hardware and software interlocks (frequency allow-lists, power limits,
   enclosure sensing) that are enforced independently of any model output.

The architecture in the paper anticipates this: the LLM only ever *stages* a
recommendation, and a separate deterministic controller holds the transmit interlock.
That controller is deliberately not part of this repository.
