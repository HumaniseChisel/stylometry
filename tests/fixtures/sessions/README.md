Session fixtures shared by the TypeScript and Python validators and checked against
`docs/specs/event-schema.json`:

- `valid/`: valid under spec 1 and under the site's strict pairing rules.
- `invalid/`: break spec 1 itself.
- `strict_only/`: valid under spec 1 but break the pairing rules the site guarantees
  (every down released, no up without a down, `meta.synthetic_up` points at ups,
  `code` never empty, `t` never negative).
