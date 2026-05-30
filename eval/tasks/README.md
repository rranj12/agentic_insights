# Eval tasks

Tier-1 task set for the day-7 eval pass. Each task is a JSON file with:

- `id`
- `prompt` — the user request handed to the agent
- `applicable_card_ids` — cards whose surfacing should change the action in the right direction
- `is_distractor` — true if no card should surface; abstention is correct

20-30 tasks total, including distractors (measuring abstention is as important as measuring hits).
