# Magik Text Find

Extract this folder into ComfyUI/custom_nodes/ and restart ComfyUI.
Find **Magik Text Find** under **Magik/Tool/Text**.

Finds whole-word occurrences of one or more comma-separated targets in a text,
optionally restricted to a window of words, and can replace matches. It runs once per
execution list (`INPUT_IS_LIST`), so all strings from a batch source (e.g. Magik
Where Is The Face) are handled by a single node.

Example: Text `a black cat and a black dog`, Target `cat, dog` → found = true,
count = 2, indices = [2, 6], Processed Text = the searched window, New Text = the
replaced window when Replace is on.

- Inputs: **Text** (STRING, must be connected), **Target** (STRING; comma-separated
  words or multi-word tags; empty/duplicate entries and punctuation are ignored),
  **First word index** / **Last word index** (INT, 0–9999; Last = 0 means "to the
  end"), **From Start** (on: indices count from the front; off: the text is processed
  backwards and both indices count from the end), **Case Sensitive** (default off),
  **Replace** (default off), **Only 1st** (replace only the earliest match; Count and
  Indices still report every match), **New** (replacement text; `{T}` inserts the
  matched text with its original casing; empty removes matches), **Quadrants**
  (optional INT input, 1-based 1–4: which list positions may be replaced — unconnected
  replaces in all strings, an empty list replaces none; search itself is unaffected).
- Outputs (all list-typed): **found** (BOOL), **count** (INT, includes overlapping
  matches), **indices** (custom `INT_LIST` socket carrying one list of 0-based word
  positions in the original text), **Processed Text** (the part actually searched),
  **New Text** (replaced window, or the original Text unchanged when Replace is off).
- A word is letters/digits/underscores joined by `-` or `'` (`well-known`, `don't`,
  `long_hair` stay whole; `dog,` or `(dog)` still match). With overlapping targets the
  longest match at the earliest position wins; replacement never overlaps.
- Shorter connected input lists broadcast ComfyUI-style by repeating their last value.

Backend-only: no frontend JavaScript.

No extra dependencies.
